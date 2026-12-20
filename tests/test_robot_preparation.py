"""CPU-only checks of the TempSeg input boundary. No checkpoints are loaded."""
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from bir.field_media import DEFAULT_RGB_BYTES
from bir.native import NativeBackend
from bir.robot_preparation import robot_windows

ROOT = Path(__file__).resolve().parents[1]
PLAN = [(0, 0, 1), (1, 2, 3), (3, 4, 4)]


@pytest.fixture
def robot(monkeypatch):
    backend = SimpleNamespace(pipeline=SimpleNamespace(frames_for=Mock(return_value="original")))
    episode = SimpleNamespace(videos={"main": object()})
    monkeypatch.setattr("bir.field_media.initial_window_indices", lambda *args: PLAN)
    return backend, episode


def test_single_window_ahead_and_early_consumer_exit(robot):
    backend, ep = robot
    original = backend.pipeline.frames_for
    started = [Event() for _ in PLAN]
    closed = Event()

    def stream(source, plan, put, limit):
        try:
            assert limit == DEFAULT_RGB_BYTES
            for i, indices in enumerate(plan):
                started[i].set()
                put(indices, indices)
        finally:
            closed.set()

    with patch("bir.field_media._stream", stream), pytest.raises(ValueError, match="consumer"):
        with robot_windows(backend, ep) as stats:
            assert started[0].wait(2) and not started[1].is_set()
            images = backend.pipeline.frames_for(ep.videos, {0, 1})
            assert images == {0: 0, 1: 1}
            assert started[1].wait(2) and not started[2].is_set()
            raise ValueError("consumer failed")

    assert closed.is_set() and not started[2].is_set()
    assert backend.pipeline.frames_for is original
    assert stats["hits"] == 1 and stats["fallbacks"] == 0


@pytest.mark.parametrize("reason", ["source", "role", "layout", "reordered", "adaptive"])
def test_unexpected_request_preserves_native_decoding(robot, reason):
    backend, ep = robot
    original = backend.pipeline.frames_for
    closed = Event()

    def stream(source, plan, put, limit):
        try:
            for indices in plan:
                put(indices, indices)
        finally:
            closed.set()
        return 100

    videos = dict(ep.videos) if reason == "source" else ep.videos
    mosaic = "Dex" if reason == "layout" else "YAM"
    wanted = set(PLAN[1 if reason == "reordered" else 0])
    with patch("bir.field_media._stream", stream), robot_windows(backend, ep) as stats:
        if reason == "role":
            ep.videos["main"] = object()
        if reason == "adaptive":
            for indices in PLAN:
                assert backend.pipeline.frames_for(ep.videos, set(indices)) == {i: i for i in indices}
        assert backend.pipeline.frames_for(videos, wanted, mosaic) == "original"
        original.assert_called_once_with(videos, wanted, mosaic=mosaic)
        assert closed.is_set()
        assert backend.pipeline.frames_for(ep.videos, set(PLAN[0])) == "original"
    assert backend.pipeline.frames_for is original
    assert stats["hits"] == (len(PLAN) if reason == "adaptive" else 0)
    assert stats["fallbacks"] == 2


def test_worker_failure_reaches_consumer_and_restores_hook(robot):
    backend, ep = robot
    original = backend.pipeline.frames_for
    with patch("bir.field_media._stream", side_effect=ValueError("frame missing")):
        with pytest.raises(ValueError, match="frame missing"):
            with robot_windows(backend, ep):
                backend.pipeline.frames_for(ep.videos, {0, 1})
    assert backend.pipeline.frames_for is original
    original.assert_not_called()


def test_recorded_yam_predictor_matches_published_digest():
    """Use the native request parser and predictor up to the model boundary."""
    source = ROOT / "third_party/Flora"
    cache = ROOT / ".local/field-media/media"
    entry = json.loads((ROOT / "manifests/field-media.json").read_text())["episodes"][0]
    files = {k: cache / (v["sha256"] + ".mp4") for k, v in entry["cameras"].items()}
    if not source.is_dir() or not all(p.exists() for p in files.values()):
        pytest.skip("See docs/FIELD_MEDIA.md for pinned source and original camera files")
    expected = json.loads((ROOT / "reports/field-media.json").read_text())["episodes"][0]
    assert expected["id"] == entry["id"]
    backend = NativeBackend(source, preparation_mode="robot-stream")
    from scripts.field_stream_check import check_episode

    try:
        job = dict(id=entry["id"], profile="yam", video=files.pop("top"), **files)
        row = check_episode(backend, job, expected)
        assert row["slots"] == 256 and row["hits"] == 4
        assert row["fallbacks"] == 0 and row["mosaic_sha256"] == expected["mosaic_sha256"]
    finally:
        backend.close()


def test_request_logging_releases_input_before_stage_end():
    import gc
    import weakref

    class Payload:
        pass

    backend = object.__new__(NativeBackend)
    backend.frame_cache = None
    original = lambda payload: "ok"
    backend.pipeline = SimpleNamespace(generate=original)
    prepared = SimpleNamespace(job={"id": "recording"}, metadata={})
    with backend._execution(prepared, "segment"):
        payload = Payload()
        reference = weakref.ref(payload)
        assert backend.pipeline.generate(payload) == "ok"
        del payload
        gc.collect()
        assert reference() is None
    assert backend.pipeline.generate is original


def test_robot_stream_rejects_one_camera_before_model_setup(tmp_path):
    import time
    from bir.cli import build_parser, execute_run

    manifest = tmp_path / "one.jsonl"
    (tmp_path / "one.mp4").write_bytes(b"example")
    manifest.write_text(json.dumps({"id": "one", "video": "one.mp4"}) + "\n")
    run = tmp_path / "run"
    args = build_parser().parse_args([
        "run", "--condition", "robot-stream", "--manifest", str(manifest),
        "--source", str(tmp_path / "missing"), "--run-dir", str(run)])
    with pytest.raises(ValueError, match="three-camera"):
        execute_run(args, time.monotonic())
    assert not run.exists()


def test_same_host_reference_preserves_platform_difference_and_workload(monkeypatch):
    from scripts import field_stream_check as check

    reference = json.loads(check.REFERENCE.read_text())["episodes"]
    linux = [dict(row, mosaic_sha256="0" * 64) for row in reference]
    monkeypatch.setattr(check, "get_jobs", lambda *a, **k: [{} for _ in reference])
    monkeypatch.setattr(check, "run_pass", lambda *args: {"episodes": linux})
    monkeypatch.setattr(check, "NativeBackend", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(check, "check_episode", lambda b, j, e: dict(e, hits=e["windows"], fallbacks=0))
    result = check.check(None, None, local_reference=True)
    assert result["published_mosaic_matches"] == 0
    assert result["hits"] == 43 and result["slots"] == 2752
    assert "published_mosaic_matches" not in check.check(None, None)
    linux[0]["slots"] -= 1
    with pytest.raises(ValueError, match="Workload"):
        check.check(None, None, local_reference=True)
