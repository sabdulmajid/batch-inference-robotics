"""Exercise bounded Captioner dispatch and recovery without loading weights."""
from contextlib import nullcontext
import json
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bir import bounded_gdn, cli, native


def test_bounded_run_resume_and_condition_isolation(tmp_path, monkeypatch):
    for role in ("main", "left", "right"):
        (tmp_path / role).write_text(role)
    manifest = tmp_path / "jobs.jsonl"
    source = dict(id="trial", video="main")
    run = tmp_path / "run"
    args = cli.build_parser().parse_args([
        "run", "--condition", "robot-bounded", "--manifest", str(manifest),
        "--source", str(tmp_path), "--run-dir", str(run)])
    robot = dict(source, profile="yam", left_wrist="left", right_wrist="right")
    for invalid in (source, dict(robot, yam32=True), dict(robot, profile="dex")):
        manifest.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="three-camera YAM"):
            cli.execute_run(args, monotonic())
        assert not run.exists()

    manifest.write_text(json.dumps(robot))
    backend = Mock(frame_cache=None)
    backend.prepare.return_value = {}
    backend.segment.return_value = {"segments": []}
    backend.caption.return_value = {"segments": [{"status": "complete"}]}
    factory = Mock(return_value=backend)
    monkeypatch.setattr(cli, "NativeBackend", factory)
    first, code = cli.execute_run(args, monotonic())
    assert code == 0 and first["fresh_stage_attempts"] == 2
    factory.assert_called_once_with(tmp_path, captioner_headroom_gib=4.0, frame_cache_bytes=256 * 1024**2,
                                    preparation_mode="robot-stream", bounded_gdn=True)
    contract = json.loads((run / "run-metadata.json").read_text())["contract"]
    assert contract["bounded_gdn"] == {"version": 1, "window_tokens": 2048}
    assert "bounded_gdn" not in cli.build_execution_contract(condition="robot-stream")
    resumed, code = cli.execute_run(args, monotonic())
    assert code == 0 and resumed["resumed_stages"] == 2 and resumed["fresh_stage_attempts"] == 0
    backend.prepare.assert_called_once()
    backend.segment.assert_called_once()
    backend.caption.assert_called_once()
    args.condition = "robot-stream"
    with pytest.raises(ValueError, match="different code/configuration/condition"):
        cli.execute_run(args, monotonic())
    args.condition = "robot-bounded"
    monkeypatch.setattr(bounded_gdn, "WINDOW_TOKENS", 4096)
    with pytest.raises(ValueError, match="different code/configuration/condition"):
        cli.execute_run(args, monotonic())


class Session:
    def __init__(self):
        self.model = self.proc = None
        self.audit = {}

    def load(self, kind):
        self.model = object()
        return self.model, self.proc

    def close(self):
        self.model = self.proc = None


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(native, "_synchronize_cuda", lambda: None)
    monkeypatch.setattr(native, "_synchronized_memory_snapshot", lambda: {})
    monkeypatch.setattr(native, "captioner_placement", lambda *_: nullcontext())
    monkeypatch.setattr(native, "verify_residency", lambda model: {})
    return native.PersistentSession(SimpleNamespace(Session=Session), bounded_gdn=True)


def test_install_runs_once_after_captioner_verification_only(session, monkeypatch):
    install = Mock(return_value={"calls": [0]})
    monkeypatch.setattr(bounded_gdn, "install", install)
    default = native.PersistentSession(SimpleNamespace(Session=Session))
    default.load("captioner")
    session.load("tempseg")
    install.assert_not_called()
    model, _ = session.load("captioner")
    assert session.load("captioner")[0] is model
    install.assert_called_once_with(model)
    assert session.gdn_audit is install.return_value


@pytest.mark.parametrize("phase", ["verify_residency", "install"])
def test_no_fallback_after_failed_verification_or_install(session, monkeypatch, phase):
    install = Mock(side_effect=RuntimeError("incompatible kernel"))
    monkeypatch.setattr(bounded_gdn, "install", install)
    if phase == "verify_residency":
        monkeypatch.setattr(native, phase, Mock(side_effect=RuntimeError("offloaded weights")))
    with pytest.raises(native.NativeModelLoadError):
        session.load("captioner")
    assert session.native.model is None and session.kind is None
    with pytest.raises(native.NativeModelLoadBlocked):
        session.load("captioner")
    assert install.call_count == int(phase == "install")


def test_annotation_and_failed_request_take_independent_counter_snapshots(session, monkeypatch):
    backend = object.__new__(native.NativeBackend)
    backend.session = session
    backend.frame_cache = backend.progress = None
    backend.config = SimpleNamespace(MODELS=native.MODEL_REVISIONS)
    events = []
    monkeypatch.setattr(native, "_runtime_event", lambda event, **row: events.append((event, row)))
    monkeypatch.setattr(bounded_gdn, "install", lambda model: {"calls": [0]})

    def generate():
        session.gdn_audit["calls"][0] += 1
        if session.gdn_audit["calls"][0] == 2:
            raise RuntimeError("failed generation")
        return "fixture"

    def caption_three(*args, **kwargs):
        session.load("captioner")
        return [dict(start_s=0, end_s=1, caption=backend.pipeline.generate())], [{}]

    backend.pipeline = SimpleNamespace(generate=generate, caption_three=caption_three)
    metadata = dict(profile="YAM", yam32=False, instruction_sha256="test", duration_s=1, input_sha256={})
    prepared = native.PreparedEpisode({"id": "trial"}, dict.fromkeys(("main", "left", "right")), "YAM", metadata)
    segment = dict(**metadata, source_commit=native.UPSTREAM_COMMIT, model_revisions=native.MODEL_REVISIONS,
                   segments=[dict(metadata={})], temporal_audit=[], elapsed_s=0)
    segment["stage_digest"] = native._json_digest(segment)
    result = backend.caption(prepared, segment)
    with pytest.raises(RuntimeError, match="failed generation"):
        backend.caption(prepared, segment)
    backend.pipeline.caption_three = lambda *a, **kw: (
        [dict(start_s=0, end_s=1, caption="", status="unsupported_target_frames")], [])
    skipped = backend.caption(prepared, segment)
    assert "bounded_gdn" not in skipped["engine"]
    assert result["engine"]["mode"] == "bounded_gdn_v1"
    assert result["engine"]["bounded_gdn"] == {"calls": [1]}
    assert [(r["status"], r["bounded_gdn"]["calls"]) for event, r in events if event == "native_request_end"] == [
        ("complete", [1]), ("failed", [2])]
