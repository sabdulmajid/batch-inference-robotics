import json
from pathlib import Path

import pytest

from bir.workflow import digest
from scripts.field_site import build


def test_static_build_and_camera_bindings(tmp_path):
    out = tmp_path / "public"
    build(out)
    with pytest.raises(FileExistsError):
        build(out)
    assert (out / "review.html").is_file()
    assert (out / "data/field-hardware.json").is_file()
    assert {p.suffix for p in out.rglob("*") if p.is_file()} == {".css", ".html", ".js", ".json", ".jsonl", ".txt"}
    assert not (out / "examples").exists()
    data = out / "data"
    results = json.loads((data / "field-results.json").read_text())
    camera = json.loads((data / "camera.json").read_text())
    rack = results["rack"]
    for episode in rack["episodes"]:
        video = episode["video"]
        suffix = f"chunk-{video['chunk']:03d}/file-{video['file']:03d}.mp4"
        assert sum(e["path"].endswith(suffix) for e in camera["files"]) == 1
    first = rack["episodes"][0]
    assert first["id"] == 36
    assert first["video"]["start_s"] + first["interventions"][0][0]/40 == 285.225
    assert [36, 2000] in rack["gap"]["selected"]
    loader = json.loads((Path(__file__).parents[1] / "reports/field-loader.json").read_text())
    assert loader["rows_id"] == results["inventory"]["yam"]["rows_id"]
    assert loader["checked_rows"] == sum(
        e["frames"] for e in rack["episodes"] if e["id"] in loader["keep_indices"])


def test_site_caption_source_and_camera_allowlist(tmp_path):
    import hashlib
    root = Path(__file__).parents[1]
    data = json.loads((root / "reports/field-captions.json").read_text())
    camera_manifest = json.loads((root / "manifests/field-media.json").read_text())
    assert data["schema"] == "bir.field.captions.v1"
    assert data["episodes"][0]["id"] == "transfer_cube/act/000003"
    hardware = json.loads((root / "reports/field-hardware.json").read_text())
    run = hardware.get("paired", hardware["pilot"])["candidate"]
    assert data["export_sha256"] == run["export_sha256"]
    outcomes = json.loads((root / "reports/field-outcomes.json").read_text())
    assert outcomes["manifest_sha256"] == data["manifest_sha256"] == hardware["pilot"]["manifest_sha256"]
    assert (outcomes["dataset"], outcomes["revision"]) == (camera_manifest["dataset"], camera_manifest["revision"])
    assert len({ep["id"] for ep in outcomes["episodes"]}) == len(outcomes["episodes"])
    build(tmp_path / "served")
    raw = (tmp_path / "served/data/field-labels.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == run["export_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert rows == json.loads((root / "reports/field-labels.json").read_text())
    assert len(rows) == run["captions"]
    assert all(row["review"] is None and not row["generation"]["precomputed"] for row in rows)
    for ep, verified in zip(data["episodes"], run["episodes"], strict=True):
        assert ep["id"] in {e["id"] for e in outcomes["episodes"]}
        assert ep["segments"] == [dict(start_s=r["start_s"], end_s=r["end_s"], caption=r["generated_caption"])
                                  for r in rows if r["episode_id"] == ep["id"]]
        assert ep["id"] == verified["id"] and ep["duration_s"] == verified["duration_s"]
        assert digest([s["caption"] for s in ep["segments"]]) == verified["captions_sha256"]
        assert digest([[s["start_s"], s["end_s"]] for s in ep["segments"]]) == verified["intervals_sha256"]
        cameras = next(m for m in camera_manifest["episodes"] if m["id"] == ep["id"])["cameras"]
        assert verified["source_sha256"] == {("main" if k == "top" else k): v["sha256"]
                                             for k, v in cameras.items()}
        assert all(a["end_s"] <= b["start_s"] for a, b in zip(ep["segments"], ep["segments"][1:]))
        assert ep["segments"]
        assert all(0 <= s["start_s"] < s["end_s"] <= ep["duration_s"] + .001
                   and s["caption"].strip() for s in ep["segments"])

    media = tmp_path / "media"
    media.mkdir()
    (media / "unrelated.mp4").write_bytes(b"private media")
    with pytest.raises(FileNotFoundError):
        build(tmp_path / "absent", media)
    camera = camera_manifest["episodes"][0]["cameras"]["top"]
    video = media / (camera["sha256"] + ".mp4")
    video.write_bytes(b"a" * camera["bytes"])
    assert hashlib.sha256(video.read_bytes()).hexdigest() != camera["sha256"]
    with pytest.raises(ValueError, match="digest"):
        build(tmp_path / "corrupt", media)
    assert not list((tmp_path / "corrupt").rglob("*.mp4"))
