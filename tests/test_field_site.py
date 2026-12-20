import json
from pathlib import Path

import pytest

from scripts.field_site import build


def test_static_build_and_camera_bindings(tmp_path):
    out = tmp_path / "public"
    build(out)
    with pytest.raises(FileExistsError):
        build(out)
    assert (out / "review.html").is_file()
    assert {p.suffix for p in out.rglob("*") if p.is_file()} == {".css", ".html", ".js", ".json"}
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
