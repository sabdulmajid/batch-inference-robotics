import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import field_demo as demo


def test_takeover_uses_released_rank_and_camera_clock():
    report = Path(__file__).resolve().parents[1] / "reports/field-results.json"
    result = json.loads(report.read_text())["rack"]
    event = demo.takeover(result)
    assert event["rank"] == 137 and event["review_budget"] == 193
    assert event["window_s"] == [50, 52]
    assert event["operator_s"] == [52.975, 76.7]
    assert event["camera_window_start_s"] == 282.25
    assert event["camera_takeover_s"] == 285.225
    assert event["camera_path"].endswith("chunk-000/file-002.mp4")
    result["gap"]["selected"].remove([36, 2000])
    with pytest.raises(ValueError):
        demo.takeover(result)


def test_filtered_export_preserves_disjoint_rows(tmp_path):
    data = tmp_path / "data/chunk-000"
    data.mkdir(parents=True)
    rows = pa.table(dict(episode_index=[35, 36, 36, 37, 52, 53], index=[7, 8, 9, 10, 11, 12],
                         action=[[float(i)] for i in range(6)]))
    pq.write_table(rows, data / "file-000.parquet")
    out = tmp_path / "selected.parquet"
    assert demo.export_rows(tmp_path, out, {36: 2, 52: 1}) == 3
    assert pq.read_table(out).equals(rows.take([1, 2, 4]))
    with pytest.raises(FileExistsError):
        demo.export_rows(tmp_path, out, {36: 2, 52: 1})
    with pytest.raises(ValueError, match="membership"):
        demo.export_rows(tmp_path, tmp_path / "bad.parquet", {36: 3, 52: 1})


def test_camera_check_fails_before_use_of_wrong_file(tmp_path):
    path = "videos/observation.images.egocentric/chunk-000/file-002.mp4"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="Source mismatch"):
        demo.original_video(tmp_path, path, False)


def test_no_output_overwrite_or_unrequested_fetch(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network call")
    monkeypatch.setattr(demo.field.subprocess, "run", forbidden)
    with pytest.raises(FileExistsError):
        demo.run(tmp_path, tmp_path, fetch=True)
    with pytest.raises(ValueError, match="outside"):
        demo.run(tmp_path, tmp_path / "yam/review")
    with pytest.raises(FileNotFoundError):
        demo.run(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
