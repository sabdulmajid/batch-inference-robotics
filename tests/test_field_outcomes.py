"""Exercise the camera join with synthetic rows for the pinned source paths."""
from hashlib import sha256
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import field_outcomes as outcomes


@pytest.fixture
def camera_rows():
    media = json.loads(outcomes.MANIFEST.read_bytes())
    rows = []
    for episode in media["episodes"]:
        if episode["id"] not in outcomes.SAMPLE:
            continue
        for view, rec in episode["cameras"].items():
            path = rec["path"]
            base, number = path.removeprefix("videos/").rsplit("_ep", 1)
            camera_id = f"armnetbench/{base}/ep{number[:6]}/{view}"
            rows.append(dict(frames=path, id=camera_id, data_source="armnetbench", is_robot=True,
                             task="Test " + episode["task"], quality_label="suboptimal"))
    return rows


def test_shuffled_rows_and_pins(tmp_path, camera_rows, monkeypatch):
    source = tmp_path / "fixture.parquet"
    pq.write_table(pa.Table.from_pylist(camera_rows[::-1]), source)
    with pytest.raises(ValueError, match="pinned"):
        outcomes.report(source)
    monkeypatch.setattr(outcomes, "SOURCE_SHA256", sha256(source.read_bytes()).hexdigest())
    results = outcomes.report(source)["episodes"]
    assert [e["id"] for e in results] == outcomes.SAMPLE
    assert [e["task"] for e in results] == ["Test " + name.split("/")[0] for name in outcomes.SAMPLE]
    assert all(e["quality_label"] == "suboptimal" for e in results)
    monkeypatch.setattr(outcomes, "PIN", "0" * 64)
    with pytest.raises(ValueError, match="pinned"):
        outcomes.report(source)


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_file", "other_camera", "other_origin",
                                    "not_robot", "no_task", "other_task", "no_label", "other_label"])
def test_incomplete_or_inconsistent_camera_evidence(camera_rows, change):
    episode = json.loads(outcomes.MANIFEST.read_bytes())["episodes"][0]
    rows = {r["frames"]: [r] for r in camera_rows}
    view = episode["cameras"]["left_wrist"]
    key = view["path"]
    row = rows[key][0]
    if change == "missing":
        del rows[key]
    elif change == "duplicate":
        rows[key].append(row)
    elif change == "wrong_file":
        view["path"] = episode["cameras"]["right_wrist"]["path"]
    else:
        row.update({"other_camera": dict(id=row["id"].replace("left_wrist", "top")),
                    "other_origin": dict(data_source="unrelated"), "not_robot": dict(is_robot=False),
                    "no_task": dict(task=" "), "other_task": dict(task="Different instruction"),
                    "no_label": dict(quality_label=None), "other_label": dict(quality_label="failure")}[change])
    with pytest.raises(ValueError):
        outcomes.outcome(episode, rows)
