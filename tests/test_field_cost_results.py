"""Recompute coverage from the published intervals, including the failed recording."""
from hashlib import sha256
import json

import pytest

from bir.workflow import digest
from scripts import field_cost_check as check
from scripts import field_cost_compare as cost
from scripts.field_memory_check import report


def test_incomplete_bounded_run():
    run = report("cost-bounded")
    original = cost.reference("hardware", cost.HARDWARE_PIN)["paired"]["candidate"]
    controls = {r["id"]: r for r in original["episodes"]}
    sources = cost.cameras()
    durations = {r["id"]: r["duration_s"] for r in cost.reference("media", cost.MEDIA_PIN)["episodes"]}
    assert run["manifest_sha256"] == cost.PIN and run["workload_sha256"] == cost.WORKLOAD
    assert run["model_revisions"] == cost.MODEL_REVISIONS and run["flora_revision"] == cost.UPSTREAM_COMMIT
    assert run["runtime_sha256"] == digest(original["runtime"])
    assert run["condition"] == cost.BOUNDED and run["allocator"] == cost.expanded_allocator()
    parent = run["allocation"]
    assert parent["state"] == "FAILED" and parent["exit_code"] == "1:0" and run["resume"] is None
    assert parent["gpu_count"] == 3 and parent["elapsed_seconds"] * parent["gpu_count"] == 3102
    assert parent["elapsed_seconds"] >= run["subprocess_seconds"] >= run["cli_workflow_s"] > 0
    rows = run["episodes"]
    assert [r["id"] for r in rows] == list(sources)
    assert sum(r["planned_captions"] for r in rows) == 24
    assert sum(r["captions"] for r in rows) == 22
    assert sum(len(r["ordered_inputs"]["segment"]) for r in rows) == 43
    assert sum(len(r["ordered_inputs"]["caption"]) for r in rows) == 23
    for r in rows:
        name = r["id"]
        assert r["source_sha256"] == sources[name] and r["duration_s"] == durations[name]
        assert len(r["intervals"]) == r["planned_captions"]
        assert digest([[a, b] for a, b, _ in r["intervals"]]) == r["intervals_sha256"]
        texts = [v for _, _, v in r["intervals"]]
        if name == "transfer_cube/act/000005":
            assert r["status"] == "failed" and r["captions"] == 0 and texts == [None, None]
            assert r["failure"]["kind"] == "cuda_out_of_memory" and r["failure"]["ordinal"] == 0
            attempted, = r["ordered_inputs"]["caption"]
            assert attempted[1:] == [12582, 512]
            continue
        assert r["status"] == "complete" and r["captions"] == len(texts) and all(texts)
        assert digest(texts) == r["captions_sha256"]
        cost.check_episode(r, sources[name], durations[name], 3, original["episodes"][0]["parameter_bytes_by_device"])
        if name in controls:
            assert all(r[k] == controls[name][k] for k in cost.CONTENT)


def test_four_gpu_export_matches_the_complete_run(tmp_path, capsys):
    stream = report("cost-stream")
    result, complete, reached, shared, raw = check.verify(stream, report("cost-bounded"), report("cost-labels"))
    assert (complete, reached, shared) == (11, 66, 22)
    assert result["gpu_seconds"] == 4264 and result["completed"] == 12
    assert result["gpu_seconds_per_source_minute"] == pytest.approx(4264 * 60 / 448.4)
    assert sha256(raw).hexdigest() == "7b060dd9bac2b0a3b735d9d90e03ac1fd60750366f3f9e9e309c72fbf434812f"
    path = tmp_path / "labels.jsonl"
    check.main(["--export", str(path)])
    assert "incomplete run prevents a savings estimate" in capsys.readouterr().out
    assert path.read_bytes() == raw
    assert [json.loads(line) for line in raw.splitlines()] == report("cost-labels")
    with pytest.raises(FileExistsError):
        check.main(["--export", str(path)])
    assert path.read_bytes() == raw


@pytest.mark.parametrize(("target", "path", "value"), [
    ("stream", ("resume", "fresh_model_calls"), 1),
    ("stream", ("allocation", "elapsed_seconds"), 1566),
    ("bounded", ("headroom_gib",), 8),
    ("bounded", ("devices",), []),
    ("bounded", ("episodes", 2, "failure", "stage"), "segment"),
    ("stream", ("fresh", "candidate", "episodes", 4, "pipeline_sha256"), "0" * 64),
    ("bounded", ("episodes", 2, "ordered_inputs", "caption", 0, 0), "0" * 64),
    ("bounded", ("episodes", 2, "intervals", 1, 2), "spurious label"),
    ("bounded", ("episodes", 4, "intervals", 0, 0), 1.1),
    ("bounded", ("allocation", "state"), "COMPLETED"),
    ("labels", (0, "effective_caption"), "edited"),
])
def test_reject_changes_to_records_or_missing_work(target, path, value):
    inputs = {key: report("cost-" + key) for key in ("stream", "bounded", "labels")}
    row = inputs[target]
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] = value
    with pytest.raises(ValueError):
        check.verify(**inputs)
