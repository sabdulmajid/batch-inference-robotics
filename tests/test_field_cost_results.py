"""Recompute coverage from the published intervals, including the failed recording."""
from bir.workflow import digest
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
