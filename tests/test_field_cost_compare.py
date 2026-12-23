"""Synthetic parent receipts and extra rows for the CPU comparison checker."""
from copy import deepcopy
import json
import math

import pytest

from bir.workflow import digest
from scripts import field_cost_compare as cost
from scripts.field_memory_check import report


def receipt(cards, elapsed):
    """Use the public three-attempt results to exercise the 12-recording join."""
    historic = report("hardware")["paired"]["candidate"]
    prior = report("gdn-repro")
    checks = prior["fresh"]
    checks["schema"] = "bir.field.cost-panel.v1"
    c = checks["candidate"]
    prior["allocation"].update(gpu_count=cards, elapsed_seconds=elapsed)
    prior["resume"]["resumed_stages"] = 24
    c.update(workload_sha256=cost.WORKLOAD, gpu_report_sha256=digest([cards, elapsed]),
             gpu_capacity_seconds=cards*c["subprocess_seconds"])
    template = c["episodes"][0]
    if cards == 4:
        c.update(condition=cost.STREAM, headroom_gib=8, devices=historic["devices"])
        del c["bounded_gdn"]
        for key in ("placement_sha256", "parameter_bytes_by_device"):
            template[key] = historic["episodes"][0][key]
    sources = cost.cameras()
    old = {row["id"]: row for row in historic["episodes"]}
    c["episodes"] = []
    for media in report("media")["episodes"]:
        name = media["id"]
        row = deepcopy(template)
        row.update(id=name, source_sha256=sources[name], duration_s=media["duration_s"])
        if name in old:
            for key in (*cost.CONTENT, "captions", "native_inputs", "temporal_windows"):
                row[key] = old[name][key]
        row["ordered_inputs"] = deepcopy(prior["ordered_inputs"].get(name, prior["ordered_inputs"][template["id"]]))
        c["episodes"].append(row)
    c["captions"] = sum(r["captions"] for r in c["episodes"])
    c["native_inputs"] = c["timing"]["generation_calls"] = sum(r["native_inputs"] for r in c["episodes"])
    if cards == 3:
        lengths = [x[1] for r in c["episodes"] for x in r["ordered_inputs"]["caption"]]
        c["bounded_gdn"].update(calls_per_layer=len(lengths), tokens_per_layer=sum(lengths),
                                windows_per_layer=sum(math.ceil(t/2048) for t in lengths))
    return prior


def test_reverse_repeat_counts_full_allocations_once():
    runs = [receipt(4, 600), receipt(3, 700), receipt(3, 900), receipt(4, 660)]
    result = cost.compare(runs)
    assert result["compatible"] and not result["lower_in_every_pair"]
    assert result["groups"]["previous_gpu"]["native_inputs"] == [13]*4
    assert result["groups"]["previous_gpu"]["captions"] == [5]*4
    assert result["groups"]["new_gpu"]["episodes"] == 9
    assert result["groups"]["new_gpu"]["source_s"] == pytest.approx(363.95)
    assert result["source_s"] == pytest.approx(448.4)
    assert result["runs"][0]["gpu_seconds_per_source_minute"] == pytest.approx(2400*60/448.4)
    assert result["allocation_delta_s_bounded_minus_stream"] == [100, 240]
    assert result["observed_gpu_seconds_reduction_pct"] == pytest.approx([12.5, -6000/2640])
    assert result["reduction_range_pct"] == pytest.approx([-6000/2640, 12.5])
    assert result["aggregate_gpu_seconds"] == {cost.STREAM: 5040, cost.BOUNDED: 4800}
    assert result["aggregate_reduction_pct"] == pytest.approx(24000/5040)


def test_only_two_positive_pairs_support_a_repeated_reduction():
    b, a = receipt(3, 700), receipt(4, 600)
    assert "lower_in_every_pair" not in cost.compare([b, a])
    assert cost.compare([b, a, receipt(4, 650), receipt(3, 750)])["lower_in_every_pair"]


def test_break_even_and_duplicate_rejection():
    a, b = receipt(4, 600), receipt(3, 800)
    result = cost.compare([a, b])
    assert "lower_in_every_pair" not in result and result["observed_gpu_seconds_reduction_pct"] == [0.]
    for runs in ([a], [a, b, a, b], [a, b, b, a], [a, a], [a, b, receipt(3, 980)]):
        with pytest.raises(ValueError):
            cost.compare(runs)


@pytest.mark.parametrize("setting", [
    "allocation.state", "allocation.exit_code", "allocation.restart_index", "allocation.elapsed_seconds",
    "allocation.gpu_count", "resume.resumed_stages", "resume.fresh_stage_attempts",
    "resume.fresh_model_calls", "resume.original_evidence_unchanged", "code_commit",
    "fresh.flora_revision", "fresh.model_revisions", "fresh.candidate.shared_contract_sha256",
    "fresh.candidate.workload_sha256", "fresh.candidate.allocator", "fresh.candidate.runtime_sha256",
    "fresh.candidate.headroom_gib", "fresh.candidate.episodes", "fresh.candidate.bounded_gdn.layers",
])
def test_invalid_run_never_produces_savings(setting):
    a, b = receipt(4, 600), receipt(3, 500)
    target = b
    *prefix, key = setting.split(".")
    for part in prefix:
        target = target[part]
    target[key] = [] if key == "episodes" else "f"*64
    with pytest.raises(ValueError):
        cost.compare([a, b])


@pytest.mark.parametrize("key", ["source_sha256", "duration_s", "ordered_inputs", "native_inputs"])
def test_new_gpu_episode_integrity(key):
    a, b = receipt(4, 600), receipt(3, 500)
    row = b["fresh"]["candidate"]["episodes"][3]
    row[key] = {} if key == "ordered_inputs" else 99
    with pytest.raises(ValueError):
        cost.compare([a, b])


def test_historical_agreement_and_repeat_consistency():
    a, b = receipt(4, 600), receipt(3, 500)
    for run in (a, b):
        run["fresh"]["candidate"]["episodes"][0]["captions_sha256"] = "7"*64
    out = cost.compare([a, b])
    assert out["mismatches"] == {cost.SAMPLE[0]: ["historical_captions_sha256"]}
    assert "lower_in_every_pair" not in out
    c, d = deepcopy(b), deepcopy(a)
    for num, run in enumerate((c, d)):
        run["fresh"]["candidate"]["gpu_report_sha256"] = digest(num)
        run["fresh"]["candidate"]["episodes"][4]["pipeline_sha256"] = "2"*64
    assert len(cost.compare([a, b, c, d])["mismatches"]) == 2


def test_cli_preserves_content_differences(tmp_path):
    a, b = receipt(4, 600), receipt(3, 500)
    paths = [tmp_path / s for s in ("a.json", "b.json")]
    out = tmp_path / "comparison.json"
    args = ["--runs", *map(str, paths), "--output", str(out)]
    for path, run in zip(paths, (a, b), strict=True):
        path.write_text(json.dumps(run))
    cost.main(args)
    assert json.loads(out.read_text())["aggregate_reduction_pct"] == 37.5
    row = b["fresh"]["candidate"]["episodes"][3]
    row["intervals_sha256"] = "8"*64
    paths[1].write_text(json.dumps(b))
    with pytest.raises(FileExistsError):
        cost.main(args)
    args[-1] = str(tmp_path / "mismatch.json")
    with pytest.raises(SystemExit, match="Content differs"):
        cost.main(args)
    comparison = json.loads((tmp_path / "mismatch.json").read_text())
    assert comparison["mismatches"] == {row["id"]: ["intervals_sha256"]}
    assert "observed_gpu_seconds_reduction_pct" not in comparison
    assert "aggregate_reduction_pct" not in comparison
