"""Compare complete ArmnetBench deployments using saved evidence on CPU.

Pass --runs in execution order, either one pair or a pair and its reverse.
Each JSON object contains code_commit, allocation (one scheduler parent),
fresh (field_native_check.py --cost-panel) and resume (isolated receipt).
Only parent elapsed time enters the cost. Component times overlap that total.
"""
import argparse
import json
import math
from pathlib import Path
import re

from bir.assets import asset_path
from bir.manifest import file_sha256
from bir.native import MODEL_REVISIONS, UPSTREAM_COMMIT
from bir.workflow import digest

if __package__:
    from .field_native_check import (COST_PLACEMENTS, HARDWARE_PIN, PIN, SAMPLE, STAGES,
                                     cameras, expanded_allocator, require, seconds)
else:
    from field_native_check import (COST_PLACEMENTS, HARDWARE_PIN, PIN, SAMPLE, STAGES,
                                    cameras, expanded_allocator, require, seconds)


STREAM, BOUNDED = "robot-stream", "robot-bounded"
MEDIA_PIN = "a1e05be0bcd4a663626f4ab0ffe823808e12d07f286a9b025c7781d60a66b962"
WORKLOAD = "428dc55c454c0d6b1ef3cc4aad1aea2847a3a4f5bb2468887bc3d63b69b0f9ed"
CONTENT = ("native_inputs_sha256", "intervals_sha256", "captions_sha256", "pipeline_sha256")


def reference(name, pin):
    path = asset_path(f"reports/field-{name}.json")
    require(file_sha256(path) == pin, f"Changed {name} reference")
    return json.loads(path.read_text())


def check_episode(row, source, duration, count, weights):
    require(row["source_sha256"] == source and row["duration_s"] == duration,
            "Video source or duration changed")
    actual = row["parameter_bytes_by_device"]
    for model, cards in (("tempseg", 1), ("captioner", count)):
        devices = actual[model]
        require(set(devices) == {f"cuda:{i}" for i in range(cards)}
                and all(type(v) is int and v > 0 for v in devices.values())
                and sum(devices.values()) == sum(weights[model].values()), "Unexpected parameter placement")
    inputs = row["ordered_inputs"]
    require(set(inputs) == set(STAGES) and len(inputs["segment"]) == row["temporal_windows"] > 0
            and len(inputs["caption"]) == row["captions"] > 0
            and all(re.fullmatch("[0-9a-f]{64}", key) and type(tokens) is int and tokens > 0
                    and limit == (512 if stage == "caption" else 1024)
                    for stage in STAGES for key, tokens, limit in inputs[stage])
            and row["native_inputs"] == row["captions"] + row["temporal_windows"]
            and digest([inputs[s] for s in STAGES]) == row["native_inputs_sha256"]
            and all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in (*CONTENT, "placement_sha256")),
            "Incomplete input, label or placement evidence")


def check_run(run, sources, durations, baseline):
    parent, fresh, resume = run["allocation"], run["fresh"], run["resume"]
    c = fresh["candidate"]
    mode = c["condition"]
    require(mode in COST_PLACEMENTS, "Unknown deployment")
    n, headroom = COST_PLACEMENTS[mode]
    require(fresh["schema"] == "bir.field.cost-panel.v1" and fresh["manifest_sha256"] == PIN
            and fresh["flora_revision"] == UPSTREAM_COMMIT and fresh["model_revisions"] == MODEL_REVISIONS
            and c["runtime_sha256"] == digest(baseline["runtime"]) and c["headroom_gib"] == headroom
            and c["workload_sha256"] == WORKLOAD and ("bounded_gdn" in c) == (mode == BOUNDED),
            "Wrong model, runtime, workload or deployment")
    elapsed = parent["elapsed_seconds"]
    require(parent["state"] == "COMPLETED" and parent["exit_code"] == "0:0"
            and parent["restart_index"] == 0 and parent["gpu_count"] == n and parent["cpu_count"] == 4
            and type(elapsed) is int and elapsed >= seconds(c["subprocess_seconds"]) >= seconds(c["cli_workflow_s"])
            and c["gpu_capacity_seconds"] == n * c["subprocess_seconds"], "Invalid scheduler or process receipt")
    require(resume["status"] == "complete" and resume["returncode"] == 0
            and resume["resumed_stages"] == 2 * len(sources) and resume["original_evidence_unchanged"] is True
            and resume["fresh_stage_attempts"] == resume["fresh_model_calls"] == 0
            and seconds(resume["elapsed_seconds"]) + c["subprocess_seconds"] <= elapsed, "Invalid resume")
    require(c["allocator"] == expanded_allocator()
            and [d["device"] for d in c["devices"]] == list(range(n))
            and all(d["model"] == "NVIDIA GeForce RTX 3090" and d["samples"] > 0 and d["sample_errors"] == 0
                    and 0 < d["peak_allocated_bytes"] <= d["peak_reserved_bytes"] <= d["total_bytes"]
                    for d in c["devices"]), "Different allocator or incomplete GPU evidence")
    rows = c["episodes"]
    require([r["id"] for r in rows] == list(sources), "Expected all 12 recordings in manifest order")
    for row in rows:
        check_episode(row, sources[row["id"]], durations[row["id"]], n,
                      baseline["episodes"][0]["parameter_bytes_by_device"])
    if mode == BOUNDED:
        lengths = [x[1] for row in rows for x in row["ordered_inputs"]["caption"]]
        require(c["bounded_gdn"] == dict(version=1, window_tokens=2048, layers=48,
                calls_per_layer=len(lengths), tokens_per_layer=sum(lengths),
                windows_per_layer=sum(math.ceil(n_tokens / 2048) for n_tokens in lengths)),
                "Different bounded window counts")
    timing = c["timing"]
    require(c["captions"] == sum(r["captions"] for r in rows)
            and c["native_inputs"] == timing["generation_calls"] == sum(r["native_inputs"] for r in rows)
            and len({r["placement_sha256"] for r in rows}) == 1
            and all(r["parameter_bytes_by_device"] == rows[0]["parameter_bytes_by_device"] for r in rows),
            "Inconsistent request or placement summary")
    return dict(condition=mode, gpu_count=n, evidence_sha256=digest(run), completed=len(rows),
                allocation_s=elapsed, gpu_seconds=elapsed*n,
                gpu_seconds_per_source_minute=elapsed*n*60/math.fsum(durations.values()),
                subprocess_s=c["subprocess_seconds"], resume_s=resume["elapsed_seconds"],
                load_s=sum(seconds(timing["load_s"][model]) for model in ("tempseg", "captioner")),
                generation_s=seconds(timing["generation_s"]),
                peak_allocated_bytes=[d["peak_allocated_bytes"] for d in c["devices"]])


def compare(runs):
    require(len(runs) in (2, 4), "Supply one complete pair or two counterordered pairs")
    sources = cameras()
    media = reference("media", MEDIA_PIN)
    durations = {r["id"]: r["duration_s"] for r in media["episodes"]}
    require(list(sources) == list(durations) and len(sources) == 12, "Unexpected recording set")
    baseline = reference("hardware", HARDWARE_PIN)["paired"]["candidate"]
    old = {r["id"]: r for r in baseline["episodes"]}
    measurements = [check_run(run, sources, durations, baseline) for run in runs]
    order = [m["condition"] for m in measurements]
    require(set(order[:2]) == set(COST_PLACEMENTS) and (len(order) == 2 or order[2:] == order[1::-1]),
            "Expected a pair followed by its reverse")
    candidates = [run["fresh"]["candidate"] for run in runs]
    commit = runs[0]["code_commit"]
    require(re.fullmatch("[0-9a-f]{40}", commit) and all(r["code_commit"] == commit for r in runs),
            "Different engine commits")
    for field in ("shared_contract_sha256", "gpu_report_sha256"):
        values = {c[field] for c in candidates}
        require(len(values) == (len(runs) if field == "gpu_report_sha256" else 1)
                and all(re.fullmatch("[0-9a-f]{64}", v) for v in values), f"Invalid or mismatched {field}")

    groups = {}
    mismatches = {}
    for group, ids in (("previous_gpu", SAMPLE), ("new_gpu", [i for i in sources if i not in SAMPLE])):
        selected = [[row for row in c["episodes"] if row["id"] in ids] for c in candidates]
        groups[group] = dict(episodes=len(ids), source_s=math.fsum(durations[i] for i in ids),
                             captions=[sum(r["captions"] for r in rows) for rows in selected],
                             native_inputs=[sum(r["native_inputs"] for r in rows) for rows in selected])
        for rows in zip(*selected, strict=True):
            name = rows[0]["id"]
            differences = [key for key in CONTENT if len({r[key] for r in rows}) > 1]
            if name in old:
                differences.extend("historical_" + key for key in CONTENT if any(old[name][key] != r[key] for r in rows))
            if differences:
                mismatches[name] = differences
    result = dict(schema="bir.field.cost-comparison.v1", code_commit=commit, manifest_sha256=PIN,
                  source_s=math.fsum(durations.values()), groups=groups, runs=measurements,
                  mismatches=mismatches, compatible=not mismatches)
    if not mismatches:
        pairs = [{m["condition"]: m for m in measurements[i:i+2]} for i in range(0, len(runs), 2)]
        changes = [100 * (p[STREAM]["gpu_seconds"] - p[BOUNDED]["gpu_seconds"]) / p[STREAM]["gpu_seconds"]
                   for p in pairs]
        totals = {mode: sum(p[mode]["gpu_seconds"] for p in pairs) for mode in COST_PLACEMENTS}
        result.update(allocation_delta_s_bounded_minus_stream=[
                          p[BOUNDED]["allocation_s"] - p[STREAM]["allocation_s"] for p in pairs],
                      aggregate_gpu_seconds=totals,
                      aggregate_reduction_pct=100 * (totals[STREAM] - totals[BOUNDED]) / totals[STREAM],
                      observed_gpu_seconds_reduction_pct=changes,
                      reduction_range_pct=[min(changes), max(changes)])
        if len(pairs) == 2:
            result["lower_in_every_pair"] = all(v > 0 for v in changes)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = compare([json.loads(p.read_text()) for p in args.runs])
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["compatible"]:
        raise SystemExit("Content differs. See the saved comparison.")


if __name__ == "__main__":
    main()
