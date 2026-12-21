"""Check the published three-GPU FLORA evidence on CPU without videos or weights."""
import json

from bir.assets import asset_path
from bir.native import MODEL_REVISIONS, UPSTREAM_COMMIT
from bir.workflow import digest

if __package__:
    from .field_native_check import PIN, SAMPLE, STAGES, compare_bounded, require
else:
    from field_native_check import PIN, SAMPLE, STAGES, compare_bounded, require


def report(name):
    return json.loads(asset_path(f"reports/field-{name}.json").read_text())


def hardware(devices, snapshot):
    require([x["device"] for x in devices] == [0, 1, 2] and all(
        x["model"] == "NVIDIA GeForce RTX 3090"
        and 0 < x["peak_allocated_bytes"] <= x["peak_reserved_bytes"] <= x["total_bytes"]
        and x["samples"] > 0 and x["sample_errors"] == 0 for x in devices),
        "Incomplete device telemetry")
    for key in ("allocated_bytes", "reserved_bytes", "free_bytes"):
        require(len(snapshot[key]) == 3, "Missing device at model close")
    for i, x in enumerate(devices):
        require(0 < snapshot["allocated_bytes"][i] <= x["peak_allocated_bytes"]
                and snapshot["allocated_bytes"][i] <= snapshot["reserved_bytes"][i] <= x["peak_reserved_bytes"]
                and 0 <= snapshot["free_bytes"][i] <= x["total_bytes"], "Invalid memory snapshot")
    return [(x["device"], x["model"], x["total_bytes"]) for x in devices]


def check_bounded(run, labels):
    """Recompute the input and label hashes for the complete, ordered sample."""
    fresh = run["fresh"]
    candidate = fresh["candidate"]
    pilot = report("gdn-pilot")
    reference = pilot["fresh"]["candidate"]
    require(run["code_commit"] == pilot["code_commit"] and run["framework"] == pilot["framework"]
            and candidate["shared_contract_sha256"] == reference["shared_contract_sha256"]
            and fresh["schema"] == "bir.field.native.v1", "Different engine or framework")
    require(fresh["manifest_sha256"] == PIN and fresh["flora_revision"] == UPSTREAM_COMMIT
            and fresh["model_revisions"] == MODEL_REVISIONS, "Different source or models")
    comparison = compare_bounded(candidate)
    require(comparison == fresh["comparison"] and comparison["full_sample_pass"],
            "The four-GPU reference check failed")
    require(len(run["cuda_bf16_correct"]) == 3 and all(x is True for x in run["cuda_bf16_correct"])
            and candidate["native_inputs"] == candidate["timing"]["generation_calls"] == 13
            and len(labels) == candidate["captions"] == 5, "Incomplete hardware sample")
    hardware(candidate["devices"], run["bounded_before_captioner_close"])
    options = dict(PYTORCH_ALLOC_CONF="expandable_segments:True", PYTORCH_CUDA_ALLOC_CONF=None,
                   PYTORCH_NO_CUDA_MEMORY_CACHING=None)
    require(candidate["allocator"] == dict(backend="native", settings_sha256=digest(options),
            expandable_segments_requested=True), "Different allocator settings")
    ordered = run["ordered_inputs"]
    require(set(ordered) == set(SAMPLE), "Different episode set")
    for row in candidate["episodes"]:
        name = row["id"]
        require(all(row[k] == reference["episodes"][0][k]
                    for k in ("placement_sha256", "parameter_bytes_by_device")),
                f"Placement differs from three-GPU pilot for {name}")
        inputs = ordered[name]
        require(set(inputs) == set(STAGES) and len(inputs["segment"]) == row["temporal_windows"]
                and len(inputs["caption"]) == row["captions"]
                and digest([inputs[k] for k in STAGES]) == row["native_inputs_sha256"],
                f"Different model inputs for {name}")
        rows = sorted((x for x in labels if x["episode_id"] == name), key=lambda x: x["interval_index"])
        require([x["interval_index"] for x in rows] == list(range(row["captions"]))
                and all(x["source_sha256"] == row["source_sha256"] for x in rows)
                and digest([x["generated_caption"] for x in rows]) == row["captions_sha256"]
                and digest([[x["start_s"], x["end_s"]] for x in rows]) == row["intervals_sha256"],
                f"Different labels for {name}")
    require(candidate["bounded_gdn"] == dict(version=1, window_tokens=2048, layers=48,
            calls_per_layer=5, tokens_per_layer=54068, windows_per_layer=29), "Different window counts")
    resume = run["resume"]
    require(resume["status"] == "complete" and resume["elapsed_seconds"] > 0
            and resume["original_evidence_unchanged"] is True
            and resume["resumed_stages"] == 6 and resume["fresh_stage_attempts"] == 0
            and resume["fresh_model_calls"] == 0 and resume["returncode"] == 0, "Resume check failed")
    parent = run["allocation"]
    require(parent["gpu_count"] == 3 and parent["restart_index"] == 0
            and parent["elapsed_seconds"] >= candidate["subprocess_seconds"] >= candidate["cli_workflow_s"] > 0
            and candidate["gpu_capacity_seconds"] == 3 * candidate["subprocess_seconds"]
            and run["allocated_gpu_hours"] == parent["elapsed_seconds"] * 3 / 3600,
            "Inconsistent allocation time")
    return candidate


def check_pair(pair, labels):
    """The stock process reached only the first caption of each recording."""
    require(pair["schema"] == "bir.field.gdn-pair.v1", "Unexpected comparison schema")
    bounded = check_bounded(pair, labels)
    stock, parent = pair["stock"], pair["allocation"]
    require(parent["state"] == "FAILED" and parent["exit_code"] == "1:0"
            and stock["subprocess_exit"] == stock["cli_exit"] == 1
            and stock["completed_segment_stages"] == 3 and stock["completed_caption_stages"] == 0
            and stock["captioner_device_map_available"] is False
            and 0 < stock["subprocess_seconds"] <= parent["elapsed_seconds"] - bounded["subprocess_seconds"],
            "Incomplete stock run must retain its failure")
    devices = hardware(stock["gpu_memory"], stock["before_captioner_close"])
    require(devices == [(x["device"], x["model"], x["total_bytes"]) for x in bounded["devices"]],
            "Different control devices")
    require(stock["condition"] == "robot-stream" and stock["matching_segmentation_and_tempseg_residency"] is True
            and all(stock[k] == bounded[k] for k in ("workload_sha256", "shared_contract_sha256",
                                                     "headroom_gib", "allocator"))
            and stock["allocator"]["expandable_segments_requested"]
            and stock["before_captioner_close"]["allocated_bytes"]
            == pair["bounded_before_captioner_close"]["allocated_bytes"], "Different control settings")
    failures = stock["failed_caption_stages"]
    require([x["id"] for x in failures] == SAMPLE and all(
        x["error"] == "CUDA out of memory" and x["gpu"] == 1 and x["requested_mib"] > x["free_mib"] >= 0
        for x in failures), "Missing stock failure")
    expected = {name: {"segment": inputs["segment"], "caption": inputs["caption"][:1]}
                for name, inputs in pair["ordered_inputs"].items()}
    require(stock["reached_inputs"] == expected, "Different inputs in stock run")
    return bounded


def check_reproduction(pair, repro, labels):
    """Check both fresh runs against the four-GPU reference and each other."""
    first = check_pair(pair, labels)
    parent = repro["allocation"]
    require(repro["schema"] == "bir.field.gdn-repro.v1"
            and parent["state"] == "COMPLETED" and parent["exit_code"] == "0:0",
            "Expected a completed reproduction")
    second = check_bounded(repro, labels)
    require(first["gpu_report_sha256"] != second["gpu_report_sha256"],
            "Reused GPU report")
    require(pair["ordered_inputs"] == repro["ordered_inputs"], "Different ordered inputs")
    # Placement and parameter bytes were checked against the same pilot above.
    for a, b in zip(first["devices"], second["devices"], strict=True):
        require(all(a[k] == b[k] for k in ("total_bytes", "peak_allocated_bytes", "peak_reserved_bytes")),
                "Published device capacities or memory peaks differ")
    return first, second


if __name__ == "__main__":
    first, second = check_reproduction(report("gdn-pair"), report("gdn-repro"), report("labels"))
    print("Stock: 0/3 caption stages completed (GPU memory). All 11 attempted inputs matched.")
    print(f"Bounded: 3/3 completed twice ({first['subprocess_seconds']:.2f} s and "
          f"{second['subprocess_seconds']:.2f} s). Same placement and memory peaks.")
    print("Both runs match the four-GPU reference on all 13 inputs, 5 captions, intervals and plans.")
    print("Each CPU resume restored 6 stages with 0 new model calls. These checks use saved evidence.")
