"""Verify a fresh three-camera ArmnetBench annotation and its unedited export.

The optional GPU receipts time fresh annotation processes through shutdown.
JSONL export, verification and queue time fall outside that boundary.
Use --bounded for a content comparison against the published four-card run.
Use --cost-panel for one fresh 12-episode run, without a historical comparison.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from bir import bounded_gdn
from bir.assets import asset_path
from bir.manifest import canonical_json, file_sha256
from bir.native import MODEL_REVISIONS, UPSTREAM_COMMIT, _json_digest
from bir.workflow import digest, read_database, records

if __package__:
    from .field_media import MANIFEST, PIN
else:
    from field_media import MANIFEST, PIN


ROLES = ["main", "left_wrist", "right_wrist"]
STAGES = ("segment", "caption")
MODELS = ("tempseg", "captioner")
SAMPLE = ["transfer_cube/act/000003", "open_lamp_door/act/000003", "insert_candle/act/000004"]
LOCK = json.loads(asset_path("configs/native-models.json").read_text())
HARDWARE_PIN = "f8e2c95c086144370b3db7579a0c46f1ddc5d9c7cf158b458316aaf4b1c045a3"
BOUNDED = dict(version=1, window_tokens=2048)
GDN_LAYERS = [i for i in range(64) if i % 4 != 3]
# (visible cards, placement headroom in GiB) for the two measured deployments.
COST_PLACEMENTS = {"robot-stream": (4, 8), "robot-bounded": (3, 4)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def seconds(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "Invalid timing")
    return value


def cameras():
    require(file_sha256(MANIFEST) == PIN, "Changed field media pin")
    return {e["id"]: {k: e["cameras"]["top" if k == "main" else k]["sha256"] for k in ROLES}
            for e in json.loads(MANIFEST.read_text())["episodes"]}


def runtime_breakdown(path):
    """Report nested timers separately. Manifest checks occur inside load."""
    loads = {k: [] for k in MODELS}
    verification = []
    generation = []
    with path.open() as stream:
        for line in stream:
            if not line.startswith(("BIR_RUNTIME ", "FLORA_RUNTIME ")):
                continue
            row = json.loads(line.split(" ", 1)[1])
            if row["event"] == "model_load_end" and row.get("status") == "complete":
                loads[row["kind"]].append(seconds(row["elapsed_s"]))
            if row["event"] == "manifest_full_verification":
                verification.append(seconds(row["elapsed_s"]))
            if row["event"] == "generation_end":
                generation.append(seconds(row["elapsed_s"]))
    require(all(len(v) == 1 for v in loads.values()), "Expected one verified load per model")
    require(verification and generation, "Missing native load or generation timing")
    return dict(load_s={key: v[0] for key, v in loads.items()},
                manifest_verification_within_load_s=sum(verification),
                generation_s=sum(generation), generation_calls=len(generation))


def traces(path, sources, *, bounded_snapshots=None, cost_panel=False):
    """Recompute each tensor metadata digest and bind it to a stage and ordinal."""
    result = defaultdict(list)
    bounded = bounded_snapshots is not None
    calls = tokens = windows = 0
    order = ("native_request_start", "generation_start", "generation_end", "native_request_end")
    step = 0
    request_order = []
    with path.open() as stream:
        for line in stream:
            if not line.startswith(("BIR_RUNTIME ", "FLORA_RUNTIME ")):
                continue
            event = json.loads(line.split(" ", 1)[1])
            name = event["event"]
            if name not in order:
                continue
            require(name == order[step], "Incomplete or nested request")
            if step in (0, 3):
                key = (event["episode_id"], event["stage"])
                require(key[0] in sources and event["source_sha256"] == sources[key[0]]
                        and key[1] in STAGES and event["request_ordinal"] == len(result[key]),
                        "Wrong source, stage or request ordinal")
                if step == 0:
                    active = key
                    request_order.append(key)
                else:
                    require(key == active and event["status"] == "complete", "Request failed")
                    if bounded and key[1] == "caption":
                        # Avoiding a short tail redistributes a group between
                        # the last two windows without changing their count.
                        calls += 1
                        tokens += identity[1]
                        windows += math.ceil(identity[1] / BOUNDED["window_tokens"])
                        expected = dict(**BOUNDED, group_tokens=64, layers=GDN_LAYERS,
                                        calls=[calls] * 48, tokens=[tokens] * 48, windows=[windows] * 48)
                        require(canonical_json(event.get("bounded_gdn")) == canonical_json(expected),
                                "Missing or incorrect bounded GDN request counters")
                        bounded_snapshots[key[0]] = expected
                    else:
                        require("bounded_gdn" not in event, "Unexpected bounded GDN request")
                    result[key].append(identity)
            elif step == 1:
                tensors = event["input_tensors"]
                require({"input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw"} <= tensors.keys() and
                        all(re.fullmatch("[0-9a-f]{64}", t["sha256"]) for t in tensors.values())
                        and _json_digest(tensors) == event["input_tensor_digest"], "Invalid tensor digest")
                identity = [event["input_tensor_digest"], event["input_tokens"], event["output_limit"]]
                if cost_panel or (bounded and active[1] == "caption"):
                    require(type(identity[1]) is int and identity[1] > 0
                            and tensors["input_ids"].get("shape") == [1, identity[1]],
                            "Invalid prefill length")
                if cost_panel:
                    require(identity[2] == (1024 if active[1] == "segment" else 512),
                            "Changed native generation limit")
            else:
                require(event["complete"] is True and event["generated_tokens"] > 0 and
                        [event["input_tokens"], event["output_limit"]] == identity[1:], "Generation failed")
            step = (step + 1) % len(order)
    require(not step and set(result) == {(e, stage) for e in sources for stage in STAGES},
            "Missing native requests")
    expected = [(e, stage) for stage in STAGES for e in sources for _ in result[e, stage]]
    require(request_order == expected, "Reordered native requests")
    return result


def placement(engine, *, bounded=False):
    placement_info = engine["placement"]["captioner"]
    mode = "bounded_gdn_v1" if bounded else "placement_adapted_native"
    require(engine["mode"] == mode and ("bounded_gdn" in engine) == bounded and engine["request_batch_size"] == 1
            and placement_info["feasibility"] == "passed" and placement_info["policy"] == "placement_only",
            "Wrong placement policy")
    audit = engine["model_verification"]
    adapter = audit["tempseg"]["ADAPTER_VALUE_VERIFICATION.json"]
    require(adapter["all_saved_values_exact_before_and_after_placement"] is True
            and adapter["merged"] is False and adapter["adapter_sha256"] == LOCK["tempseg"]["adapter_sha256"],
            "Unverified adapter")
    weights = {}
    for kind in MODELS:
        gdn = audit[kind]["gdn" if kind == "captioner" else "GDN_VALUE_VERIFICATION.json"]
        require(all(gdn[key] is True for key in ("all_runtime_fp32", "all_values_equal_saved_checkpoint",
                                                "checked_after_final_device_placement")), "Unverified GDN")
        r = engine["residency"][kind]
        devices = r["parameter_bytes_by_device"]
        require(r["all_parameters_and_nonempty_buffers_on_cuda"] is True and devices
                and all(re.fullmatch(r"cuda:\d+", k) for k in set(devices) | set(r["buffer_devices"]))
                and all(type(b) is int and b > 0 for b in devices.values())
                and all(re.fullmatch(r"(cuda:)?\d+", v) for v in r["device_map"].values())
                and set(r["parameter_dtypes"]) == {"torch.bfloat16", "torch.float32"},
                "Missing native CUDA residency")
        weights[kind] = devices
    require(sum(weights["captioner"].values()) == placement_info["native_weight_bytes_estimate"]
            and len(weights["captioner"]) in (3, 4)
            and set(weights["captioner"]) == {f"cuda:{i}" for i in range(len(weights["captioner"]))}
            and set(weights["tempseg"]) == {"cuda:0"}, "Unexpected GPU placement")
    return weights


def episode(identity, segment, caption, requests, streaming, *, bounded=False):
    name, hashes = identity["id"], identity["source_sha256"]
    engine = caption["engine"]
    body = {k: v for k, v in segment.items() if k != "stage_digest"}
    require(segment["stage_digest"] == _json_digest(body)
            and segment["instruction_sha256"] == sha256(identity["instruction"].encode()).hexdigest()
            and segment["yam32"] is False, "Segmentation checkpoint mismatch")
    require(segment["source_commit"] == engine["source_commit"] == UPSTREAM_COMMIT
            and segment["input_sha256"] == caption["input_sha256"] == hashes
            and segment["profile"] == caption["profile"] == "YAM" and caption["camera_roles"] == ROLES
            and segment["model_revisions"] == caption["model_revisions"]
            and {k: v["revision"] for k, v in caption["model_revisions"].items()} == MODEL_REVISIONS,
            "Native source, camera or model mismatch")
    require(segment["engine"]["residency"]["tempseg"] == engine["residency"]["tempseg"]
            and engine["model_load_counts"] == dict.fromkeys(MODELS, 1), "Unexpected model lifecycle")
    pipeline = caption["pipeline"]
    windows, plans = pipeline["temporal_windows"], pipeline["caption_inputs"]
    rows = caption["segments"]
    require(windows == segment["temporal_audit"] and len(windows) == len(requests[name, "segment"])
            and len(rows) == len(plans) == len(segment["segments"]) == len(requests[name, "caption"]),
            "Generation count differs from annotation")
    duration = seconds(caption["duration_s"])
    require(duration == segment["duration_s"], "Source clock changed")
    intervals, texts = [], []
    for row, target, plan in zip(rows, segment["segments"], plans, strict=True):
        interval = [row["start_s"], row["end_s"]]
        require(interval == [target["start_s"], target["end_s"]] and 0 <= interval[0] < interval[1] <= duration + .001
                and row["status"] == "complete" and row["caption"].strip() and plan["camera_layout"] == "YAM",
                "Invalid interval or incomplete label")
        intervals.append(interval)
        texts.append(row["caption"])
    inputs = [requests[name, stage] for stage in STAGES]
    report = dict(id=name, duration_s=duration, source_sha256=hashes, captions=len(texts),
                  temporal_windows=len(windows), native_inputs=len(windows) + len(texts),
                  native_inputs_sha256=digest(inputs), intervals_sha256=digest(intervals),
                  captions_sha256=digest(texts), pipeline_sha256=digest(pipeline),
                  parameter_bytes_by_device=placement(engine, bounded=bounded),
                  placement_sha256=digest(engine["residency"]),
                  stage_elapsed_s={k: seconds(engine["stage_elapsed_s"][k]) for k in MODELS})
    stats = engine.get("robot_stream")
    if streaming:
        require(stats and stats == segment["engine"]["robot_stream"] and stats["hits"] > 0
                and stats["hits"] + stats["fallbacks"] == len(windows), "Missing stream evidence")
        report["stream"] = {k: int(stats[k]) for k in ("hits", "fallbacks", "planned_windows")}
    else:
        require(stats is None, "Baseline used stream")
    return report


def cost_placement(path, gpu, episodes):
    """Bind the pre-generation tensor map to the GPU receipt and all saved captions."""
    require(path.is_file() and file_sha256(path) == gpu.get("placement_file_sha256"),
            "Missing or changed placement file")
    receipt = json.loads(path.read_text())
    residency = receipt.get("residency", {})
    devices = receipt.get("tensor_devices", {})
    placement_hash = digest(residency)
    require(receipt.get("schema") == "bir.field.placement.v1"
            and receipt.get("condition") == gpu["condition"]
            and receipt.get("gpu_count") == len(gpu["gpu_memory"])
            and receipt.get("load_counts") == dict.fromkeys(MODELS, 1)
            and set(devices) == set(residency) == set(MODELS)
            and receipt.get("placement_sha256") == placement_hash
            and all(row["placement_sha256"] == placement_hash for row in episodes),
            "Placement receipt differs from the completed run")
    for model in MODELS:
        parameters = devices[model].get("parameters", {})
        buffers = devices[model].get("buffers")
        audit = residency[model]
        require(isinstance(parameters, dict) and isinstance(buffers, dict)
                and len(parameters) == sum(audit["parameter_dtypes"].values())
                and set(parameters.values()) == set(audit["parameter_bytes_by_device"])
                and dict(Counter(buffers.values())) == audit["buffer_devices"],
                "Incomplete or inconsistent tensor placement")
    return digest(devices)


def verify(directory, export, condition, gpu_report=None, *, cost_panel=False):
    def read(name):
        return json.loads((directory / name).read_text())

    metadata, summary = read("run-metadata.json"), read("summary.json")
    contract = metadata["contract"]
    bounded = condition == "robot-bounded"
    if cost_panel:
        require(gpu_report and condition in COST_PLACEMENTS, "Expected a GPU receipt for a cost panel condition")
        cards, headroom = COST_PLACEMENTS[condition]
        require(contract["captioner_headroom_gib"] == headroom, "Unexpected cost panel headroom")
    require(digest(contract) == metadata["contract_sha256"] == summary["contract_sha256"]
            and contract["native_model_lock"] == LOCK
            and contract["condition"] == summary["condition"] == condition and contract["batch_size"] == 1,
            "Unexpected native contract")
    if bounded:
        require(canonical_json(contract.get("bounded_gdn")) == canonical_json(BOUNDED)
                and contract["engine_source_sha256"].get("bounded_gdn.py") == file_sha256(Path(bounded_gdn.__file__)),
                "Unexpected bounded GDN contract or implementation")
    else:
        require("bounded_gdn" not in contract, "Unexpected bounded GDN contract")
    frozen = read("workflow-inputs.json")["identities"]
    known = cameras()
    sources = {i["id"]: i["source_sha256"] for i in frozen}
    if cost_panel:
        require(len(known) == 12 and list(sources) == list(known), "Expected all 12 recordings in manifest order")
    elif bounded:
        require(list(sources) in (SAMPLE[:1], SAMPLE), "Use the first pilot episode or the full sample")
    require(sources and (cost_panel or list(sources) == SAMPLE[:len(frozen)]) and len(sources) == len(frozen)
            and all(known[i["id"]] == i["source_sha256"] and i["profile"] == "yam"
                    and i["yam32"] is False and i["instruction"] == "" for i in frozen), "Unexpected workload")
    identities = [dict(f, contract=contract) for f in frozen]
    expected = {digest(i): i for i in identities}
    keys = {(rid, stage) for rid in expected for stage in STAGES}
    requests, attempts = read_database(directory)
    require({r["request_id"]: json.loads(r["identity_json"]) for r in requests} == expected
            and summary["complete"] is True and summary["fresh_stage_attempts"] == len(keys)
            and summary["resumed_stages"] == 0 and not (directory / "precomputed.json").exists(),
            "Expected a complete fresh run")
    for rows, field in [(attempts, "state"), (summary["attempts"], "state"), (summary["records"], "status")]:
        require(len(rows) == len(keys) and {(r["request_id"], r["stage"]) for r in rows} == keys
                and all(r[field] == "complete" and r.get("number", r.get("attempt")) == 1 for r in rows),
                "Incomplete or repeated stage")
    require(all(r["fresh_execution"] is True and r["id"] == expected[r["request_id"]]["id"]
                for r in summary["records"]) and [(r["request_id"], r["stage"]) for r in summary["records"]]
            == [(rid, stage) for stage in STAGES for rid in expected], "Stale or reordered stage")
    labels = records(directory)
    require(labels and all(r["inference_status"] == "complete" and not r["review_revision"] for r in labels)
            and export.read_bytes() == "".join(canonical_json(r) + "\n" for r in labels).encode(),
            "Incomplete, edited or mismatched export")
    snapshots = {} if bounded else None
    log = traces(directory / "inference.log", sources, bounded_snapshots=snapshots, cost_panel=cost_panel)
    payloads = {(r["request_id"], r["stage"]): json.loads(r["payload_json"]) for r in attempts}
    episodes = []
    for rid, identity in expected.items():
        caption = payloads[rid, "caption"]
        require(read(f"annotations/{rid}.caption.json") == caption, "Serialized caption differs from database")
        if bounded:
            engine = caption["engine"]
            require(canonical_json(engine.get("bounded_gdn")) == canonical_json(snapshots[identity["id"]]),
                    "Bounded GDN episode counters differ from trace")
        if bounded or cost_panel:
            require(caption["engine"]["placement"]["captioner"].get("headroom_gib") == contract["captioner_headroom_gib"],
                    "Placement headroom differs from contract")
        episodes.append(episode(identity, payloads[rid, "segment"], caption, log, bounded or condition == "robot-stream",
                                bounded=bounded))
        if cost_panel:
            episodes[-1]["ordered_inputs"] = {stage: log[identity["id"], stage] for stage in STAGES}
    require(len({r["placement_sha256"] for r in episodes}) == 1, "Placement changed across episodes")
    deployment = {"condition", "bounded_gdn"}
    if cost_panel:
        deployment.add("captioner_headroom_gib")
    result = dict(condition=condition, episodes=episodes, export_sha256=file_sha256(export),
                  shared_contract_sha256=digest({k: v for k, v in contract.items() if k not in deployment}),
                  workload_sha256=digest(frozen), cli_workflow_s=seconds(summary["total_cli_workflow_s"]),
                  captions=len(labels), native_inputs=sum(e["native_inputs"] for e in episodes))
    if bounded or cost_panel:
        result.update(headroom_gib=contract["captioner_headroom_gib"], runtime_sha256=digest(contract["runtime"]))
    if bounded:
        audit = snapshots[frozen[-1]["id"]]
        require(audit["windows"][0] > audit["calls"][0], "No prefill exceeded the GDN window")
        result["bounded_gdn"] = dict(**BOUNDED, layers=len(GDN_LAYERS), calls_per_layer=audit["calls"][0],
                                     tokens_per_layer=audit["tokens"][0], windows_per_layer=audit["windows"][0])
    if gpu_report:
        result["timing"] = runtime_breakdown(directory / "inference.log")
        require(result["timing"]["generation_calls"] == result["native_inputs"],
                "Missing generation timing")
        gpu = json.loads(gpu_report.read_text())
        wall = seconds(gpu["subprocess_seconds"])
        expected_devices = len(episodes[0]["parameter_bytes_by_device"]["captioner"])
        require(gpu["schema"] == "bir.field.gpu.v1" and gpu["condition"] == condition
                and gpu.get("summary_sha256") == file_sha256(directory / "summary.json")
                and gpu["subprocess_exit"] == gpu["cli_exit"] == 0
                and wall >= seconds(gpu["cli_seconds"]) >= result["cli_workflow_s"]
                and [d["device"] for d in gpu["gpu_memory"]] == list(range(expected_devices))
                and all("3090" in d["model"] and 0 < d["peak_allocated_bytes"] <= d["peak_reserved_bytes"]
                        for d in gpu["gpu_memory"]) and gpu["allocated_gpu_seconds"] == expected_devices * wall,
                "GPU receipt does not describe a completed multi-GPU run")
        if bounded or cost_panel or "allocator" in gpu:
            alloc = gpu.get("allocator", {})
            require(alloc.get("backend") in ("native", "cudaMallocAsync")
                    and re.fullmatch("[0-9a-f]{64}", alloc.get("settings_sha256", ""))
                    and type(alloc.get("expandable_segments_requested")) is bool
                    and all(0 < d["samples"] and d["sample_errors"] == 0 and
                            d["peak_reserved_bytes"] <= d["total_bytes"] for d in gpu["gpu_memory"]),
                    "Missing allocator or device telemetry")
            result.update(allocator=alloc, devices=gpu["gpu_memory"])
        if cost_panel:
            require(expected_devices == cards, "Wrong number of GPUs for this condition")
            require(result["allocator"] == expanded_allocator(), "Different cost panel allocator")
            path = gpu_report.with_name(condition + ".placement.json")
            result["tensor_devices_sha256"] = cost_placement(path, gpu, episodes)
            result["placement_file_sha256"] = gpu["placement_file_sha256"]
            # Keep private identifiers and arbitrary telemetry fields out of public receipts.
            fields = ("device", "model", "total_bytes", "samples", "sample_errors", "max_used_mib",
                      "mean_utilization_pct", "peak_allocated_bytes", "peak_reserved_bytes")
            require(all(d["model"] == "NVIDIA GeForce RTX 3090" and
                        all(type(d[k]) in (int, float) and math.isfinite(d[k]) for k in fields if k != "model")
                        for d in result["devices"]), "Unexpected cost panel telemetry")
            result["devices"] = [{k: d[k] for k in fields} for d in result["devices"]]
        result.update(subprocess_seconds=wall, gpu_capacity_seconds=expected_devices * wall,
                      gpu_report_sha256=file_sha256(gpu_report))
    return result


def expanded_allocator():
    options = dict(PYTORCH_ALLOC_CONF="expandable_segments:True", PYTORCH_CUDA_ALLOC_CONF=None,
                   PYTORCH_NO_CUDA_MEMORY_CACHING=None)
    return dict(backend="native", settings_sha256=digest(options), expandable_segments_requested=True)


def compare(candidate, baseline):
    require(all(candidate[k] == baseline[k] for k in ("workload_sha256", "shared_contract_sha256")),
            "Workload, order, engine or runtime changed")
    fields = ("native_inputs_sha256", "intervals_sha256", "captions_sha256", "pipeline_sha256", "placement_sha256")
    matches = {k.removesuffix("_sha256"): all(a[k] == b[k] for a, b in
               zip(candidate["episodes"], baseline["episodes"], strict=True)) for k in fields}
    result = dict(matches=matches, compatible=all(matches.values()))
    if "allocator" in candidate or "allocator" in baseline:
        require(candidate.get("allocator") == baseline.get("allocator"),
                "Mismatched or unknown CUDA allocator settings")
    if candidate["condition"] == "robot-bounded":
        require(baseline["condition"] == "robot-stream" and candidate.get("allocator") == expanded_allocator(),
                "Expected the stock streaming control with expandable segments requested in both processes")
    if result["compatible"] and "subprocess_seconds" in baseline and "subprocess_seconds" in candidate:
        result["baseline_over_candidate_time"] = baseline["subprocess_seconds"] / candidate["subprocess_seconds"]
    return result


def compare_bounded(candidate):
    """Check output identity only. A historical run cannot measure a speedup."""
    path = asset_path("reports/field-hardware.json")
    require(file_sha256(path) == HARDWARE_PIN, "Changed four-card reference")
    published = json.loads(path.read_text())
    paired = published["paired"]
    reference = paired["candidate"]
    rows = candidate["episodes"]
    ids = [r["id"] for r in rows]
    require(candidate["condition"] == "robot-bounded" and ids in (SAMPLE[:1], SAMPLE)
            and reference["condition"] == "robot-stream" and paired["manifest_sha256"] == PIN
            and paired["flora_revision"] == UPSTREAM_COMMIT and paired["model_revisions"] == MODEL_REVISIONS,
            "Unexpected bounded comparison or reference")
    # The pilot covers only the first item. Use its published workload hash
    # but always take content digests from the paired four-card process.
    pilot = len(rows) == 1
    workload = published["pilot"]["candidate"] if pilot else reference
    fields = ("id", "source_sha256", "duration_s", "captions", "temporal_windows", "native_inputs",
              "native_inputs_sha256", "intervals_sha256", "captions_sha256", "pipeline_sha256")
    pairs = list(zip(rows, reference["episodes"][:len(rows)], strict=True))
    matches = {field: all(a[field] == b[field] for a, b in pairs) for field in fields}
    matches.update(workload=candidate["workload_sha256"] == workload["workload_sha256"],
                   runtime=candidate["runtime_sha256"] == digest(reference["runtime"]),
                   parameter_bytes=all(sum(a["parameter_bytes_by_device"][kind].values()) ==
                                       sum(b["parameter_bytes_by_device"][kind].values())
                                       for a, b in pairs for kind in MODELS))
    count = len(rows[0]["parameter_bytes_by_device"]["captioner"])
    headroom = candidate["headroom_gib"]
    target = count == 3 and headroom == 4
    measured = target and all(matches.values()) and bool(candidate.get("gpu_report_sha256"))
    return dict(compatible=all(matches.values()), matches=matches, scope="pilot" if pilot else "sample",
                measured_target_pass=measured, full_sample_pass=measured and not pilot,
                reference_sha256=HARDWARE_PIN, reference_condition=reference["condition"],
                target_three_gpus_4_gib=target,
                placement_changed=rows[0]["placement_sha256"] != reference["episodes"][0]["placement_sha256"],
                gpu_count_delta=count - len(reference["devices"]),
                headroom_gib_delta=headroom - reference["headroom_gib"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run-dir", "export", "baseline-dir", "baseline-export", "output"):
        parser.add_argument("--" + flag, type=Path, required=not flag.startswith("baseline"))
    parser.add_argument("--gpu-report", type=Path, help="Candidate field_gpu_run.py receipt")
    parser.add_argument("--baseline-gpu-report", type=Path, help="Baseline field_gpu_run.py receipt")
    parser.add_argument("--bounded", action="store_true",
                        help="Verify robot-bounded content against the published robot-stream run")
    parser.add_argument("--cost-panel", action="store_true",
                        help="Verify a single 12-recording run using the condition in --gpu-report")
    parser.add_argument("--stock-dir", type=Path, help="Fresh same-hardware robot-stream run to compare with --bounded")
    parser.add_argument("--stock-export", type=Path)
    parser.add_argument("--stock-gpu-report", type=Path)
    args = parser.parse_args(argv)
    stock = (args.stock_dir, args.stock_export, args.stock_gpu_report)
    if args.cost_panel and (not args.gpu_report or args.bounded or any(stock) or args.baseline_dir
                            or args.baseline_export or args.baseline_gpu_report):
        parser.error("--cost-panel requires --gpu-report and excludes --bounded, stock and baseline options")
    if any(stock) and not (args.bounded and all(stock) and args.gpu_report):
        parser.error("Use --bounded, both GPU receipts, --stock-dir and --stock-export together")
    if args.bounded and (args.baseline_dir or args.baseline_export or args.baseline_gpu_report):
        parser.error("--bounded uses the frozen four-card reference. Omit baseline options.")
    if bool(args.baseline_dir) != bool(args.baseline_export):
        parser.error("Supply both baseline arguments together")
    if bool(args.baseline_gpu_report) != bool(args.baseline_dir and args.gpu_report):
        parser.error("Use matching GPU report options for paired runs")
    condition = "robot-bounded" if args.bounded else "robot-stream"
    if args.cost_panel:
        condition = json.loads(args.gpu_report.read_text())["condition"]
    report = dict(schema="bir.field.cost-panel.v1" if args.cost_panel else "bir.field.native.v1",
                  manifest_sha256=PIN, flora_revision=UPSTREAM_COMMIT,
                  model_revisions=MODEL_REVISIONS,
                  candidate=verify(args.run_dir, args.export, condition, args.gpu_report, cost_panel=args.cost_panel))
    if args.bounded:
        report["comparison"] = compare_bounded(report["candidate"])
        if args.stock_dir:
            report["stock"] = verify(args.stock_dir, args.stock_export, "robot-stream", args.stock_gpu_report)
            # Only compare times between fresh conditions after historical fidelity passes.
            if report["comparison"]["full_sample_pass"]:
                report["matched"] = compare(report["candidate"], report["stock"])
    elif args.baseline_dir:
        report["baseline"] = verify(args.baseline_dir, args.baseline_export, "optimized", args.baseline_gpu_report)
        report["comparison"] = compare(report["candidate"], report["baseline"])
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if "comparison" in report and not report["comparison"]["compatible"]:
        raise SystemExit("Native comparison differs. See the saved report.")
    if args.bounded and not report["comparison"]["measured_target_pass"]:
        raise SystemExit("Content matches, but the three-card configuration and measurement are required.")
    if args.stock_dir and not report.get("matched", {}).get("compatible"):
        raise SystemExit("Missing full sample or incompatible fresh stock comparison.")


if __name__ == "__main__":
    main()
