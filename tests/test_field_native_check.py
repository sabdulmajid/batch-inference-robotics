"""CPU-only synthetic traces exercising the hardware evidence checker."""
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import pytest

from bir import cli, workflow
from bir.native import MODEL_REVISIONS, UPSTREAM_COMMIT, _json_digest
from scripts import field_native_check as check


def engine():
    residency = dict(all_parameters_and_nonempty_buffers_on_cuda=True, buffer_devices={"cuda:0": 1},
                     parameter_bytes_by_device={"cuda:0": 12}, parameter_dtypes={"torch.bfloat16": 1, "torch.float32": 1},
                     device_map={})
    gdn = dict(all_runtime_fp32=True, all_values_equal_saved_checkpoint=True, checked_after_final_device_placement=True)
    audit = {"tempseg": {"ADAPTER_VALUE_VERIFICATION.json": {
        "all_saved_values_exact_before_and_after_placement": True, "merged": False,
        "adapter_sha256": check.LOCK["tempseg"]["adapter_sha256"]},
        "GDN_VALUE_VERIFICATION.json": gdn}, "captioner": {"gdn": gdn}}
    sharded = dict(residency, parameter_bytes_by_device={f"cuda:{i}": 12 for i in range(3)})
    return dict(mode="placement_adapted_native", source_commit=UPSTREAM_COMMIT, request_batch_size=1,
                placement={"captioner": dict(feasibility="passed", policy="placement_only",
                                             native_weight_bytes_estimate=36)}, model_verification=audit,
                stage_elapsed_s=dict.fromkeys(check.MODELS, 1.), model_load_counts=dict.fromkeys(check.MODELS, 1),
                residency=dict(tempseg=residency, captioner=sharded))


class Backend:
    """Exercise the real CLI, SQLite store, export and log wiring without a model."""
    def __init__(self, source, **kwargs):
        self.engine = engine()
        if kwargs.get("preparation_mode") == "robot-stream":
            self.engine["robot_stream"] = dict(hits=1, planned_windows=1, fallbacks=0)
        self.bounded = kwargs.get("bounded_gdn", False)
        if self.bounded:
            self.engine["mode"] = "bounded_gdn_v1"
            self.engine["placement"]["captioner"]["headroom_gib"] = kwargs["captioner_headroom_gib"]
            self.engine["bounded_gdn"] = dict(version=1, window_tokens=2048, group_tokens=64,
                layers=[i for i in range(64) if i % 4 != 3], calls=[0]*48, tokens=[0]*48, windows=[0]*48)

    def prepare(self, job):
        self.source = {role: sha256(Path(job["video" if role == "main" else role]).read_bytes()).hexdigest()
                       for role in check.ROLES}
        self.binding = dict(input_sha256=self.source, duration_s=2., profile="YAM",
                            model_revisions={k: dict(revision=v) for k, v in MODEL_REVISIONS.items()},
                            engine=self.engine)
        return job

    def emit(self, job, stage):
        print("BIR_RUNTIME", json.dumps(dict(event="model_load_end", status="complete",
              kind="tempseg" if stage == "segment" else "captioner", elapsed_s=.01)))
        print("FLORA_RUNTIME", json.dumps(dict(event="manifest_full_verification", elapsed_s=.001)))
        tag = dict(episode_id=job["id"], source_sha256=self.source, request_ordinal=0, stage=stage)
        tensors = {k: dict(sha256="a" * 64) for k in ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw")}
        length = 2049 if stage == "caption" else 1
        tensors["input_ids"]["shape"] = [1, length]
        print("BIR_RUNTIME", json.dumps(dict(event="native_request_start", **tag)))
        print("FLORA_RUNTIME", json.dumps(dict(event="generation_start", input_tokens=length, output_limit=2,
                                                input_tensors=tensors, input_tensor_digest=_json_digest(tensors))))
        print("FLORA_RUNTIME", json.dumps(dict(event="generation_end", generated_tokens=1, complete=True, elapsed_s=.02,
                                                input_tokens=length, output_limit=2)))
        if self.bounded and stage == "caption":
            receipt = self.engine["bounded_gdn"]
            for key, increment in (("calls", 1), ("tokens", length), ("windows", 2)):
                receipt[key] = [x + increment for x in receipt[key]]
            tag["bounded_gdn"] = receipt
        print("BIR_RUNTIME", json.dumps(dict(event="native_request_end", status="complete", **tag)))

    def segment(self, job):
        self.emit(job, "segment")
        row = dict(**self.binding, segments=[dict(start_s=.25, end_s=1.)], instruction_sha256=sha256(b"").hexdigest(),
                   source_commit=UPSTREAM_COMMIT, temporal_audit=[dict(output="fixture")], yam32=False)
        return dict(row, stage_digest=_json_digest(row))

    def caption(self, job, segment):
        self.emit(job, "caption")
        return dict(**self.binding, camera_roles=check.ROLES,
                    segments=[dict(segment["segments"][0], caption="private text", status="complete")],
                    pipeline=dict(temporal_windows=segment["temporal_audit"], caption_inputs=[dict(camera_layout="YAM")]))

    def close(self):
        pass


@pytest.fixture
def run(tmp_path, monkeypatch):
    item = dict(id=check.SAMPLE[0])
    source = {}
    for role in check.ROLES:
        (tmp_path / role).write_text(role)
        item["video" if role == "main" else role] = role
        source[role] = sha256(role.encode()).hexdigest()
    manifest = tmp_path / "input.jsonl"
    monkeypatch.setattr(cli, "NativeBackend", Backend)
    monkeypatch.setattr(check, "cameras", lambda: dict.fromkeys(check.SAMPLE, source))

    def create(condition, count=1):
        manifest.write_text("".join(json.dumps(dict(item, id=name, profile="yam")) + "\n"
                                    for name in check.SAMPLE[:count]))
        directory, export = tmp_path / condition, tmp_path / (condition + ".jsonl")
        args = cli.build_parser().parse_args(["annotate", "--manifest", str(manifest), "--condition", condition,
                                             "--run-dir", str(directory), "--source", str(tmp_path)])
        summary, code = workflow.annotate(args, monotonic(), cli.execute_run)
        assert not code and summary["complete"]
        workflow.export_jsonl(directory, export)
        return directory, export, condition
    return create


def test_matching_pair_and_public_fields(run):
    candidate = check.verify(*run("robot-stream"))
    baseline = check.verify(*run("optimized"))
    assert check.compare(candidate, baseline)["compatible"]
    assert candidate["captions"] == 1 and candidate["native_inputs"] == 2
    assert "private" not in json.dumps(candidate) and "/tmp" not in json.dumps(candidate)
    for key in ("native_inputs", "captions", "intervals", "pipeline", "placement"):
        original = baseline["episodes"][0][key + "_sha256"]
        baseline["episodes"][0][key + "_sha256"] = "b" * 64
        result = check.compare(candidate, baseline)
        assert not result["compatible"] and not result["matches"][key]
        baseline["episodes"][0][key + "_sha256"] = original
    baseline["workload_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="Workload"):
        check.compare(candidate, baseline)


@pytest.mark.parametrize("target", ["summary", "annotation", "trace", "export"])
def test_incomplete_or_changed_evidence(run, target):
    directory, export, condition = run("robot-stream")
    if target == "summary":
        path = directory / "summary.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), resumed_stages=1)))
    elif target == "annotation":
        next((directory / "annotations").glob("*.caption.json")).write_text("{}")
    elif target == "trace":
        path = directory / "inference.log"
        path.write_text(path.read_text().replace("a" * 64, "b" * 64))
    else:
        export.write_text(export.read_text().replace("private text", "different text"))
    with pytest.raises(ValueError):
        check.verify(directory, export, condition)


@pytest.mark.parametrize("field,bad", [("buffer_devices", {"cpu": 1}), ("parameter_bytes_by_device", {}),
                                       ("device_map", {"layer": "disk"}), ("parameter_dtypes", {"fp16": 8}),
                                       ("all_parameters_and_nonempty_buffers_on_cuda", False)])
def test_placement_is_required(field, bad):
    audit = engine()
    audit["residency"]["captioner"][field] = bad
    with pytest.raises(ValueError, match="CUDA"):
        check.placement(audit)


def test_timing_requires_matched_complete_receipts(run, tmp_path):
    def with_timing(mode, elapsed):
        args = run(mode)
        receipt = dict(schema="bir.field.gpu.v1", condition=mode, cli_exit=0,
                       summary_sha256=check.file_sha256(args[0] / "summary.json"),
                       subprocess_exit=0, subprocess_seconds=elapsed, cli_seconds=elapsed - .1,
                       allocated_gpu_seconds=3 * elapsed,
                       gpu_memory=[dict(device=i, model="RTX 3090", peak_allocated_bytes=12,
                                        peak_reserved_bytes=24) for i in range(3)])
        path = tmp_path / (mode + ".json")
        path.write_text(json.dumps(dict(receipt, summary_sha256="a" * 64)))
        with pytest.raises(ValueError, match="receipt"):
            check.verify(*args, path)
        path.write_text(json.dumps(receipt))
        return check.verify(*args, path)

    a, b = with_timing("robot-stream", 5), with_timing("optimized", 4)
    assert check.compare(a, b)["baseline_over_candidate_time"] == .8
    b["episodes"][0]["placement_sha256"] = "c" * 64
    assert "baseline_over_candidate_time" not in check.compare(a, b)


def test_four_card_placement_requires_a_contiguous_visible_map():
    record = engine()
    record["residency"]["captioner"]["parameter_bytes_by_device"] = {f"cuda:{i}": 9 for i in range(4)}
    assert len(check.placement(record)["captioner"]) == 4
    weights = record["residency"]["captioner"]["parameter_bytes_by_device"]
    weights["cuda:4"] = weights.pop("cuda:3")
    with pytest.raises(ValueError, match="placement"):
        check.placement(record)


def test_text_only_trace_is_not_visual_evidence(run):
    directory, export, condition = run("robot-stream")
    path = directory / "inference.log"
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("FLORA_RUNTIME ") and "generation_start" in line:
            row = json.loads(line.split(" ", 1)[1])
            del row["input_tensors"]["pixel_values_videos"], row["input_tensors"]["video_grid_thw"]
            row["input_tensor_digest"] = _json_digest(row["input_tensors"])
            lines[i] = "FLORA_RUNTIME " + json.dumps(row)
            break
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Invalid tensor digest"):
        check.verify(directory, export, condition)


def test_missing_stage_order_cannot_pass_by_matching_per_stage_ordinals(run):
    directory, export, condition = run("robot-stream")
    path = directory / "inference.log"
    lines = path.read_text().splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if "native_request_start" in line]
    ends = [i + 1 for i, line in enumerate(lines) if "native_request_end" in line]
    path.write_text("".join(lines[starts[1]:ends[1]] + lines[starts[0]:ends[0]]))
    with pytest.raises(ValueError, match="Reordered native requests"):
        check.verify(directory, export, condition)


def test_bounded_trace_counts_all_episodes_and_keeps_placement_separate(run):
    candidate = check.verify(*run("robot-bounded", 3))
    assert candidate["bounded_gdn"] == dict(version=1, window_tokens=2048, layers=48,
            calls_per_layer=3, tokens_per_layer=6147, windows_per_layer=6)
    assert candidate["headroom_gib"] == 4
    assert not check.compare_bounded(candidate)["compatible"]  # Fixture data differ from the real recordings.


@pytest.mark.parametrize("count", [1, 3])
def test_historical_comparison_checks_content_without_claiming_speed(count):
    published = json.loads(check.asset_path("reports/field-hardware.json").read_text())
    ref = published["paired"]["candidate"]
    workload = published["pilot" if count == 1 else "paired"]["candidate"]
    rows = ref["episodes"][:count]
    for row in rows:
        row["placement_sha256"] = "1" * 64
        weights = row["parameter_bytes_by_device"]["captioner"]
        weights["cuda:2"] += weights.pop("cuda:3")
    candidate = dict(condition="robot-bounded", headroom_gib=4, episodes=rows, subprocess_seconds=1,
                     workload_sha256=workload["workload_sha256"], runtime_sha256=check.digest(ref["runtime"]))
    result = check.compare_bounded(candidate)
    assert result["compatible"] and result["placement_changed"] and result["target_three_gpus_4_gib"]
    assert result["gpu_count_delta"] == -1 and result["headroom_gib_delta"] == -4
    assert "baseline_over_candidate_time" not in result
    for key in ("source_sha256", "native_inputs_sha256", "captions_sha256", "intervals_sha256", "pipeline_sha256"):
        old = rows[-1][key]
        rows[-1][key] = "c" * 64
        assert not check.compare_bounded(candidate)["compatible"]
        rows[-1][key] = old
    for key in ("workload_sha256", "runtime_sha256"):
        assert not check.compare_bounded({**candidate, key: "f"*64})["compatible"]
    rows[-1]["parameter_bytes_by_device"]["tempseg"]["cuda:0"] += 1
    assert not check.compare_bounded(candidate)["compatible"]


@pytest.mark.parametrize("field", ["layers", "calls", "tokens", "windows"])
def test_bounded_rejects_one_wrong_layer_in_any_request(run, field):
    directory, export, condition = run("robot-bounded", 3)
    path = directory / "inference.log"
    lines = path.read_text().splitlines()
    events = [i for i, line in enumerate(lines) if '"bounded_gdn"' in line]
    # The final receipt still has correct totals. Alter the second one only.
    index = events[1]
    event = json.loads(lines[index].split(" ", 1)[1])
    event["bounded_gdn"][field][-1] -= 1
    lines[index] = "BIR_RUNTIME " + json.dumps(event)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="request counters"):
        check.verify(directory, export, condition)


def test_bounded_rejects_wrong_episode_snapshot(run, monkeypatch):
    original = Backend.caption

    def stale(self, *args):
        payload = original(self, *args)
        payload["engine"]["bounded_gdn"]["calls"][0] = 0
        return payload

    monkeypatch.setattr(Backend, "caption", stale)
    with pytest.raises(ValueError, match="episode counters"):
        check.verify(*run("robot-bounded"))


def test_bounded_rejects_unplanned_subset(run):
    with pytest.raises(ValueError, match="first pilot episode or the full sample"):
        check.verify(*run("robot-bounded", 2))


def test_bounded_cli_rejects_conflicts_and_saves_differences(run, tmp_path):
    directory, export, _ = run("robot-bounded")
    output = tmp_path / "receipt.json"
    args = ["--bounded", "--run-dir", str(directory), "--export", str(export), "--output", str(output)]
    with pytest.raises(SystemExit) as exc:
        check.main([*args, "--baseline-export", str(export)])
    assert exc.value.code == 2 and not output.exists()
    with pytest.raises(SystemExit, match="comparison differs"):
        check.main(args)
    assert not json.loads(output.read_text())["comparison"]["compatible"]


def test_bounded_hardware_requires_receipt_and_explicit_target():
    report = json.loads(check.asset_path("reports/field-hardware.json").read_text())
    ref = report["paired"]["candidate"]
    candidate = dict(ref, condition="robot-bounded", runtime_sha256=check.digest(ref["runtime"]))
    assert not check.compare_bounded(candidate)["measured_target_pass"]
    for row in candidate["episodes"]:
        weights = row["parameter_bytes_by_device"]["captioner"]
        weights["cuda:2"] += weights.pop("cuda:3")
    candidate["headroom_gib"] = 4
    assert check.compare_bounded(candidate)["full_sample_pass"]
    candidate.pop("gpu_report_sha256")
    assert not check.compare_bounded(candidate)["measured_target_pass"]


def test_fresh_pair_requires_matching_allocator_and_placement(monkeypatch):
    from types import SimpleNamespace
    from scripts.field_gpu_run import allocator_settings

    torch = SimpleNamespace(cuda=SimpleNamespace(get_allocator_backend=lambda: "native"))
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING"):
        monkeypatch.delenv(key, raising=False)
    settings = allocator_settings(torch)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    expanded = allocator_settings(torch)
    assert expanded["expandable_segments_requested"] and expanded != settings
    ref = json.loads(check.asset_path("reports/field-hardware.json").read_text())["paired"]["candidate"]
    a, b = dict(ref, allocator=expanded, condition="robot-bounded"), dict(ref, allocator=settings)
    with pytest.raises(ValueError, match="expandable segments"):
        check.compare(dict(a, allocator=settings), b)
    with pytest.raises(ValueError, match="allocator"):
        check.compare(a, b)
    with pytest.raises(ValueError, match="allocator"):
        check.compare(a, ref)
    assert check.compare(a, dict(b, allocator=expanded))["compatible"]


def test_bounded_fresh_control_options_require_all_receipts(tmp_path):
    with pytest.raises(SystemExit) as exc:
        check.main(["--bounded", "--stock-dir", str(tmp_path), "--run-dir", str(tmp_path),
                    "--export", "sample.jsonl", "--output", "check.json"])
    assert exc.value.code == 2


def test_published_three_card_pilot_matches_frozen_reference():
    report = json.loads((Path(__file__).resolve().parents[1] / "reports/field-gdn-pilot.json").read_text())
    fresh = report["fresh"]
    candidate = fresh["candidate"]
    comparison = check.compare_bounded(candidate)
    assert comparison == fresh["comparison"]
    assert comparison["measured_target_pass"] and not comparison["full_sample_pass"]
    row, = candidate["episodes"]
    inputs = [report["ordered_inputs"][stage] for stage in check.STAGES]
    assert [len(stage) for stage in inputs] == [4, 2]
    assert check.digest(inputs) == row["native_inputs_sha256"]
    assert check.digest(report["intervals_s"]) == row["intervals_sha256"]
    assert check.digest(report["captions"]) == row["captions_sha256"]
    assert candidate["bounded_gdn"] == dict(version=1, layers=48, window_tokens=2048,
                                             calls_per_layer=2, tokens_per_layer=22903, windows_per_layer=12)
    assert candidate["allocator"]["expandable_segments_requested"]
    assert report["cuda_bf16_correct"] == [True] * 3
    assert report["cuda_resident"] == {"tempseg": True, "captioner": True}
    resume = report["resume"]
    assert resume["original_evidence_unchanged"] and resume["resumed_stages"] == 2
    assert resume["fresh_model_calls"] == resume["fresh_stage_attempts"] == 0
    parent = report["allocation"]
    assert parent["state"] == "COMPLETED" and parent["exit_code"] == "0:0"
    assert parent["gpu_count"] == 3 and parent["elapsed_seconds"] >= candidate["subprocess_seconds"]
    assert report["allocated_gpu_hours"] == parent["gpu_count"] * parent["elapsed_seconds"] / 3600
