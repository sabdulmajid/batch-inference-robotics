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
        print("BIR_RUNTIME", json.dumps(dict(event="native_request_start", **tag)))
        print("FLORA_RUNTIME", json.dumps(dict(event="generation_start", input_tokens=1, output_limit=2,
                                                input_tensors=tensors, input_tensor_digest=_json_digest(tensors))))
        print("FLORA_RUNTIME", json.dumps(dict(event="generation_end", generated_tokens=1, complete=True, elapsed_s=.02,
                                                input_tokens=1, output_limit=2)))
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
    manifest.write_text(json.dumps(dict(item, profile="yam")) + "\n")
    monkeypatch.setattr(cli, "NativeBackend", Backend)
    monkeypatch.setattr(check, "cameras", lambda: {item["id"]: source})

    def create(condition):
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
