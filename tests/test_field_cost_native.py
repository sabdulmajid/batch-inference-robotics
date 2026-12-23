"""Synthetic CPU exercise of the 12-episode verification path, with real SQLite and export."""
from hashlib import sha256
import json
from time import monotonic

import pytest

from bir import cli, workflow
from scripts import field_native_check as check
from test_field_native_check import Backend


class PanelBackend(Backend):
    def __init__(self, source, **kwargs):
        super().__init__(source, **kwargs)
        self.loaded = set()
        self.engine["placement"]["captioner"]["headroom_gib"] = kwargs["captioner_headroom_gib"]
        if not self.bounded:
            self.engine["residency"]["captioner"]["parameter_bytes_by_device"] = {
                f"cuda:{i}": 9 for i in range(4)}
        self.engine["residency"]["captioner"]["parameter_dtypes"] = {
            "torch.bfloat16": 2 if self.bounded else 3, "torch.float32": 1}

    def emit(self, job, stage):
        if stage not in self.loaded:
            self.loaded.add(stage)
            print("BIR_RUNTIME", json.dumps(dict(event="model_load_end", status="complete", elapsed_s=.01,
                  kind="tempseg" if stage == "segment" else "captioner")))
            print("FLORA_RUNTIME", json.dumps(dict(event="manifest_full_verification", elapsed_s=.001)))
        tag = dict(episode_id=job["id"], source_sha256=self.source, request_ordinal=0, stage=stage)
        tensors = {k: dict(sha256="a"*64) for k in
                   ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw")}
        # Exercise exact windows, short tails, and multiple windows.
        length = 5 if stage == "segment" else {3: 2048, 4: 2049, 5: 6202}[int(job["id"][-1])]
        tensors["input_ids"]["shape"] = [1, length]
        args = dict(input_tokens=length, output_limit=1024 if stage == "segment" else 512)
        print("BIR_RUNTIME", json.dumps(dict(event="native_request_start", **tag)))
        print("FLORA_RUNTIME", json.dumps(dict(event="generation_start", **args,
              input_tensors=tensors, input_tensor_digest=check._json_digest(tensors))))
        print("FLORA_RUNTIME", json.dumps(dict(event="generation_end", generated_tokens=1,
              complete=True, elapsed_s=.02, **args)))
        if self.bounded and stage == "caption":
            receipt = self.engine["bounded_gdn"]
            for key, count in (("calls", 1), ("tokens", length), ("windows", (length + 2047) // 2048)):
                receipt[key] = [x + count for x in receipt[key]]
            tag["bounded_gdn"] = receipt
        print("BIR_RUNTIME", json.dumps(dict(event="native_request_end", status="complete", **tag)))


@pytest.fixture
def panel(tmp_path, monkeypatch):
    names = list(check.cameras())
    source, item = {}, dict(profile="yam")
    for role in check.ROLES:
        (tmp_path / role).write_text(role)
        source[role] = sha256(role.encode()).hexdigest()
        item["video" if role == "main" else role] = role
    monkeypatch.setattr(check, "cameras", lambda: dict.fromkeys(names, source))
    monkeypatch.setattr(cli, "NativeBackend", PanelBackend)

    def create(condition, headroom, cards):
        manifest = tmp_path / "inputs.jsonl"
        manifest.write_text("".join(json.dumps(dict(item, id=name)) + "\n" for name in names))
        run = tmp_path / condition
        labels, gpu = tmp_path / (condition + ".jsonl"), tmp_path / (condition + ".gpu.json")
        args = cli.build_parser().parse_args(["annotate", "--manifest", str(manifest), "--condition", condition,
            "--run-dir", str(run), "--source", str(tmp_path), "--captioner-headroom-gib", str(headroom)])
        summary, code = workflow.annotate(args, monotonic(), cli.execute_run)
        assert not code and summary["complete"]
        workflow.export_jsonl(run, labels)
        elapsed = 1 + summary["total_cli_workflow_s"]
        devices = [dict(device=i, model="NVIDIA GeForce RTX 3090", peak_allocated_bytes=20, peak_reserved_bytes=32,
                   samples=7, sample_errors=0, total_bytes=42, max_used_mib=1, mean_utilization_pct=7.5,
                   private_identifier="private") for i in range(cards)]
        placement = gpu.with_name(condition + ".placement.json")
        residency = json.loads(next((run / "annotations").glob("*.caption.json")).read_text())["engine"]["residency"]
        mapping = dict(tempseg=dict(parameters={"private.a": "cuda:0", "private.b": "cuda:0"},
                                    buffers={"scale": "cuda:0"}),
                       captioner=dict(parameters={f"private.{i}": f"cuda:{i}" for i in range(cards)},
                                      buffers={"scale": "cuda:0"}))
        placement.write_text(json.dumps(dict(schema="bir.field.placement.v1", condition=condition, gpu_count=cards,
            load_counts=dict.fromkeys(check.MODELS, 1), residency=residency, placement_sha256=check.digest(residency),
            tensor_devices=mapping)))
        gpu.write_text(json.dumps(dict(schema="bir.field.gpu.v1", condition=condition, gpu_memory=devices,
            cli_exit=0, subprocess_exit=0, subprocess_seconds=elapsed, cli_seconds=elapsed - .1,
            summary_sha256=check.file_sha256(run / "summary.json"), allocated_gpu_seconds=elapsed * cards,
            allocator=check.expanded_allocator(), placement_file_sha256=check.file_sha256(placement))))
        return run, labels, gpu
    return create


def test_public_panel_receipts(panel, tmp_path):
    candidates = []
    for mode, headroom, cards in (("robot-stream", 8, 4), ("robot-bounded", 4, 3)):
        run, labels, gpu = panel(mode, headroom, cards)
        output = tmp_path / (mode + ".json")
        check.main(["--cost-panel", "--run-dir", str(run), "--export", str(labels),
                    "--gpu-report", str(gpu), "--output", str(output)])
        assert "private" not in output.read_text() and str(tmp_path) not in output.read_text()
        report = json.loads(output.read_text())
        assert report["schema"] == "bir.field.cost-panel.v1" and "comparison" not in report
        candidate = report["candidate"]
        candidates.append(candidate)
        placement = gpu.with_name(mode + ".placement.json")
        assert candidate["placement_file_sha256"] == check.file_sha256(placement)
        assert candidate["tensor_devices_sha256"] == check.digest(json.loads(placement.read_text())["tensor_devices"])
        assert candidate["headroom_gib"] == headroom and len(candidate["devices"]) == cards
        assert candidate["captions"] == 12 and candidate["native_inputs"] == 24
        for row in candidate["episodes"]:
            assert check.digest([row["ordered_inputs"][k] for k in check.STAGES]) == row["native_inputs_sha256"]
    stream, bounded = candidates
    for field in ("shared_contract_sha256", "workload_sha256", "runtime_sha256"):
        assert stream[field] == bounded[field]
    assert "bounded_gdn" not in stream
    assert bounded["bounded_gdn"] == dict(version=1, window_tokens=2048, layers=48, calls_per_layer=12,
            tokens_per_layer=4 * (2048 + 2049 + 6202), windows_per_layer=28)


def test_cost_panel_requires_exact_workload_and_receipt(panel):
    run, labels, gpu = panel("robot-stream", 8, 4)
    with pytest.raises(ValueError, match="GPU receipt"):
        check.verify(run, labels, "robot-stream", cost_panel=True)
    with pytest.raises(ValueError, match="Unexpected workload"):
        check.verify(run, labels, "robot-stream", gpu)
    original = check.cameras()
    path = run / "workflow-inputs.json"
    identities = json.loads(path.read_text())["identities"]
    assert [r["id"] for r in identities] == list(original)
    for changed in (identities[:-1], identities[::-1], identities + identities[-1:]):
        path.write_text(json.dumps(dict(identities=changed)))
        with pytest.raises(ValueError, match="manifest order|Unexpected workload"):
            check.verify(run, labels, "robot-stream", gpu, cost_panel=True)


def test_cost_panel_rejects_wrong_deployment(panel):
    run, labels, gpu = panel("robot-bounded", 8, 3)
    with pytest.raises(ValueError, match="headroom"):
        check.verify(run, labels, "robot-bounded", gpu, cost_panel=True)
    run, labels, gpu = panel("robot-stream", 8, 4)
    row = json.loads(gpu.read_text())
    row["allocator"]["expandable_segments_requested"] = False
    gpu.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="allocator"):
        check.verify(run, labels, "robot-stream", gpu, cost_panel=True)


def test_cost_panel_binds_both_models_before_generation(panel):
    run, labels, gpu = panel("robot-bounded", 4, 3)
    path = gpu.with_name("robot-bounded.placement.json")
    receipt = json.loads(path.read_text())
    receipt["tensor_devices"]["captioner"]["parameters"].pop("private.1")
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="placement file"):
        check.verify(run, labels, "robot-bounded", gpu, cost_panel=True)
    data = json.loads(gpu.read_text())
    gpu.write_text(json.dumps(dict(data, placement_file_sha256=check.file_sha256(path))))
    with pytest.raises(ValueError, match="tensor placement"):
        check.verify(run, labels, "robot-bounded", gpu, cost_panel=True)
    receipt["residency"]["tempseg"]["device_map"] = {"changed": "cuda:0"}
    receipt["placement_sha256"] = check.digest(receipt["residency"])
    path.write_text(json.dumps(receipt))
    gpu.write_text(json.dumps(dict(data, placement_file_sha256=check.file_sha256(path))))
    with pytest.raises(ValueError, match="Placement receipt"):
        check.verify(run, labels, "robot-bounded", gpu, cost_panel=True)


@pytest.mark.parametrize("conflict", [[], ["--gpu-report", "GPU", "--bounded"],
                                      ["--gpu-report", "GPU", "--stock-dir", "stock"]])
def test_cost_panel_options(conflict):
    with pytest.raises(SystemExit) as exc:
        check.main(["--run-dir", "D", "--export", "E", "--output", "O", "--cost-panel", *conflict])
    assert exc.value.code == 2
