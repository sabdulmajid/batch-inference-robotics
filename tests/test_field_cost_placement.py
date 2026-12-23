"""CPU fixtures for the opt-in GPU benchmark receipt."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import pytest

from bir import cli, native
from bir.manifest import file_sha256
from bir.workflow import digest
from scripts import field_gpu_run as runner


def tensor(device, count=8):
    return SimpleNamespace(device=device, numel=lambda: count, element_size=lambda: 2)


class Model:
    def __init__(self, kind, last_device):
        self.device = "cuda:0" if kind == "tempseg" else f"cuda:{last_device}"

    def named_parameters(self):
        return [("layer.weight", tensor(self.device))]

    def named_buffers(self):
        return [("layer.scale", tensor(self.device)), ("empty", tensor("cpu", 0))]


def audit(model):
    return dict(all_parameters_and_nonempty_buffers_on_cuda=True,
                parameter_bytes_by_device={model.device: 16}, buffer_devices={model.device: 1},
                device_map={"layer": model.device})


@pytest.mark.parametrize(("condition", "gpus"), [("robot-bounded", 3), ("robot-stream", 4)])
def test_first_caption_oom_preserves_both_verified_device_maps(tmp_path, monkeypatch, condition, gpus):
    class Session:
        model = proc = None
        audit = {}

        def load(self, kind):
            self.model = Model(kind, gpus - 1)
            return self.model, self.proc

        def close(self):
            self.model = None

    monkeypatch.setattr(native, "captioner_placement", lambda *_: nullcontext())
    monkeypatch.setattr(native, "_synchronize_cuda", lambda: None)
    monkeypatch.setattr(native, "verify_residency", audit)
    original = native.PersistentSession.load
    session = native.PersistentSession(SimpleNamespace(Session=Session))
    placement = tmp_path / f"{condition}.placement.json"

    def annotate(_argv):
        session.load("tempseg")
        assert json.loads(placement.read_text())["load_counts"] == {"tempseg": 1, "captioner": 0}
        model, _ = session.load("captioner")
        # Reusing the warm session must not rewrite the receipt.
        inode = placement.stat().st_ino
        assert session.load("captioner")[0] is model
        assert placement.stat().st_ino == inode
        raise RuntimeError("CUDA out of memory")

    cuda = SimpleNamespace(device_count=lambda: gpus, get_allocator_backend=lambda: "native",
                           get_device_properties=lambda i: SimpleNamespace(name="3090", uuid=str(i), total_memory=100),
                           reset_peak_memory_stats=lambda i: None, max_memory_allocated=lambda i: 16,
                           max_memory_reserved=lambda i: 32)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(runner, "sample", lambda *_: None)
    monkeypatch.setattr(cli, "main", annotate)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    report = tmp_path / f"{condition}.gpu.json"
    monkeypatch.setattr(sys, "argv", ["field_gpu_run.py", "--worker", "--record-placement",
                        "--manifest", "fixture", "--source", "fixture", "--run-dir", str(tmp_path / "run"),
                        "--condition", condition, "--gpus", str(gpus), "--output", str(report)])
    with pytest.raises(RuntimeError, match="out of memory"):
        runner.main()
    assert native.PersistentSession.load is original
    saved = json.loads(placement.read_text())
    assert saved["condition"] == condition and saved["gpu_count"] == gpus
    assert saved["load_counts"] == {"tempseg": 1, "captioner": 1}
    assert saved["residency"] == session.residency_audit
    assert saved["placement_sha256"] == digest(session.residency_audit)
    for kind, device in (("tempseg", "cuda:0"), ("captioner", f"cuda:{gpus - 1}")):
        assert saved["tensor_devices"][kind] == {
            "parameters": {"layer.weight": device}, "buffers": {"layer.scale": device}}
    gpu = json.loads(report.read_text())
    assert gpu["cli_exit"] == 1 and gpu["placement_file_sha256"] == file_sha256(placement)
    # Even a fresh GPU report must not reuse a stale placement receipt.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], str(tmp_path / "fresh.json")])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2


@pytest.mark.parametrize("device", ["cpu", "cuda:3"])
def test_tensor_metadata_must_match_verified_visible_devices(device):
    model = Model("tempseg", 0)
    model.device = device
    with pytest.raises(ValueError, match="placement"):
        runner.tensor_devices(model, audit(model), {"cuda:0", "cuda:1", "cuda:2"})
    with pytest.raises(ValueError, match="placement"):
        runner.tensor_devices(model, audit(Model("tempseg", 0)), {device})
