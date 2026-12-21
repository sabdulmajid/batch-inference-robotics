"""Measure one fresh robot annotation process inside a GPU allocation.

This script does not submit a job. Use field_native_check.py on the complete
run and JSONL export to assess result fidelity separately.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic

from bir.cli import ROBOT_CONDITIONS, atomic_json
from bir.manifest import file_sha256
from bir.resource_ledger import reject_restarted_execution
from bir.workflow import digest


def sample(devices, done, report):
    """Read only devices visible to this process, by CUDA UUID."""
    command = ["nvidia-smi", "--id=" + ",".join(devices),
               "--query-gpu=uuid,utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
    while not done.is_set():
        try:
            rows = subprocess.check_output(command, timeout=8, text=True).splitlines()
            values = {}
            for row in rows:
                key, percent, mib = (s.strip() for s in row.split(","))
                if key not in devices or not 0 <= int(percent) <= 100 or int(mib) < 0:
                    raise ValueError("Unexpected GPU telemetry")
                values[key] = (int(percent), int(mib))
            if set(values) != set(devices):
                raise ValueError("Incomplete device telemetry")
            for key, (percent, mib) in values.items():
                r = report[devices.index(key)]
                r["samples"] += 1
                r["utilization_sum"] += percent
                r["max_used_mib"] = max(r["max_used_mib"], mib)
        except (OSError, ValueError, subprocess.SubprocessError):
            for r in report:
                r["sample_errors"] += 1
            return
        done.wait(2)


def allocator_settings(torch):
    # Both spellings can affect allocator behaviour. Do not export raw settings.
    options = {k: os.getenv(k) for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
                                        "PYTORCH_NO_CUDA_MEMORY_CACHING")}
    return dict(backend=torch.cuda.get_allocator_backend(), settings_sha256=digest(options),
                expandable_segments_requested=(options["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
                    and options["PYTORCH_CUDA_ALLOC_CONF"] is None
                    and options["PYTORCH_NO_CUDA_MEMORY_CACHING"] is None))


def execute(args):
    from bir.cli import main as cli
    import torch

    if torch.cuda.device_count() != args.gpus:
        raise ValueError("Visible GPU count differs from requested placement")
    devices, stats = [], []
    for i in range(args.gpus):
        props = torch.cuda.get_device_properties(i)
        if "3090" not in props.name:
            raise ValueError("Expected the RTX 3090 validation configuration")
        uuid = str(props.uuid)
        devices.append(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        stats.append(dict(device=i, model=props.name, total_bytes=props.total_memory,
                          samples=0, sample_errors=0, utilization_sum=0, max_used_mib=0))
        torch.cuda.reset_peak_memory_stats(i)
    if len(set(devices)) != args.gpus:
        raise ValueError("Expected distinct visible devices")
    done = Event()
    observer = Thread(target=sample, args=(devices, done, stats), daemon=True)
    observer.start()
    code = 1
    start = monotonic()
    try:
        code = cli(["annotate", "--manifest", str(args.manifest), "--source", str(args.source),
                    "--run-dir", str(args.run_dir), "--condition", args.condition,
                    "--captioner-headroom-gib", str(args.captioner_headroom_gib)])
        return code
    finally:
        wall = monotonic() - start
        done.set()
        observer.join()
        for i, row in enumerate(stats):
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(i)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(i)
            total = row.pop("utilization_sum")
            row["mean_utilization_pct"] = round(total / row["samples"], 2) if row["samples"] else None
        atomic_json(args.output, dict(schema="bir.field.gpu.v1", condition=args.condition,
                    cli_exit=code, cli_seconds=wall, gpu_memory=stats, allocator=allocator_settings(torch)))


def main():
    reject_restarted_execution()
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "source", "run-dir", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--condition", choices=("optimized", *ROBOT_CONDITIONS), required=True)
    parser.add_argument("--gpus", type=int, choices=(3, 4), default=3)
    parser.add_argument("--captioner-headroom-gib", type=float, default=4.0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Use inside an authorized GPU allocation")
    if any(p.exists() or p.is_symlink() for p in (args.run_dir, args.output)):
        parser.error("Use fresh output paths")
    if args.worker:
        return execute(args)
    start = monotonic()
    process = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker"], check=False)
    elapsed = monotonic() - start
    if args.output.is_file():
        report = json.loads(args.output.read_text())
        if process.returncode == 0:
            report["summary_sha256"] = file_sha256(args.run_dir / "summary.json")
        report.update(subprocess_seconds=elapsed, subprocess_exit=process.returncode,
                      allocated_gpu_seconds=elapsed * len(report["gpu_memory"]))
        atomic_json(args.output, report)
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
