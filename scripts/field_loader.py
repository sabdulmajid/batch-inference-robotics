"""Check a verified episode selection through LeRobot's offline Parquet reader."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from itertools import islice
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from bir.field_batches import check_device, iter_batches
from bir.field_data import _json, curate, _digest, dataset_id
from bir.manifest import canonical_json


def validate_selection(root, path, tmp):
    """Replay the recorded decisions against the current data before consumption."""
    manifest = _json(path)
    if (manifest.get("schema") != "bir.curated.v1" or not manifest.get("rows_id")
            or not manifest.get("keep_indices")):
        raise ValueError("Expected a row-verified selection with at least one kept episode")
    decisions = {"schema": "bir.selection.v1", **{
        k: manifest[k] for k in ("dataset_id", "rows_id", "episodes")
    }}
    review = tmp / "choices.json"
    review.write_text(canonical_json(decisions), encoding="utf-8")
    curate(root, review, tmp / "replay")
    if canonical_json(_json(tmp / "replay/selection.json")) != canonical_json(manifest):
        raise ValueError("Selection summary differs from the source or recorded decisions")
    return manifest


def source_rows(root, keep, columns):
    """Read the original rows without using LeRobot or its filtering predicate."""
    import pyarrow.parquet as pq

    for path in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(path) as source:
            for batch in source.iter_batches(columns=columns, batch_size=2048, use_threads=False):
                for row in batch.to_pylist():
                    if row["episode_index"] in keep:
                        yield row


def action_bounds(action, previous):
    """Accumulate per-channel extrema on the input device, including the short tail."""
    import torch

    low, high = torch.aminmax(action, dim=0)
    if previous is not None:
        low = torch.minimum(previous[0], low)
        high = torch.maximum(previous[1], high)
    return low, high


def check_batches(rows, expected, columns, device, batch_size):
    import numpy as np
    import torch

    gpu = device == "cuda"
    if gpu:
        target = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.synchronize(target)
        torch.cuda.reset_peak_memory_stats(target)
        started = perf_counter()
    else:
        target = torch.device("cpu")

    bounds = reference = None
    count = 0
    for batch in iter_batches(rows, device=device, batch_size=batch_size):
        if any(batch[k].device != target for k in columns):
            raise RuntimeError("A tensor did not reach the requested device")
        size = len(batch["index"])
        if gpu:
            bounds = action_bounds(batch["action"], bounds)
            # Verification only. Queue all reverse copies before reading reference
            # rows. Downstream iter_batches consumers can keep their work on GPU.
            result = {k: torch.empty_like(batch[k], device="cpu", pin_memory=True)
                      .copy_(batch[k], non_blocking=True) for k in columns}
            ready = torch.cuda.current_stream(target).record_event()
        else:
            result = batch
        original = list(islice(expected, size))
        if gpu:
            ready.synchronize()
        if len(original) != size:
            raise ValueError("LeRobot returned extra rows")
        for key in columns:
            values = np.asarray([row[key] for row in original])
            if not np.array_equal(result[key].numpy(), values):
                raise ValueError(f"{key} differs in batch starting at selected row {count}")
            if gpu and key == "action":
                low, high = values.min(axis=0), values.max(axis=0)
                if reference is not None:
                    low, high = np.minimum(reference[0], low), np.maximum(reference[1], high)
                reference = low, high
        count += size
    if not count or next(expected, None) is not None:
        raise ValueError("LeRobot omitted selected rows")
    if not gpu:
        return dict(checked_rows=count)
    low, high = (v.cpu().numpy() for v in bounds)
    if not np.array_equal(low, reference[0]) or not np.array_equal(high, reference[1]):
        raise ValueError("CUDA action extrema differ from source")
    torch.cuda.synchronize(target)
    elapsed = perf_counter() - started
    return dict(checked_rows=count, device=str(target), device_name=torch.cuda.get_device_name(target),
                batch_size=batch_size, peak_allocated_bytes=torch.cuda.max_memory_allocated(target),
                verification_wall_s=elapsed, action_min=low.tolist(), action_max=high.tolist())


def verify(root, manifest, *, device="cpu", batch_size=64):
    from lerobot.datasets.io_utils import hf_transform_to_torch, load_nested_dataset

    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if files != sorted((root / "data").glob("*/*.parquet")):
        raise ValueError("Unexpected data shards outside the verified layout")
    keep = manifest["keep_indices"]
    columns = ["episode_index", "frame_index", "index", "task_index", "timestamp", "action"]
    if "observation.state" in _json(root / "meta/info.json")["features"]:
        columns.append("observation.state")
    rows = load_nested_dataset(root / "data", episodes=keep).select_columns(columns)
    rows.set_transform(hf_transform_to_torch)
    expected = source_rows(root, set(keep), columns)
    result = check_batches(rows, expected, columns, device, batch_size)
    if (dataset_id(root) != manifest["dataset_id"]
            or _digest(root, [root / "meta/tasks.parquet", *files]) != manifest["rows_id"]):
        raise ValueError("Source changed during reader check")
    return dict(dataset_id=manifest["dataset_id"], rows_id=manifest["rows_id"], keep_indices=keep,
                kept_episodes=len(keep), columns=columns, **result,
                lerobot=version("lerobot"), datasets=version("datasets"), torch=version("torch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True, help="Curated selection.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use CPU (default) or the current visible CUDA device")
    parser.add_argument("--batch-size", type=int, help="Rows per batch (CPU 64, CUDA 1024)")
    args = parser.parse_args()
    size = args.batch_size if args.batch_size is not None else (1024 if args.device == "cuda" else 64)
    try:
        check_device(args.device, size)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if version("lerobot") != "0.7.1":
        parser.error("Use lerobot==0.7.1 for this reader check")
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        os.environ.update(HF_DATASETS_CACHE=str(tmp / "cache"), HF_DATASETS_OFFLINE="1",
                          HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        root = args.dataset.expanduser()
        manifest = validate_selection(root, args.selection.expanduser(), tmp)
        print(canonical_json(verify(root, manifest, device=args.device, batch_size=size)))


if __name__ == "__main__":
    main()
