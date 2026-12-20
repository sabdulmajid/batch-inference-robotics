"""Check a verified episode selection through LeRobot's offline Parquet reader."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from itertools import islice
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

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


def verify(root, manifest):
    import numpy as np
    from lerobot.datasets.io_utils import hf_transform_to_torch, load_nested_dataset
    from torch.utils.data import DataLoader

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
    count = 0
    for batch in DataLoader(rows, batch_size=64, shuffle=False, num_workers=0, pin_memory=False):
        size = len(batch["index"])
        original = list(islice(expected, size))
        if len(original) != size:
            raise ValueError("LeRobot returned extra rows")
        for key in columns:
            if batch[key].device.type != "cpu" or not np.array_equal(
                batch[key].numpy(), np.asarray([row[key] for row in original])
            ):
                raise ValueError(f"{key} differs in batch starting at selected row {count}")
        count += size
    if not count or next(expected, None) is not None:
        raise ValueError("LeRobot omitted selected rows")
    if (dataset_id(root) != manifest["dataset_id"]
            or _digest(root, [root / "meta/tasks.parquet", *files]) != manifest["rows_id"]):
        raise ValueError("Source changed during reader check")
    return dict(dataset_id=manifest["dataset_id"], rows_id=manifest["rows_id"], keep_indices=keep,
                kept_episodes=len(keep), checked_rows=count, columns=columns,
                lerobot=version("lerobot"), datasets=version("datasets"), torch=version("torch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True, help="Curated selection.json")
    args = parser.parse_args()
    if version("lerobot") != "0.7.1":
        parser.error("Use lerobot==0.7.1 for this reader check")
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        os.environ.update(HF_DATASETS_CACHE=str(tmp / "cache"), HF_DATASETS_OFFLINE="1",
                          HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        root = args.dataset.expanduser()
        manifest = validate_selection(root, args.selection.expanduser(), tmp)
        print(canonical_json(verify(root, manifest)))


if __name__ == "__main__":
    main()
