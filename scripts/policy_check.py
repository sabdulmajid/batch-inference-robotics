"""Verify a CLI export with the robomimic loader and the original HDF5 file."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .policy_report import require, sha, read
    from .policy_env import KEYS
    from .policy_select import select
else:
    from policy_report import require, sha, read
    from policy_env import KEYS
    from policy_select import select


def check(path, folder):
    from robomimic.utils.dataset import SequenceDataset
    version = importlib.metadata.version("robomimic")
    require(version == "0.5.0", "Expected robomimic 0.5.0")
    manifest = read(folder / "selection.json")
    require(manifest["schema"] == "bir.policy-selection.v1" and
            manifest["source_sha256"] == sha(path), "Wrong source or selection version")
    for name in ("selected.hdf5", "selection.csv"):
        require(manifest["files"][name] == sha(folder / name), "Changed training export")
    task = manifest["task"]
    selection = select(path, task, manifest["seed"])
    expected = selection.pop("rows")
    require(manifest["members"] == selection, "Unexpected mask members")
    with (folder / "selection.csv").open(encoding="utf-8", newline="") as file:
        require(list(csv.DictReader(file)) == [{k: str(v) for k, v in r.items()} for r in expected],
                "Unexpected review rows")
    results = []
    with h5py.File(path) as source:
        for arm in ("short", "random"):
            mask = "bir_" + arm
            ds = SequenceDataset(hdf5_path=str(folder / "selected.hdf5"), obs_keys=list(KEYS),
                                 action_keys=["actions"], dataset_keys=["actions"],
                                 action_config={"actions": {"normalization": None}},
                                 filter_by_attribute=mask, load_next_obs=False)
            try:
                require(ds.demos == selection[arm], "Loader membership mismatch")
                start = 0
                for name in ds.demos:
                    demo = source["data"][name]
                    n = len(demo["actions"])
                    for step in (0, n - 1):
                        batch = ds[start + step]
                        np.testing.assert_array_equal(batch["actions"][0].astype("f4"),
                                                      demo["actions"][step].astype("f4"))
                        for key in KEYS:
                            np.testing.assert_array_equal(batch["obs"][key][0].astype("f4"),
                                                          demo["obs"][key][step].astype("f4"))
                    start += n
                require(len(ds) == start, "Loader transition count differs")
                results.append(dict(mask=mask, demos=len(ds.demos), transitions=len(ds),
                                    endpoint_checks=2 * len(ds.demos)))
            finally:
                ds.close_and_delete_hdf5_handle()
    return dict(task=task, robomimic=version, seed=manifest["seed"],
                source=manifest["source_sha256"], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.dataset, args.selection)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
