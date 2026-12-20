"""Selection uses only the train split and leaves the original HDF5 file intact."""

import csv
import hashlib
import json

import h5py
import numpy as np
import pytest

from scripts.policy_select import export, select


@pytest.fixture(params=["lift", "can"])
def dataset(tmp_path, request):
    task = request.param
    env, width, offset = ("Lift", 10, 0) if task == "lift" else ("PickPlaceCan", 14, 7)
    path = tmp_path / "demo.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": env})
        # Three trajectories per cell. The two shortest tie. Reverse mask order.
        for i in range(27):
            g = data.create_group(f"demo_{i}")
            steps = 3 if i % 3 == 0 else 2
            g.attrs["num_samples"] = steps
            g["actions"] = np.zeros((steps, 7))
            objects = np.zeros((steps, width))
            objects[0, offset:offset + 2] = (2 - i // 9, 2 - i // 3 % 3)
            g["obs/object"] = objects
        data.create_group("demo_27")  # Selection cannot use validation arrays.
        f["mask/train"] = np.asarray([f"demo_{i}" for i in reversed(range(27))], dtype="S")
        f["mask/valid"] = [b"demo_27"]
    return path, task


def test_ties_numeric_order_training_only_and_matched_counts(dataset):
    path, task = dataset
    result = select(path, task, 11)
    assert result["all"] == [f"demo_{i}" for i in range(27)]
    assert result["short"] == [f"demo_{i}" for i in range(1, 27, 3)]
    rng = np.random.default_rng(100011)
    expected = [rng.choice(range(i, i + 3), size=1, replace=False)[0] for i in range(24, -1, -3)]
    assert result["random"] == [f"demo_{i}" for i in sorted(expected)]
    assert [row["cell"] for row in result["rows"]] == [8 - i // 3 for i in range(27)]
    assert select(path, task, 12)["short"] == result["short"]
    assert select(path, task, 12)["random"] != result["random"]


def test_export_hashes_masks_and_refuse_duplicate(dataset, tmp_path):
    path, task = dataset
    out = tmp_path / "selection"
    original = path.read_bytes()
    counts = export(path, task, 11, out)
    assert counts == {"all": 27, "random": 9, "short": 9}
    assert path.read_bytes() == original
    metadata = json.loads((out / "selection.json").read_text())
    assert metadata["source_sha256"] == hashlib.sha256(original).hexdigest()
    for name in ("selected.hdf5", "selection.csv"):
        assert metadata["files"][name] == hashlib.sha256((out / name).read_bytes()).hexdigest()
    with (out / "selection.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 27
    with h5py.File(out / "selected.hdf5") as f:
        assert f["mask/valid"].asstr()[:].tolist() == ["demo_27"]
        for arm in ("short", "random"):
            ids = [r["demo"] for r in rows if r[arm] == "True"]
            assert f[f"mask/bir_{arm}"].asstr()[:].tolist() == ids == metadata["members"][arm]
    with pytest.raises(FileExistsError):
        export(path, task, 12, out)


@pytest.mark.parametrize("error", ["duplicate", "missing", "steps", "nan", "width", "position", "profile"])
def test_reject_bad_training_inputs(dataset, error):
    path, task = dataset
    with h5py.File(path, "r+") as f:
        g = f["data/demo_0"]
        if error == "duplicate":
            f["mask/train"][0] = b"demo_27"
        elif error == "missing":
            f["data"].create_group("demo_28")
        elif error == "steps":
            g.attrs["num_samples"] = 1
        elif error == "nan":
            g["actions"][-1, 2] = np.nan
        elif error == "width":
            del g["obs/object"]
            g["obs/object"] = np.ones((3, 8))
        elif error == "position":
            g["obs/object"][0, 0] = np.inf
        else:
            task = "lift" if task == "can" else "can"
    with pytest.raises(ValueError):
        select(path, task, 11)
