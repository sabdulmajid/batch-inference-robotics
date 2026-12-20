"""Create train-only robomimic masks matched by starting object position."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np

# Environment, observation width and index of the object's world X coordinate.
PROFILES = {"lift": ("Lift", 10, 0), "can": ("PickPlaceCan", 14, 7)}


def _number(name):
    if not re.fullmatch(r"demo_(0|[1-9][0-9]*)", name):
        raise ValueError(f"Invalid demonstration ID {name!r}")
    return int(name[5:])


def _split(f):
    train, valid = [], []
    for name, ids in (("train", train), ("valid", valid)):
        mask = f[f"mask/{name}"]
        if mask.ndim != 1 or not len(mask):
            raise ValueError(f"Expected a nonempty {name} mask")
        ids.extend(mask.asstr()[:].tolist())
    combined = train + valid
    if len(set(combined)) != len(combined) or set(combined) != set(f["data"]):
        raise ValueError("Train and valid must partition all demonstrations exactly once")
    return sorted(train, key=_number)


def _row(demo, g, width, offset):
    actions, objects = g["actions"], g["obs/object"]
    steps = len(actions)
    if (not steps or steps != g.attrs["num_samples"] or actions.shape != (steps, 7)
            or actions.dtype.kind != "f" or not np.isfinite(actions[:]).all()):
        raise ValueError(f"{demo} has invalid action data or step count")
    if (objects.shape != (steps, width) or objects.dtype.kind != "f"
            or not np.isfinite(objects[0]).all()):
        raise ValueError(f"{demo} has invalid initial object data or step count")
    x, y = objects[0, offset:offset + 2]
    return dict(demo=demo, steps=steps, x=float(x), y=float(y))


def select(dataset_path: Path, task: str, seed: int) -> dict:
    """Use only train rows. Ties use the numeric demo ID, including at cell edges."""
    if task not in PROFILES or type(seed) is not int or seed < 0:
        raise ValueError("Expected lift or can and a nonnegative integer seed")
    env, width, offset = PROFILES[task]
    with h5py.File(dataset_path, "r") as f:
        if json.loads(f["data"].attrs["env_args"])["env_name"] != env:
            raise ValueError(f"Expected environment {env}")
        train = _split(f)
        rows = [_row(name, f["data"][name], width, offset) for name in train]

    def thirds(indices, key):
        # Row indices follow numeric demo IDs, independent of mask order.
        return np.array_split(sorted(indices, key=lambda i: (rows[i][key], i)), 3)

    rng = np.random.default_rng(seed + 100000)
    for a, band in enumerate(thirds(range(len(rows)), "x")):
        for b, group in enumerate(thirds(band, "y")):
            count = len(group) // 2
            short = set(sorted(group, key=lambda i: (rows[i]["steps"], i))[:count])
            random = set(rng.choice(sorted(group), size=count, replace=False))
            for i in group:
                rows[i].update(cell=3 * a + b, short=i in short, random=i in random)
    result = {"all": train, "rows": rows}
    for arm in ("short", "random"):
        result[arm] = [row["demo"] for row in rows if row[arm]]
    return result


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(dataset: Path, task: str, seed: int, out: Path):
    """Publish a separate copy, a review table and a manifest. Never replace a run."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        copy = Path(tmp) / "selected.hdf5"
        table = Path(tmp) / "selection.csv"
        metadata = Path(tmp) / "selection.json"
        shutil.copyfile(dataset, copy)
        digest = _sha256(copy)
        if _sha256(dataset) != digest:
            raise ValueError("Source changed while copying")
        chosen = select(copy, task, seed)
        if not chosen["short"]:
            raise ValueError("No cell has at least two training demonstrations")
        with h5py.File(copy, "r+") as f:
            if not isinstance(f.get("mask", getlink=True), h5py.HardLink):
                raise ValueError("Mask group must belong to the input file")
            for arm in ("short", "random"):
                f["mask"].create_dataset(f"bir_{arm}", data=np.asarray(chosen[arm], dtype="S"))
        rows = chosen.pop("rows")
        with table.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest = dict(schema="bir.policy-selection.v1", task=task, seed=seed,
                        method="shortest-half-per-xy-third", source_sha256=digest,
                        files={p.name: _sha256(p) for p in (copy, table)}, members=chosen)
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        out.mkdir()
        for path in (copy, table, metadata):
            path.rename(out / path.name)
    return {key: len(ids) for key, ids in chosen.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--task", choices=PROFILES, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    print(json.dumps(export(args.dataset, args.task, args.seed, args.out)))


if __name__ == "__main__":
    main()
