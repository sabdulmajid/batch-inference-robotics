"""Join published ArmnetBench task outcomes to the fixed GPU sample by camera path."""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pyarrow.parquet as pq

if __package__:
    from .field_media import MANIFEST, PIN
    from .field_native_check import SAMPLE
else:
    from field_media import MANIFEST, PIN
    from field_native_check import SAMPLE


SOURCE_PATH = "bimanual_so101/train-00000-of-00001.parquet"
SOURCE_SHA256 = "e147be28c0b6a06ffe54ff3f4bbe37135f749c545cbb26516d4702da3c0fd6b0"
COLUMNS = ["frames", "id", "data_source", "is_robot", "task", "quality_label"]
VIEWS = ("top", "left_wrist", "right_wrist")


def outcome(episode, by_path):
    name, cameras = episode["id"], episode["cameras"]
    task, policy, number = name.split("/")
    if episode["task"] != task or set(cameras) != set(VIEWS):
        raise ValueError(f"Unexpected task or camera set for {name}")
    prefix = f"videos/{task}/{policy}/"
    source = cameras["top"]["path"].removeprefix(prefix).removesuffix(f"_ep{number}_top.mp4")
    trajectory = f"armnetbench/{task}/{policy}/{source}/ep{number}"
    labels = set()
    for view in VIEWS:
        path = cameras[view]["path"]
        if path != f"{prefix}{source}_ep{number}_{view}.mp4" or len(by_path.get(path, [])) != 1:
            raise ValueError(f"Expected one matching {view} video for {name}")
        row = by_path[path][0]
        if (row["id"] != f"{trajectory}/{view}" or row["data_source"] != "armnetbench"
                or row["is_robot"] is not True):
            raise ValueError(f"Incorrect camera or trajectory identity for {name}")
        if (not isinstance(row["task"], str) or not row["task"].strip()
                or row["quality_label"] not in ("successful", "suboptimal", "failure")):
            raise ValueError(f"Missing task or invalid outcome for {name}")
        labels.add((row["task"], row["quality_label"]))
    if len(labels) != 1:
        raise ValueError(f"Camera rows disagree on task or outcome for {name}")
    instruction, label = labels.pop()
    return dict(id=name, trajectory_id=trajectory, task=instruction, quality_label=label)


def report(source):
    media = MANIFEST.read_bytes()
    raw = source.read_bytes()
    if sha256(media).hexdigest() != PIN or sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("ArmnetBench manifest or outcome file differs from the pinned release")
    manifest = json.loads(media)
    episodes = {ep["id"]: ep for ep in manifest["episodes"]}
    by_path = defaultdict(list)
    table = pq.ParquetFile(BytesIO(raw)).read(columns=COLUMNS, use_threads=False)
    for row in table.to_pylist():
        by_path[row["frames"]].append(row)
    return dict(schema="bir.field.outcomes.v1", dataset=manifest["dataset"], revision=manifest["revision"],
                source_path=SOURCE_PATH, source_sha256=SOURCE_SHA256, manifest_sha256=PIN,
                episodes=[outcome(episodes[name], by_path) for name in SAMPLE])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help=SOURCE_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = report(args.source)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
