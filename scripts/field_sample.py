"""Create an ordered, pinned three-camera manifest for the hardware comparison."""
import argparse
import json
from pathlib import Path

from bir.manifest import canonical_json, load_manifest

if __package__:
    from .field_media import get_jobs
    from .field_native_check import SAMPLE, cameras
else:
    from field_media import get_jobs
    from field_native_check import SAMPLE, cameras


def freeze(root, count, output):
    if type(count) is not int or not 1 <= count <= len(SAMPLE):
        raise ValueError("Choose a prefix of the frozen hardware sample")
    inputs = {j["id"]: j for j in get_jobs(root.resolve(strict=True), download=False)}
    hashes = cameras()
    rows = []
    for episode in SAMPLE[:count]:
        job = inputs[episode]
        rows.append(dict(id=episode, profile="yam", video=job["video"], left_wrist=job["left_wrist"],
                         right_wrist=job["right_wrist"], source_sha256=hashes[episode]))
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical_json(row) + "\n")
    jobs = load_manifest(output, contract={"purpose": "pinned_hardware_inputs"})
    if [job.id for job in jobs] != SAMPLE[:count]:
        raise ValueError("Unexpected episode order")
    return [job.id for job in jobs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/field-media/media"))
    parser.add_argument("--count", type=int, required=True, choices=range(1, len(SAMPLE) + 1))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.root, args.count, args.output)))
