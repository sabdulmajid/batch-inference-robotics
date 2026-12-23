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


def freeze(root, count, output, *, cost_panel=False):
    if cost_panel:
        if count is not None:
            raise ValueError("The cost panel requires the complete manifest")
    elif type(count) is not int or not 1 <= count <= len(SAMPLE):
        raise ValueError("Choose a prefix of the frozen hardware sample")
    inputs = {j["id"]: j for j in get_jobs(root.resolve(strict=True), download=False)}
    hashes = cameras()
    order = list(hashes) if cost_panel else SAMPLE[:count]
    if cost_panel and (len(order) != 12 or set(inputs) != set(order)):
        raise ValueError("Incomplete cost panel")
    rows = []
    for episode in order:
        job = inputs[episode]
        rows.append(dict(id=episode, profile="yam", video=job["video"], left_wrist=job["left_wrist"],
                         right_wrist=job["right_wrist"], source_sha256=hashes[episode]))
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical_json(row) + "\n")
    jobs = load_manifest(output, contract={"purpose": "pinned_hardware_inputs"})
    if [job.id for job in jobs] != order:
        raise ValueError("Unexpected episode order")
    return [job.id for job in jobs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/field-media/media"))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--count", type=int, choices=range(1, len(SAMPLE) + 1))
    selection.add_argument("--cost-panel", action="store_true",
                           help="Use all 12 recordings in the pinned media manifest order")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.root, args.count, args.output, cost_panel=args.cost_panel)))
