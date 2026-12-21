"""Measure cross-request reuse of synchronized three-camera FLORA inputs on CPU.

Count a position if an earlier request in the same stage and episode contained
it. Keep padding. Restart ordered pairs at each video block. RGB keys include
size and pixels, independent of source index. Measurement stops before the
processor. No embedding, model output, memory saving or speedup is inferred.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import platform
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bir.field_media import prepare_windows
from bir.manifest import canonical_json
from bir.native import NativeBackend, UPSTREAM_COMMIT

if __package__:
    from .field_media import PIN, digest, get_jobs
else:
    from field_media import PIN, digest, get_jobs


CAPTIONS = Path(__file__).resolve().parents[1] / "reports/field-captions.json"
CAPTIONS_SHA = "d0c2f1b1153f62d33dbb49c6020be91c302670ea12780969c10c983689d0ad73"
# Canonical digest of the actual paired run's initial TempSeg indices and
# Captioner blocks for the three episodes in reports/field-captions.json.
PLAN_SHA = "b0d6bc20bf9c9b152af49b4a5c5e9f6f1278ab0461e9cb8106f52110de6cfefc"


def overlap(requests):
    """Each request contains blocks of (synchronized frame index, RGB key)."""
    seen = {kind: set() for kind in ("indices", "frames", "pairs", "blocks")}
    counts = Counter(requests=0)
    for blocks in requests:
        current = {kind: [] for kind in seen}
        for block in blocks:
            if not block or len(block) % 2:
                raise ValueError("Expected whole two-frame groups in each video block")
            indices, rgb = zip(*block)
            current["indices"].extend(indices)
            current["frames"].extend(rgb)
            current["pairs"].extend(zip(rgb[::2], rgb[1::2]))
            current["blocks"].append(rgb)
        if not current["blocks"]:
            raise ValueError("Missing video block")
        counts["requests"] += 1
        for kind, items in current.items():
            counts[kind] += len(items)
            counts["repeated_" + kind] += sum(item in seen[kind] for item in items)
            seen[kind].update(items)
    return counts


def key(image):
    if image.mode != "RGB":
        raise ValueError("Expected a three-camera RGB mosaic")
    return image.size, sha256(image.tobytes()).digest()


def caption_requests(backend, episode, record):
    """Run the native planner, normalization and PNG round trip only."""
    if episode.videos["main"].duration_s != record["duration_s"]:
        raise ValueError("Caption duration mismatch")
    requests = []

    def capture(plan, frames, *_):
        requests.append([[(i, key(frames[i])) for i in block["indices"]]
                         for block in plan["blocks"]])
        return None, ""

    session = SimpleNamespace(load=lambda _: (None, None))
    with patch.object(backend.pipeline, "three_view_caption_inputs", capture), \
            patch.object(backend.pipeline, "generate", lambda *_: ""):
        _, audit = backend.pipeline.caption_three(
            episode.videos, record["segments"], session, "", backend.progress)
    if len(audit) != len(record["segments"]) or len(requests) != len(audit):
        raise ValueError("Missing caption inputs")
    return requests, [row["blocks"] for row in audit], [row["common_geometry"]["scale"] for row in audit]


def check(root, source):
    if not __debug__ or digest(CAPTIONS) != CAPTIONS_SHA:
        raise ValueError("Need unchanged caption report and enabled Python assertions")
    records = {row["id"]: row for row in json.loads(CAPTIONS.read_text())["episodes"]}
    jobs = get_jobs(root, download=False)
    backend = NativeBackend(source)
    import av
    import PIL
    totals = dict(tempseg=Counter(), captioner=Counter())
    plans = {}
    scales = []
    try:
        for job in jobs:
            episode = backend.prepare(job)
            windows = []

            def capture(indices, images):
                windows.append([[(i, key(im)) for i, im in zip(indices, images, strict=True)]])

            prepare_windows(backend, episode, capture)
            totals["tempseg"].update(overlap(windows))
            if job["id"] in records:
                requests, blocks, factors = caption_requests(backend, episode, records[job["id"]])
                scales.append(dict(id=job["id"], factors=factors))
                totals["captioner"].update(overlap(requests))
                plans[job["id"]] = dict(temporal=[[i for i, _ in w[0]] for w in windows],
                                        captions=blocks)
        if (sha256(canonical_json(plans).encode()).hexdigest() != PLAN_SHA
                or any(backend.session.load_counts.values())):
            raise ValueError("Native plans changed or a model was loaded")
    finally:
        backend.close()
    return dict(schema="bir.field.reuse.v1", manifest_sha256=PIN, captions_sha256=CAPTIONS_SHA,
                system=platform.system(), arch=platform.machine(), av=av.__version__, pillow=PIL.__version__,
                caption_scales=scales, paired_plan_sha256=PLAN_SHA, flora_revision=UPSTREAM_COMMIT, model_calls=0,
                repeat_scope="earlier requests within stage and episode, including padding",
                tempseg=dict(episodes=len(jobs), rgb="initial mosaics", **totals["tempseg"]),
                captioner=dict(episodes=len(plans), rgb="normalized mosaics", **totals["captioner"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("third_party/Flora"))
    parser.add_argument("--root", type=Path, default=Path(".local/field-media/media"))
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.source), indent=2))
