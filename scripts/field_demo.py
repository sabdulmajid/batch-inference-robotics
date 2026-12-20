"""Replay the YAM takeover inspection and prepare two episodes for a loader check."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import pyarrow.parquet as pq

from bir.field_data import _destination, _write, curate, inspect_dataset
from bir.manifest import file_sha256

if __package__:
    from . import field_results as field
else:  # Direct invocation from a checkout or extracted wheel resources
    import field_results as field


CAMERA_PIN = "5e5e1f185f71530de38e089c85a43f3b4e2b3c0df9812f5b035671eb3d76fbe0"
KEEP = (36, 52)  # Reader verification only. Neither ID implies a quality label.


def takeover(result):
    """Locate the scored window and map its episode clock to the original camera."""
    episode = next(e for e in result["episodes"] if e["id"] == 36)
    frame = 50 * 40
    score, = [s for s in result["scores"] if s[:2] == [36, frame]]
    onset, = score[4]
    start, end = next(span for span in episode["interventions"] if span[0] == onset)
    camera = episode["video"]
    offset = camera["start_s"]
    return dict(episode_index=36, window_s=[frame/40, (frame+field.STEP)/40],
                gap=score[2], rank=result["gap"]["selected"].index([36, frame])+1,
                review_budget=result["review_budget"], eligible_windows=result["windows"],
                operator_s=[start/40, end/40], camera_window_start_s=offset+frame/40,
                camera_takeover_s=offset+start/40,
                camera_path=(f"videos/observation.images.egocentric/chunk-{camera['chunk']:03d}/"
                             f"file-{camera['file']:03d}.mp4"))


def original_video(root, path, fetch):
    raw = field.PLAN.with_name("field-camera.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CAMERA_PIN:
        raise ValueError("Changed camera manifest")
    camera = json.loads(raw)
    entry, = [f for f in camera["files"] if f["path"] == path]
    return field.get_file(root, camera, entry, fetch)


def export_rows(root, out, lengths):
    """Keep original values, columns and IDs. This subset is not a new LeRobot root."""
    source = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(source, filters=[("episode_index", "in", list(lengths))])
    if table["episode_index"].to_pylist() != [i for i,n in lengths.items() for _ in range(n)]:
        raise ValueError("Selected episodes differ in membership, order or length")
    with out.open("xb") as stream:
        pq.write_table(table, stream)
    if not pq.read_table(out).equals(table):
        raise ValueError("Exported rows differ from source")
    return table.num_rows


def run(cache, output, *, fetch=False, video=False):
    root = cache / "yam"
    output = _destination(root, output)
    field.inputs(cache, fetch, names=("yam",))
    report = inspect_dataset(root, verify_rows=True)
    print(f"Verified {report['verified_rows']:,} rows in {report['episode_count']} YAM episodes.")
    event = takeover(field.rack(root))
    print(f"Episode 36 · 50–52 s · review rank {event['rank']} of {event['eligible_windows']} windows")
    print(f"Operator takeover at {event['operator_s'][0]:.3f} s · camera time {event['camera_takeover_s']:.3f} s")
    if video:
        print("Verified video", original_video(root, event["camera_path"], fetch))

    output.mkdir(parents=True, exist_ok=False)
    _write(output / "inspection.json", report)
    choices = dict(schema="bir.selection.v1", dataset_id=report["dataset_id"], rows_id=report["rows_id"],
                   episodes=[dict(episode_index=i, decision="keep", reason="Verify ordered LeRobot reader")
                             for i in KEEP])
    _write(output / "choices.json", choices)
    curate(root, output / "choices.json", output / "curated")
    selection = json.loads((output / "curated/selection.json").read_text())
    ids = selection["keep_indices"]
    lengths = {i: report["episodes"][i]["length"] for i in ids}
    out = output / "selected.parquet"
    count = export_rows(root, out, lengths)
    field.inputs(cache, False, names=("yam",))
    summary = dict(schema="bir.field.demo.v1", manifest_sha256=field.PIN, dataset_id=report["dataset_id"],
                   rows_id=report["rows_id"], verified_rows=report["verified_rows"],
                   episode_count=report["episode_count"], takeover=event, video_verified=video,
                   keep_indices=ids, selected_rows=count, parquet_sha256=file_sha256(out))
    _write(output / "summary.json", summary)
    print(f"Reader check · episodes {ids} · {count:,} rows in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".local/field"), help="Parent of the yam directory")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned inputs with curl (20.5 MB)")
    parser.add_argument("--video", action="store_true", help="Also verify the original egocentric MP4 (198 MB)")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    try:
        run(args.cache.expanduser(), args.output, fetch=args.fetch, video=args.video)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
