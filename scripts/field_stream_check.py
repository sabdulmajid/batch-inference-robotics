"""Replay pinned YAM predictor requests on CPU and compare ordered RGB digests.

Use the real predictor up to its processor call. Replace the processor and
generator with test callbacks. No model outputs or performance measurements.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from bir import robot_preparation
from bir.field_media import DEFAULT_RGB_BYTES
from bir.native import NativeBackend, UPSTREAM_COMMIT
from bir.manifest import canonical_json

if __package__:
    from .field_media import PIN, digest, get_jobs, run_pass
else:
    from field_media import PIN, digest, get_jobs, run_pass


REFERENCE = Path(__file__).resolve().parents[1] / "reports/field-media.json"
REFERENCE_SHA = "a1e05be0bcd4a663626f4ab0ffe823808e12d07f286a9b025c7781d60a66b962"


def check_episode(backend, job, expected):
    from flora_runtime.video_segmentation.fine_temporal import window_from_scope
    from flora_runtime.video_segmentation.scope_scheduler import schedule_fine_scopes

    ep = backend.prepare(job)
    adapter = backend.pipeline.a
    main = ep.videos["main"]
    sid = "upload_" + main.sha256[:24]
    source = adapter.AnnotationSource(source_id=sid, location=str(main.path),
                                      duration_s=main.duration_s, fps=float(main.rate))
    profile = adapter.PROFILES["yam"]
    scopes = schedule_fine_scopes(source_id=sid, duration_s=main.duration_s, window_profile_id=profile)
    binding = dict(candidate_id="flora_final", checkpoint_sha256=backend.config.MODELS["tempseg"]["sha256"],
                   model_io_contract=adapter.fine_window_profile(profile).model_io_contract)
    request = dict(source=dict(source_id=sid), model_binding=binding,
                   windows=[window_from_scope(s).worker_payload() for s in scopes])
    predictor = backend.pipeline.Predictor(ep.videos, source, "yam", binding, None, None, "", backend.progress)
    signature = sha256()

    def capture(frames, window, *args):
        indices = adapter.temporal_frame_plan(window, list(main.pts_us))["source_frame_indices"]
        signature.update(f"window {len(indices)} ".encode())
        for index, image in zip(indices, frames, strict=True):
            if image.size != (768, 648) or image.mode != "RGB":
                raise ValueError("Unexpected mosaic format")
            signature.update(f"{index} {main.pts_us[index]} ".encode())
            signature.update(image.tobytes())
        return None, ""

    with backend._execution(), robot_preparation.robot_windows(backend, ep) as stats, \
            patch.object(backend.pipeline, "temporal_inputs", capture), \
            patch.object(backend.pipeline, "generate", lambda *args: "input-check-only"):
        predictor.predict(request)
    slots = sum(len(c["frame_plan"]["source_frame_indices"]) for c in predictor.calls)
    if (job["id"] != expected["id"] or signature.hexdigest() != expected["mosaic_sha256"]
            or slots != expected["slots"] or stats["fallbacks"] or any(backend.session.load_counts.values())
            or not (stats["hits"] == stats["prepared_windows"] == len(predictor.calls) == expected["windows"])
            or not 0 < stats["peak_rgb_bytes"] <= DEFAULT_RGB_BYTES):
        raise ValueError(f"Unexpected streaming input or execution for {job['id']}")
    return dict(id=job["id"], hits=stats["hits"], slots=slots, fallbacks=stats["fallbacks"],
                mosaic_sha256=signature.hexdigest())


def check(root, source, *, local_reference=False):
    if digest(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Published media reference changed")
    reference = json.loads(REFERENCE.read_text())
    jobs = get_jobs(root, download=False)
    published = reference["episodes"]
    expected_rows = published
    if local_reference:
        # SIMD color conversion in the native decoder can vary by platform.
        # Compare the two paths on the same host and disclose any cross-host drift.
        expected_rows = run_pass(source, jobs, "cache", True)["episodes"]
        for prior, current in zip(published, expected_rows, strict=True):
            if any(prior[key] != current[key] for key in
                   ("id", "windows", "slots", "unique_frames", "duration_s")):
                raise ValueError("Workload differs from the pinned reference")
    backend = NativeBackend(source, preparation_mode="robot-stream")
    try:
        rows = [check_episode(backend, job, expected)
                for job, expected in zip(jobs, expected_rows, strict=True)]
    finally:
        backend.close()
    report = dict(schema="bir.field.stream-check.v1", boundary="predictor_before_processor",
                flora_revision=UPSTREAM_COMMIT, manifest_sha256=PIN, reference_sha256=REFERENCE_SHA,
                adapter_sha256=digest(Path(robot_preparation.__file__)), model_calls=0,
                episodes=len(rows), hits=sum(e["hits"] for e in rows),
                fallbacks=sum(e["fallbacks"] for e in rows), slots=sum(e["slots"] for e in rows),
                results=rows)
    if local_reference:
        import av, platform
        report.update(comparison="same_host_native_cache", platform=platform.system(),
                      architecture=platform.machine(), av=av.__version__,
                      published_mosaic_matches=sum(a["mosaic_sha256"] == b["mosaic_sha256"]
                                                   for a, b in zip(published, rows, strict=True)))
    return report


def write_manifest(root, path):
    """Create a single pinned three-camera job. Paths are local to the user."""
    job = get_jobs(root, download=False)[0]
    cameras = {"main": "video", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
    row = dict(id=job["id"], profile="yam", source_sha256={})
    for role, key in cameras.items():
        video = Path(job[key]).resolve(strict=True)
        row[key] = str(video)
        row["source_sha256"][role] = video.stem
    with path.open("x") as stream:
        stream.write(canonical_json(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("third_party/Flora"))
    parser.add_argument("--root", type=Path, default=Path(".local/field-media/media"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-reference", action="store_true",
                        help="Compare exact images with the native decoder on this host and report cross-host differences")
    parser.add_argument("--manifest", type=Path,
                        help="Also write a ready-to-inspect manifest for the first verified recording")
    args = parser.parse_args()
    if args.manifest and (args.manifest.exists() or args.manifest.resolve() == args.output.resolve()):
        parser.error("Use separate new paths for the CPU report and input manifest")
    report = check(args.root, args.source, local_reference=args.local_reference)
    with args.output.open("x") as out:
        out.write(json.dumps(report, indent=2) + "\n")
    if args.manifest:
        write_manifest(args.root, args.manifest)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}))
