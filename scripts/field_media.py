"""Reproduce CPU timing of the two YAM frame preparation methods."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
import tempfile
import time

from bir import field_media
from bir.native import NativeBackend, UPSTREAM_COMMIT

MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "field-media.json"
PIN = "cfb4f871a5034fa9aa2c684a5c10777a619429e31aee7f1ff2d7943831b8e4ae"
BASELINE_BYTES = 256 * 1024**2
ORDER = ("cache", "stream", "stream", "cache")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_jobs(root, download):
    data = MANIFEST.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("The frozen benchmark manifest changed")
    manifest = json.loads(data)
    base = f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/"
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ep in manifest["episodes"]:
        job = dict(id=ep["id"], task=ep["task"], profile="yam")
        for role, rec in ep["cameras"].items():
            path = root / (rec["sha256"] + ".mp4")
            if download and not path.exists():
                with tempfile.NamedTemporaryFile(dir=root) as tmp:
                    subprocess.run([
                        "curl", "-q", "-fsSL", "--proto", "=https", "--max-time", "90",
                        "--max-filesize", str(rec["bytes"]), "-o", tmp.name, base + rec["path"],
                    ], check=True)
                    if digest(Path(tmp.name)) != rec["sha256"]:
                        raise ValueError(f"Wrong video bytes for {job['id']} {role}")
                    os.link(tmp.name, path)
            if path.stat().st_size != rec["bytes"] or digest(path) != rec["sha256"]:
                raise ValueError(f"Source mismatch for {job['id']} {role}")
            job["video" if role == "top" else role] = str(path)
        jobs.append(job)
    return jobs


def run_pass(source, jobs, method, check):
    backend = NativeBackend(source, frame_cache_bytes=BASELINE_BYTES if method == "cache" else 0)
    episodes = []
    cpu_start = time.process_time()
    start = time.perf_counter()
    for job in jobs:
        tic = time.perf_counter()
        ep = backend.prepare(job)
        main = ep.videos["main"]
        signature = hashlib.sha256()

        def consume(indices, images):
            if check:
                signature.update(f"window {len(indices)} ".encode())
                for i, image in zip(indices, images, strict=True):
                    if image.size != (768, 648) or image.mode != "RGB":
                        raise ValueError("Unexpected mosaic format")
                    signature.update(f"{i} {main.pts_us[i]} ".encode())
                    signature.update(image.tobytes())

        stats = field_media.prepare_windows(backend, ep, consume, method=method)
        row = dict(id=job["id"], task=job["task"], duration_s=main.duration_s,
                   wall_s=round(time.perf_counter() - tic, 6), **stats)
        if check:
            row["mosaic_sha256"] = signature.hexdigest()
        episodes.append(row)
    wall_s = time.perf_counter() - start
    cpu_s = time.process_time() - cpu_start
    if any(backend.session.load_counts.values()):
        raise RuntimeError("Unexpected model load")
    backend.close()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    return dict(method=method, wall_s=round(wall_s, 6), peak_rss_mib=round(mib, 2),
                cpu_s=round(cpu_s, 6), episodes=episodes)


def identity(row):
    return {k: v for k, v in row.items() if k not in ("wall_s", "stream_peak_rgb_bytes")}


def compare(jobs, child):
    """Digest passes precede timing. Fail closed on missing episodes or mismatches."""
    ids = [job["id"] for job in jobs]

    def run(method, check):
        result = child(method, check)
        if result["method"] != method or [e["id"] for e in result["episodes"]] != ids:
            raise ValueError("Method or episode identity mismatch")
        return result

    first = [identity(e) for e in run("cache", True)["episodes"]]
    second = run("stream", True)["episodes"]
    if first != [identity(e) for e in second] or any(not e.get("mosaic_sha256") for e in first):
        raise ValueError("Mosaic or presentation clock mismatch")
    reference = [{k: v for k, v in e.items() if k != "mosaic_sha256"} for e in first]
    methods = {m: dict(runs=[]) for m in ("cache", "stream")}
    for method in ORDER:
        trial = run(method, False)
        rows = trial.pop("episodes")
        if [identity(e) for e in rows] != reference:
            raise ValueError("Timed work differs from the verification pass")
        trial["episode_seconds"] = [e["wall_s"] for e in rows]
        methods[method]["runs"].append(trial)
    for result in methods.values():
        result["median_s"] = median(t["wall_s"] for t in result["runs"])
        result["peak_rss_mib"] = max(t["peak_rss_mib"] for t in result["runs"])
    speedup = methods["cache"]["median_s"] / methods["stream"]["median_s"]
    totals = dict(episodes=len(ids), source_s=round(sum(e["duration_s"] for e in first), 6),
                  windows=sum(e["windows"] for e in first), slots=sum(e["slots"] for e in first),
                  unique_frames=sum(e["unique_frames"] for e in first))
    return dict(status="complete", episodes=first, methods=methods, totals=totals, identical=True,
                stream_peak_rgb_bytes=max(e["stream_peak_rgb_bytes"] for e in second),
                speedup=round(speedup, 6), time_saved_pct=round(100 * (1 - 1 / speedup), 6),
                meets_1_5x=speedup >= 1.5, failures=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Private video cache")
    parser.add_argument("--source", type=Path, default=Path("third_party/Flora"))
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("cache", "stream"), help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("The pinned FLORA checks need an interpreter without -O")
    if args.download_only:
        get_jobs(args.root, True)
        return
    if args.worker:
        print(json.dumps(run_pass(args.source, get_jobs(args.root, False), args.worker, args.check)))
        return
    if not args.output or args.output.exists():
        parser.error("Supply a new --output filename")

    import av
    import PIL

    def child(method, check):
        command = [sys.executable, "-B", __file__, "--source", str(args.source),
                   "--root", str(args.root), "--worker", method]
        if check:
            command.append("--check")
        return json.loads(subprocess.check_output(command, text=True))

    summary = dict(
        schema_version="bir_field_media_v1", manifest_sha256=PIN, order=ORDER,
        planned_episodes=12, cache_rgb_bytes=BASELINE_BYTES,
        stream_limit_rgb_bytes=field_media.DEFAULT_RGB_BYTES, model_calls=0,
        environment=dict(system=platform.system(), machine=platform.machine(),
                         python=platform.python_version(), pillow=PIL.__version__, av=av.__version__,
                         flora_revision=UPSTREAM_COMMIT, script_sha256=digest(Path(__file__)),
                         field_media_sha256=digest(Path(field_media.__file__))),
    )
    try:
        summary.update(compare(get_jobs(args.root, False), child))
    except Exception as exc:
        summary.update(status="failed", failures=[type(exc).__name__], identical=None)
        raise
    finally:
        with args.output.open("x") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
