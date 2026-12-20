"""Stage public results and local review tools. Never serve the checkout root."""
from pathlib import Path
import hashlib
import json
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]


def build(destination, media=None):
    destination.mkdir(parents=True, exist_ok=False)
    data = destination / "data"
    data.mkdir()
    for pattern in ("*.html", "*.css", "*.js"):
        for file in (ROOT / "web").glob(pattern):
            shutil.copyfile(file, destination / file.name)
    for name in ("field-results", "field-arena", "field-media", "field-captions",
                 "field-outcomes", "field-hardware", "policy-results", "policy-replay"):
        shutil.copyfile(ROOT / f"reports/{name}.json", data / f"{name}.json")
    captions = json.loads((data / "field-captions.json").read_text())
    rows = json.loads((ROOT / "reports/field-labels.json").read_text())
    labels = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                  allow_nan=False) + "\n").encode() for row in rows)
    if hashlib.sha256(labels).hexdigest() != captions["export_sha256"]:
        raise ValueError("Label export differs from the published GPU run")
    (data / "field-labels.jsonl").write_bytes(labels)
    shutil.copyfile(ROOT / "manifests/field-camera.json", data / "camera.json")
    shutil.copyfile(ROOT / "manifests/field-media.json", data / "recordings.json")

    for name in ("LICENSE-ArmnetBench", "LICENSE-NVIDIA"):
        shutil.copyfile(ROOT / name, data / (name + ".txt"))
    (data / "NOTICE.txt").write_text(
        "ArmnetBench v0.1 · Armnet arm farm · https://armnet.dev\n"
        "Recorded ACT policy. Each bundled attempt has three unmodified camera files.\n"
        "Source: https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/tree/v1.0\n"
        "The dataset card marks these recordings Apache-2.0. See LICENSE-ArmnetBench.txt.\n"
        "FLORA captions are separate model predictions for research and evaluation.\n",
        encoding="utf-8")
    if media is not None:
        manifest = json.loads((data / "recordings.json").read_text())
        allowed = {e["id"]: e["cameras"] for e in manifest["episodes"]}
        for ep in captions["episodes"]:
            for role in ("top", "left_wrist", "right_wrist"):
                camera = allowed[ep["id"]][role]
                path = media / (camera["sha256"] + ".mp4")
                if path.stat().st_size != camera["bytes"]:
                    raise ValueError("Camera size changed")
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != camera["sha256"]:
                    raise ValueError("Camera digest changed")
                (data / path.name).write_bytes(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="a new, empty output path")
    parser.add_argument("--media", type=Path, help="Include pinned camera files for the annotated attempts")
    args = parser.parse_args()
    build(args.destination, args.media)
