"""Stage public results and local review tools. Never serve the checkout root."""
from pathlib import Path
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]


def build(destination):
    destination.mkdir(parents=True, exist_ok=False)
    data = destination / "data"
    data.mkdir()
    for pattern in ("*.html", "*.css", "*.js"):
        for file in (ROOT / "web").glob(pattern):
            shutil.copyfile(file, destination / file.name)
    for name in ("field-results", "field-arena", "field-media"):
        shutil.copyfile(ROOT / f"reports/{name}.json", data / f"{name}.json")
    shutil.copyfile(ROOT / "manifests/field-camera.json", data / "camera.json")
    shutil.copyfile(ROOT / "manifests/field-media.json", data / "recordings.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="a new, empty output path")
    build(parser.parse_args().destination)
