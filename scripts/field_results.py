"""Reproduce the frozen folding and tool-rack panels from pinned LeRobot v3 rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import os
import subprocess
import tempfile

import pyarrow.parquet as pq

from bir.field_data import inspect_dataset
from bir.manifest import file_sha256

PLAN = Path(__file__).resolve().parents[1] / "manifests/field-data.json"
PIN = "b1bb17b990cd9dd679607932fa55e073a33f5bb9e901337f038409014eab6607"
STEP = 80  # two seconds at 40 Hz
TASK = "Fold the brown tea towel"


def verify(path, entry):
    if (path.stat().st_size != entry["bytes"] or
            file_sha256(path) != entry["sha256"]):
        raise ValueError(f"Source mismatch for {entry['path']}")


def get_file(root, source, entry, fetch):
    path = root / entry["path"]
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            subprocess.run([
                "curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                "--max-time", "120", "--max-filesize", str(entry["bytes"]), "-o", tmp.name,
                f"https://huggingface.co/datasets/{source['source']}/{entry['path']}",
            ], check=True)
            verify(Path(tmp.name), entry)
            os.link(tmp.name, path)  # Only publish complete bytes. Never replace existing sources.
    verify(path, entry)
    return path


def inputs(cache, fetch, names=None):
    raw = PLAN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Changed input manifest")
    manifest = json.loads(raw)
    for name in manifest if names is None else names:
        source = manifest[name]
        root = cache / name
        for entry in source["files"]:
            get_file(root, source, entry, fetch)
        # Do not silently include additional, unpinned shards.
        for folder in ("meta/episodes", "data"):
            actual = {p.relative_to(root).as_posix() for p in (root / folder).rglob("*.parquet")}
            expected = {f["path"] for f in source["files"] if f["path"].startswith(folder + "/")}
            if actual != expected:
                raise ValueError(f"Unexpected {name} {folder} files")


def metadata(root, fps, width, extra=()):
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    if (info["fps"] != fps or features["action"] != features["observation.state"]
            or len(features["action"]["names"]) != width):
        raise ValueError("Unexpected command/state contract")
    columns = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
               "dataset_from_index", "dataset_to_index", *extra]
    return pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet",
                         columns=columns).to_pylist()


def motion(rows):
    def gap(a, b):
        return math.fsum(abs(x-y) for x, y in zip(a, b, strict=True)) / len(a)
    actions = [r["action"] for r in rows]
    error = math.fsum(gap(r["action"], r["observation.state"]) for r in rows)
    change = math.fsum(gap(a, b) for a, b in zip(actions, actions[1:]))
    return error / len(rows), change / (len(rows)-1)


def samples(root, selected, fps, width):
    groups = defaultdict(dict)
    for episode in selected:
        key = (episode["data/chunk_index"], episode["data/file_index"])
        groups[key][episode["episode_index"]] = episode
    emitted = set()
    for (chunk, file), group in sorted(groups.items()):
        source = root / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        cols = ["episode_index", "index", "frame_index", "timestamp", "action", "observation.state"]
        rows = []
        for batch in pq.ParquetFile(source).iter_batches(batch_size=2048, columns=cols):
            for r in batch.to_pylist():
                i = r["episode_index"]
                if i not in group:
                    continue
                ep = group[i]
                if (i in emitted or r["frame_index"] != len(rows)
                        or r["index"] != ep["dataset_from_index"] + len(rows)
                        or not math.isclose(r["timestamp"], len(rows)/fps, abs_tol=1e-5)
                        or any(len(r[k]) != width or not all(map(math.isfinite, r[k]))
                               for k in ("action", "observation.state"))):
                    raise ValueError(f"Unexpected frame, clock or joint in episode {i}")
                rows.append(r)
                if len(rows) == ep["length"]:
                    if r["index"] + 1 != ep["dataset_to_index"]:
                        raise ValueError("Incorrect episode end")
                    emitted.add(i)
                    yield ep, rows
                    rows = []
        if rows or not set(group) <= emitted:
            raise ValueError("Incomplete episode")


def folding(root):
    groups = defaultdict(list)
    for ep in metadata(root, 20, 12, ["policy_type", "success_class", "success", "stats/action/count"]):
        if ep["tasks"] == [TASK] and ep["policy_type"] != "teleoperated":
            groups[ep["policy_type"]].append(ep)
    chosen = [ep for group in groups.values()
              for ep in sorted(group, key=lambda e: e["episode_index"])[6:10]]
    if len(groups) != 7 or len(chosen) != 28:
        raise ValueError("Incomplete policy groups")
    attempts = []
    for ep, rows in samples(root, chosen, 20, 12):
        label = ep["success_class"]
        if label not in ("successful", "suboptimal", "failure") or ep["success"] != int(label == "successful"):
            raise ValueError("Unexpected label")
        attempts.append(dict(id=ep["episode_index"], policy=ep["policy_type"], outcome=label,
                             frames=len(rows), stats_frames=ep["stats/action/count"][0],
                             gap=motion(rows)[0]))
    counts = Counter(a["outcome"] for a in attempts)

    def select(key):
        picked = sorted(attempts, key=lambda a: (a[key], a["id"]))[:7]
        hits = sum(a["outcome"] == "successful" for a in picked)
        return dict(ids=[a["id"] for a in picked], hits=hits,
                    recall=hits/counts["successful"] if counts["successful"] else None)

    return dict(attempts=attempts, outcomes=counts, review_budget=7,
                gap=select("gap"), shortest=select("frames"), random_hits=counts["successful"]/4)


def spans(labels):
    start = None
    for t, label in enumerate([*labels, None]):
        if label == "intv" and start is None:
            start = t
        if label != "intv" and start is not None:
            yield (start, t)
            start = None


def windows(i, rows, labels):
    """Use only the past for both scores. Require an observed full forecast interval."""
    if len(rows) != len(labels):
        raise ValueError("Unaligned provenance")
    starts = [t for t, _ in spans(labels)]
    for t in range(0, len(rows)-2*STEP+1, STEP):
        end = t + STEP
        if set(labels[t:end]) <= {"robot", "preintv"}:
            gap, change = motion(rows[t:end])
            yield dict(id=i, frame=t, gap=gap, change=change,
                       onsets=[s for s in starts if end <= s < end + STEP])


def screen(candidates, count):
    n = len(candidates)
    budget = math.ceil(n/5)
    eligible = sum(len(w["onsets"]) for w in candidates)
    positive = sum(bool(w["onsets"]) for w in candidates)

    def top(key):
        selected = sorted(candidates, key=lambda w: (-w[key], w["id"], w["frame"]))[:budget]
        hits = sum(bool(w["onsets"]) for w in selected)
        events = sum(len(w["onsets"]) for w in selected)
        return dict(hits=hits, false_alerts=budget-hits, onsets=events,
                    missed_eligible=eligible-events, missed_total=count-events,
                    selected=[[w["id"], w["frame"]] for w in selected])

    if not n:
        raise ValueError("No complete review windows")
    gap, change = top("gap"), top("change")
    random_hits = budget * positive / n
    baseline = max(change["hits"], random_hits)
    return dict(windows=n, positive_windows=positive, eligible_onsets=eligible,
                review_budget=budget, random_hits=random_hits, gap=gap, change=change,
                target_met=gap["hits"] > baseline and gap["hits"] >= 1.5 * baseline)


def rack(root):
    camera = "videos/observation.images.egocentric"
    meta = metadata(root, 40, 14, [f"{camera}/{key}" for key in
                                  ("chunk_index", "file_index", "from_timestamp", "to_timestamp")])
    selected = [ep for ep in meta if 36 <= ep["episode_index"] <= 65]
    if len(selected) != 30:
        raise ValueError("Missing policy episode")
    prov = pq.read_table(root / "meta/provenance.parquet", columns=["index", "episode_index", "provenance"])
    if len(prov) != meta[-1]["dataset_to_index"]:
        raise ValueError("Missing provenance")
    episodes, candidates = [], []
    for ep, rows in samples(root, selected, 40, 14):
        i = ep["episode_index"]
        labels = []
        for r, p in zip(rows, prov.slice(ep["dataset_from_index"], len(rows)).to_pylist(), strict=True):
            if (p["index"] != r["index"] or p["episode_index"] != i
                    or p["provenance"] not in {"robot", "preintv", "intv", "home"}):
                raise ValueError("Unexpected provenance")
            labels.append(p["provenance"])
        offset = ep[f"{camera}/from_timestamp"]
        if abs(ep[f"{camera}/to_timestamp"] - offset - len(rows)/40) > .001:
            raise ValueError("Unexpected camera duration")
        episodes.append(dict(id=i, frames=len(rows), interventions=list(spans(labels)),
                             video=dict(chunk=ep[f"{camera}/chunk_index"], file=ep[f"{camera}/file_index"],
                                        start_s=offset)))
        candidates.extend(windows(i, rows, labels))
    events = [s for ep in episodes for s in ep["interventions"]]
    result = screen(candidates, len(events))
    result.update(episodes=episodes, onsets=len(events), duration_s=sum(b-a for a,b in events)/40,
                  # Scores are rounded for display only, after ranking.
                  scores=[[w["id"], w["frame"], round(w["gap"], 7), round(w["change"], 7),
                           w["onsets"]] for w in candidates])
    return result


def evaluate(cache):
    inventory = {}
    for name in ("arm", "dual", "yam"):
        report = inspect_dataset(cache / name, verify_rows=name == "yam")
        episodes = report.pop("episodes")
        extra = sum(e["action_stats_count"]-e["length"] for e in episodes if e["stats_count_mismatch"])
        inventory[name] = dict(**report, excess_action_counts=extra)
    return dict(schema="bir.field.results.v1", manifest_sha256=PIN, inventory=inventory,
                folding=folding(cache / "dual"), rack=rack(cache / "yam"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".local/field"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs(args.cache, args.fetch)
    data = evaluate(args.cache)
    with args.output.open("x") as f:
        f.write(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
    print(args.output)
