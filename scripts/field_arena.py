"""Reproduce the frozen RoboArena comparison from metadata only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "manifests/field-arena.json"
PLAN_SHA256 = "550829b83bb49c5baba5fabc8bd064ca710b4a131cf2677230b4b50c48bdc864"
MAX_BYTES = 16384


def read_plan(path=PLAN):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PLAN_SHA256:
        raise ValueError("Frozen RoboArena manifest changed")
    return json.loads(raw)


def load_metadata(cache, url, name, digest, fetch):
    """Only parse pinned bytes. Never return evaluator details in diagnostics."""
    path = cache / name
    if path.exists():
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    elif fetch:
        raw = subprocess.run(
            ["curl", "-q", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
             "--max-time", "30", "--max-filesize", str(MAX_BYTES), url],
            stdout=subprocess.PIPE, check=True,
        ).stdout
    else:
        raise FileNotFoundError(f"Missing {name}. Populate the private cache with --fetch.")
    if len(raw) > MAX_BYTES or sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected size or digest for {name}")
    if not path.exists():
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return yaml.safe_load(raw)


def clean_pair(item, data, index):
    """Allow only session ID, released policy names and outcome fields."""
    policies = data["policies"]
    if item["status"] == "skip_non_pair":
        if len(policies) == 2:
            raise ValueError("A two-attempt session was skipped")
        return None
    if item["status"] != "paired" or set(policies) != {"A", "B"}:
        raise ValueError("Expected two attempts A and B")
    preference = data["preference"]
    if preference.lower() == "tie":
        preference = "tie"
    if preference not in {"A", "B", "tie"} or not data["language_instruction"].strip():
        raise ValueError("Invalid preference or empty task")
    row = {"session_id": item["session_id"], "preference": preference}
    for key in ("A", "B"):
        record = policies[key]
        name = record["policy_name"]
        binary = record["binary_success"]
        partial = record["partial_success"]
        if name not in index or type(binary) is not int or binary not in (0, 1):
            raise ValueError("Invalid policy or binary label")
        if type(partial) not in (float, int) or not 0 <= partial <= 1:
            raise ValueError("Invalid partial success")
        row[key] = dict(policy=name, binary=binary, partial=partial)
    if row["A"]["policy"] == row["B"]["policy"]:
        raise ValueError("Policies must be distinct")
    return row


def summarize(rows):
    preferences = dict(A=0, B=0, tie=0)
    binary = dict(both=0, one=0, neither=0)
    partial = dict(agree=0, conflict=0, tied_scores=0, tied_preference=0)
    decisive = 0
    results = defaultdict(lambda: dict(attempts=0, wins=0, losses=0, ties=0, successes=0, total=0.0))
    pairs = defaultdict(lambda: dict(sessions=0, a_wins=0, b_wins=0, ties=0))
    for row in rows:
        a, b, pref = row["A"], row["B"], row["preference"]
        preferences[pref] += 1
        binary[("neither", "one", "both")[a["binary"] + b["binary"]]] += 1
        decisive += int(a["binary"] == b["binary"] and pref != "tie")
        if pref == "tie":
            partial["tied_preference"] += 1
        elif a["partial"] == b["partial"]:
            partial["tied_scores"] += 1
        else:
            higher = "A" if a["partial"] > b["partial"] else "B"
            partial["agree" if higher == pref else "conflict"] += 1

        # Session letters vary. Orient each matchup by policy name before counting.
        key = tuple(sorted((a["policy"], b["policy"])))
        pair = pairs[key]
        pair["sessions"] += 1
        if pref == "tie":
            pair["ties"] += 1
        else:
            pair["a_wins" if row[pref]["policy"] == key[0] else "b_wins"] += 1
        for label in ("A", "B"):
            count = results[row[label]["policy"]]
            count["attempts"] += 1
            count["successes"] += row[label]["binary"]
            count["total"] += row[label]["partial"]
            count["ties" if pref == "tie" else "wins" if pref == label else "losses"] += 1

    policies = []
    for name, counts in sorted(results.items()):
        mean = counts.pop("total") / counts["attempts"]
        policies.append(dict(policy=name, mean_partial=round(mean, 6), **counts))
    return dict(
        sessions=len(rows), attempts=2 * len(rows), rows=rows,
        preference_counts=preferences, binary_counts=binary, binary_tied_decisive=decisive,
        partial_vs_preference=partial, policies=policies,
        comparisons=[dict(policy_a=a, policy_b=b, **counts)
                     for (a, b), counts in sorted(pairs.items())],
    )


def evaluate(cache, fetch=False):
    plan = read_plan()
    base = f"https://huggingface.co/datasets/{plan['dataset']}/resolve/{plan['revision']}"
    index = load_metadata(cache, base + "/global_metadata.yaml", "global_metadata.yaml",
                          plan["global_sha256"], fetch)["policy_index"]
    rows = []
    for item in plan["prefix"]:
        sid = item["session_id"]
        data = load_metadata(cache, f"{base}/evaluation_sessions/{sid}/metadata.yaml",
                             sid + ".yaml", item["sha256"], fetch)
        pair = clean_pair(item, data, index)
        if pair is not None:
            rows.append(pair)
    if 2 * len(rows) != plan["attempts"]:
        raise ValueError("Incomplete evaluation")
    return dict(schema="bir.field.arena.v1", dataset=plan["dataset"], revision=plan["revision"],
                manifest_sha256=PLAN_SHA256, skipped=len(plan["prefix"]) - len(rows),
                **summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".local/field-arena")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned metadata only")
    parser.add_argument("--output", type=Path, required=True, help="New file for public results")
    args = parser.parse_args()
    report = evaluate(args.cache, args.fetch)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
