"""Validate all paired checkpoints and outcomes before reporting a comparison."""
import argparse
import json
import math
import re
from pathlib import Path

import h5py

if __package__:
    from .policy_study import PLAN, ROOT, digest, save, select, sha
else:
    from policy_study import PLAN, ROOT, digest, save, select, sha


def require(check, reason):
    if not check:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_rows(plan, spec, index, models):
    n = plan["trials_per_seed"]
    base = spec["reset_base"] + index * n
    require(set(models) == set(plan["arms"]), "Missing training condition")
    rows = [{"reset": base + i} for i in range(n)]
    init = models["all"]["initial_action"]
    for arm, model in models.items():
        require(model["initial_action"] == init and len(model["trials"]) == n, "Unmatched model or trial count")
        for row, trial in zip(rows, model["trials"], strict=True):
            require(trial["reset"] == row["reset"] and trial["initial"] ==
                    row.setdefault("initial", trial["initial"]) and
                    re.fullmatch("[0-9a-f]{64}", trial["initial"]), "Mismatched start")
            steps, success = trial["steps"], trial["success"]
            require(type(steps) is int and 1 <= steps <= plan["horizon"] and type(success) is bool
                    and (success or steps == plan["horizon"]), "Invalid outcome or incomplete trial")
            row[arm] = dict(steps=steps, success=success)
    return rows


def summarize(plan, groups):
    require([g["seed"] for g in groups] == plan["train_seeds"], "Wrong seed groups")
    rows = [row for g in groups for row in g["trials"]]
    require(len({row["initial"] for row in rows}) == len(rows), "Duplicate simulator start")
    totals = {arm: sum(row[arm]["success"] for row in rows) for arm in plan["arms"]}
    comparisons = {}
    for base in ("all", "random"):
        def change(row):
            return row["short"]["success"] - row[base]["success"]
        deltas = [sum(map(change, group["trials"])) for group in groups]
        wins = sum(delta > 0 for delta in deltas)
        trials = list(map(change, rows))
        comparisons[base] = dict(gains=trials.count(1), losses=trials.count(-1), ties=trials.count(0),
                                 seed_deltas=deltas, winning_seeds=wins,
                                 passed=totals["short"] > totals[base] and wins >= plan["minimum_winning_seeds"])
    return dict(starts=len(rows), successes=totals, short_vs=comparisons,
                passed=all(c["passed"] for c in comparisons.values()))


def task_report(plan, task, path, directory):
    spec = plan["tasks"][task]
    run = read(directory / "run.json")
    require(run["task"] == task and run["plan"] == sha(PLAN) and
            run["source"] == sha(path) == spec["sha256"], "Mismatched plan, task or dataset")
    expected = ("policy_study.py", "policy_env.py", "policy_bc.py", "policy_select.py")
    require(run["scripts"] == {n: sha(ROOT / "scripts" / n) for n in expected}, "Runner changed")
    with h5py.File(path) as f:
        tiers = {k: set(f[f"mask/{k}_train"].asstr()[:]) for k in ("better", "okay", "worse")}
    groups, config = [], None
    for i, seed in enumerate(plan["train_seeds"]):
        selection = select(path, task, seed)
        counts = {r["demo"]: r["steps"] for r in selection["rows"]}
        models, training = {}, {}
        for arm in plan["arms"]:
            key = f"{seed}-{arm}"
            m = models[arm] = read(directory / f"{key}.json")
            names = selection[arm]
            require((m["arm"], m["seed"], m["members"], m["demos"], m["transitions"]) ==
                    (arm, seed, digest(names), len(names), sum(counts[d] for d in names)),
                    f"Incorrect training membership for {key}")
            require(sha(directory / f"{key}.pt") == m["checkpoint"], "Checkpoint changed")
            settings = dict(m["config"])
            require(settings.pop("seed") == seed and (config is None or settings == config)
                    and math.isfinite(m["last_batch_loss"]), "Different training settings or invalid loss")
            config = settings
            training[arm] = {k: m[k] for k in ("members", "demos", "transitions", "checkpoint",
                                                "train_seconds", "evaluation_seconds", "last_batch_loss")}
            training[arm]["operator_groups"] = {k: len(ids.intersection(names)) for k, ids in tiers.items()}
        groups.append(dict(seed=seed, initial_action=models["all"]["initial_action"],
                           training=training, trials=paired_rows(plan, spec, i, models)))
    return dict(run=run, config=config, groups=groups, summary=summarize(plan, groups))


def report(data, runs):
    plan = read(PLAN)
    tasks = {task: task_report(plan, task, data / f"{task}.hdf5", runs / f"run-{task}")
             for task in plan["tasks"]}
    require(tasks["lift"]["run"]["versions"] == tasks["can"]["run"]["versions"], "Runtime mismatch")
    return dict(schema="bir.policy-results.v1", settings=plan, tasks=tasks,
                passed=all(v["summary"]["passed"] for v in tasks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.data, args.runs)
    save(args.out, result)
    print(json.dumps({k: v["summary"] for k, v in result["tasks"].items()}, indent=2))
