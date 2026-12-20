import copy
from pathlib import Path

import pytest

from scripts.policy_report import PLAN, paired_rows, read, sha, summarize
from scripts.policy_study import rollout


def matched():
    plan = read(PLAN)
    spec = plan["tasks"]["lift"]
    models = {}
    for arm in plan["arms"]:
        models[arm] = dict(initial_action="a" * 64, trials=[
            dict(reset=spec["reset_base"] + i, initial=f"{i:064x}", steps=500, success=False)
            for i in range(4)])
    return plan, spec, models


@pytest.mark.parametrize("problem", ["hash", "truncated", "missing", "duplicate", "init", "invalid"])
def test_reject_incomplete_pair(problem):
    plan, spec, models = matched()
    m = models["all"]
    if problem == "hash":
        m["trials"][0]["initial"] = "b" * 64
    if problem == "truncated":
        m["trials"][1]["steps"] = 499
    if problem == "missing":
        m["trials"].pop()
    if problem == "duplicate":
        m["trials"][1] = m["trials"][0]
    if problem == "init":
        m["initial_action"] = "c" * 64
    if problem == "invalid":
        m["trials"][1]["success"] = None
    with pytest.raises(ValueError):
        paired_rows(plan, spec, 0, models)


def test_directional_rule_requires_both_controls_and_three_seeds():
    plan, spec, models = matched()
    rows = paired_rows(plan, spec, 0, models)
    groups = []
    for i, seed in enumerate(plan["train_seeds"]):
        trials = copy.deepcopy(rows)
        for j, row in enumerate(trials):
            row["initial"] = f"{4*i+j:064x}"
            row["reset"] += 4 * i
            row["short"]["success"] = i < 3 and j == 0
        groups.append(dict(seed=seed, trials=trials))
    s = summarize(plan, groups)
    assert s["passed"] and s["short_vs"]["all"]["gains"] == 3
    groups[0]["trials"][1]["random"]["success"] = True
    s = summarize(plan, groups)
    assert s["short_vs"]["all"]["passed"] and not s["passed"]
    assert s["short_vs"]["random"] == dict(gains=3, losses=1, ties=12,
                                            seed_deltas=[0, 1, 1, 0], winning_seeds=2, passed=False)
    groups[3]["trials"][0]["initial"] = groups[0]["trials"][0]["initial"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(plan, groups)


def test_early_success_and_timeout():
    class Env:
        def reset(self, seed):
            return 0, str(seed)

        def step(self, action):
            return action, action == 3

        def act(self, obs):
            return obs + 1
    env = Env()
    assert rollout(env, env, 44, 2) == dict(reset=44, initial="44", steps=2, success=False)
    assert rollout(env, env, 44, 7) == dict(reset=44, initial="44", steps=3, success=True)


def test_published_results_recompute_from_pairs_and_frozen_settings():
    root = Path(__file__).resolve().parents[1]
    report = read(root / "reports/policy-results.json")
    plan = read(PLAN)
    assert report["settings"] == plan
    assert report["schema"] == "bir.policy-results.v1"
    assert set(report["tasks"]) == set(plan["tasks"]) == {"lift", "can"}
    count = 0
    for task, result in report["tasks"].items():
        run, spec = result["run"], plan["tasks"][task]
        assert run["plan"] == sha(PLAN) and run["source"] == spec["sha256"]
        for file, digest in run["scripts"].items():
            assert sha(root / "scripts" / file) == digest
        for i, group in enumerate(result["groups"]):
            assert len(group["trials"]) == plan["trials_per_seed"]
            for j, row in enumerate(group["trials"]):
                assert row["reset"] == spec["reset_base"] + 4 * i + j
                for arm in plan["arms"]:
                    trial = row[arm]
                    assert isinstance(trial["success"], bool)
                    assert 0 < trial["steps"] <= plan["horizon"]
                    assert trial["success"] or trial["steps"] == plan["horizon"]
                    count += 1
            for arm, model in group["training"].items():
                assert model["demos"] == (270 if arm == "all" else 135)
                assert sum(model["operator_groups"].values()) == model["demos"]
        assert summarize(plan, result["groups"]) == result["summary"]
    assert count == 96
    assert report["passed"] == all(r["summary"]["passed"] for r in report["tasks"].values())
