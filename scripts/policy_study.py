"""Train and evaluate one task of the frozen robomimic selection experiment."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .policy_env import KEYS, build_env
    from .policy_select import select
else:
    from policy_env import KEYS, build_env
    from policy_select import select

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/rl/policy-study.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_train(path, train, task):
    widths = dict(zip(KEYS, [3, 4, 2, 10 if task == "lift" else 14], strict=True))
    demos = {}
    with h5py.File(path) as f:
        for name in train:
            group = f["data"][name]
            a = np.asarray(group["actions"], dtype=np.float32)
            obs = {k: np.asarray(group["obs"][k], dtype=np.float32) for k in KEYS}
            if (a.shape != (len(a), 7) or not len(a) or not np.isfinite(a).all()
                    or np.abs(a).max() > 1 or any(v.shape != (len(a), widths[k])
                    or not np.isfinite(v).all() for k, v in obs.items())):
                raise ValueError(f"Invalid training transition in {name}")
            demos[name] = (obs, a)
    return demos


def rollout(env, policy, seed, horizon):
    obs, initial = env.reset(seed)
    for step in range(1, horizon + 1):
        obs, success = env.step(policy.act(obs))
        if success:
            break
    return dict(reset=seed, initial=initial, steps=step, success=success)


def fit(factory, plan, demos, members, seed, checkpoint):
    obs = {k: np.concatenate([demos[n][0][k] for n in members]) for k in KEYS}
    actions = np.concatenate([demos[n][1] for n in members])
    shapes = {k: v.shape[1:] for k, v in obs.items()}
    probe = {k: v[0] for k, v in next(iter(demos.values()))[0].items()}
    policy = factory(shapes, actions.shape[1], seed)
    init = digest(policy.act(probe).tolist())
    rng = np.random.default_rng(seed + plan["sampler_offset"])
    started = time.perf_counter()
    for _ in range(plan["updates"]):
        ids = rng.integers(len(actions), size=plan["batch_size"])
        loss = policy.update({k: v[ids] for k, v in obs.items()}, actions[ids])
    elapsed = time.perf_counter() - started
    prediction = policy.act(probe)
    policy.save(checkpoint)
    fresh = factory(shapes, actions.shape[1], 0).load(checkpoint)
    np.testing.assert_array_equal(prediction, fresh.act(probe))
    return fresh, dict(members=digest(members), demos=len(members), transitions=len(actions),
                       initial_action=init, checkpoint=sha(checkpoint), config=fresh.config(),
                       train_seconds=round(elapsed, 3), last_batch_loss=loss)


def run(path, task, out):
    plan = json.loads(PLAN.read_text())
    spec = plan["tasks"][task]
    if sha(path) != spec["sha256"]:
        raise ValueError("Dataset SHA-256 differs from the pinned multi-human file")
    out.mkdir(parents=True, exist_ok=False)
    import torch
    if __package__:
        from .policy_bc import make_policy
    else:
        from policy_bc import make_policy
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "robomimic", "robosuite", "mujoco", "numpy", "h5py")}
    versions.update(python=platform.python_version(), machine=platform.machine(), os=platform.system())
    scripts = {name: sha(ROOT / "scripts" / name) for name in
               ("policy_study.py", "policy_env.py", "policy_bc.py", "policy_select.py")}
    save(out / "run.json", dict(task=task, plan=sha(PLAN), source=spec["sha256"],
                                scripts=scripts, versions=versions))
    selections = [select(path, task, s) for s in plan["train_seeds"]]
    for selection in selections:
        if (selection["all"] != selections[0]["all"] or selection["short"] != selections[0]["short"]
                or [len(selection[a]) for a in plan["arms"]] != [270, 135, 135]):
            raise ValueError("Inconsistent training masks")
    demos = load_train(path, selections[0]["all"], task)
    env = build_env(path)
    try:
        for i, seed in enumerate(plan["train_seeds"]):
            n = plan["trials_per_seed"]
            base = spec["reset_base"] + n * i
            pairs = None
            for arm in plan["arms"]:
                key = f"{seed}-{arm}"
                print(f"Training {task} {key}", flush=True)
                actor, stats = fit(make_policy, plan, demos, selections[i][arm], seed, out / f"{key}.pt")
                start = time.perf_counter()
                trials = [rollout(env, actor, r, plan["horizon"]) for r in range(base, base + n)]
                elapsed = round(time.perf_counter() - start, 3)
                save(out / f"{key}.json", dict(arm=arm, seed=seed, trials=trials,
                                              evaluation_seconds=elapsed, **stats))
                pairing = (stats["initial_action"], [r["initial"] for r in trials])
                if pairs is not None and pairs != pairing:
                    raise ValueError(f"Unpaired starts for {task} {key}")
                pairs = pairing
    finally:
        env.close()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=("lift", "can"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.task, args.out)
