"""Replay the first All and Short pair on each task. Store measured positions."""
import argparse
import os
from pathlib import Path

import numpy as np

if __package__:
    from .policy_report import PLAN, ROOT, read, require, save, sha
    from .policy_env import KEYS, build_env
else:
    from policy_report import PLAN, ROOT, read, require, save, sha
    from policy_env import KEYS, build_env


def geometry(native, task):
    if task == "lift":
        # robosuite 1.5.1 Lift._check_success compares cube center to this Z.
        return dict(axis="x", threshold_mm=round(1000 * (native.model.mujoco_arena.table_offset[2] + .04)))
    i = native.object_id
    y = native.target_bin_placements[i, 1]
    half = native.bin_size[1] / 4
    return dict(axis="y", bin_y_mm=[round((y - half) * 1000), round((y + half) * 1000)],
                bin_floor_mm=round(native.bin2_pos[2] * 1000))


def positions(native, task):
    site = native.robots[0].eef_site_id[native.robots[0].arms[0]]
    body = (native.cube_body_id if task == "lift" else
            native.obj_body_id[native.objects[native.object_id].name])
    points = np.concatenate((native.sim.data.site_xpos[site], native.sim.data.body_xpos[body]))
    require(np.isfinite(points).all(), "Invalid simulation positions")
    return np.rint(1000 * points).astype(int).tolist()


def replay(task, path, folder, factory):
    plan = read(PLAN)
    run = read(folder / "run.json")
    require(run["task"] == task and run["plan"] == sha(PLAN) and
            sha(path) == run["source"] == plan["tasks"][task]["sha256"], "Mismatched inputs")
    for script in ("policy_env.py", "policy_bc.py"):
        require(run["scripts"][script] == sha(ROOT / "scripts" / script), "Changed inference code")
    env = build_env(path)
    native = env._env.env
    seed = plan["train_seeds"][0]
    reset = plan["tasks"][task]["reset_base"]
    result = dict(seed=seed, reset=reset, hz=native.control_freq, traces={})
    try:
        for arm in ("all", "short"):
            key = f"{seed}-{arm}"
            m = read(folder / f"{key}.json")
            trace = m["trials"][0]
            checkpoint = folder / f"{key}.pt"
            require(sha(checkpoint) == m["checkpoint"] and trace["reset"] == reset and
                    m["arm"] == arm and m["seed"] == seed, "Mismatched checkpoint or trial")
            shapes = {k: tuple(m["config"]["obs_shapes"][k]) for k in KEYS}
            actor = factory(shapes, 7, 0).load(checkpoint)
            obs, start = env.reset(reset)
            require(start == trace["initial"] == result.setdefault("initial", start), "Different initial state")
            scene = geometry(native, task)
            require(result.setdefault("scene", scene) == scene, "Different geometry")
            samples = [positions(native, task)]
            for i in range(1, plan["horizon"] + 1):
                obs, success = env.step(actor.act(obs))
                samples.append(positions(native, task))
                if success:
                    break
            require((i, success) == (trace["steps"], trace["success"]), "Outcome did not reproduce")
            result["traces"][arm] = dict(success=success, steps=i, xyz_mm=samples)
    finally:
        env.close()
    return result


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    if __package__:
        from .policy_bc import make_policy
    else:
        from policy_bc import make_policy
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {name: replay(name, args.data / f"{name}.hdf5", args.runs / f"run-{name}", make_policy)
              for name in read(PLAN)["tasks"]}
    save(args.out, dict(schema="bir.policy-replay.v1", columns=["hand_x", "hand_y", "hand_z",
                       "object_x", "object_y", "object_z"], tasks=result))
