"""Headless, paired robomimic evaluation for the Panda Lift and Can profiles."""

import hashlib
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np

KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")


@contextmanager
def _seeded(seed):
    """robosuite 1.5.1 uses global RNGs for robot noise and placement."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("expected an unsigned 32-bit integer seed")
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _observations(raw):
    obs = {}
    for key in KEYS:
        value = np.asarray(raw[key])
        if value.ndim != 1 or not value.size or not np.isfinite(value).all():
            raise ValueError(f"invalid observation {key}")
        obs[key] = value.copy()
    return obs


def _digest(sim, obs):
    # Include randomized object geometry as well as time, qpos and qvel.
    values = dict(state=sim.get_state().flatten(), geom_size=sim.model.geom_size,
                  body_mass=sim.model.body_mass, **obs)
    digest = hashlib.sha256()
    for key in sorted(values):
        array = np.asarray(values[key], dtype="<f8")
        digest.update(f"{key}:{array.shape}:".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


class PolicyEnv:
    def __init__(self, env):
        self._env = env

    def reset(self, seed: int):
        native = self._env.env
        with _seeded(seed):
            native.seed = seed
            native.rng = np.random.default_rng(seed)
            obs = _observations(self._env.reset())
        return obs, _digest(native.sim, obs)

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("expected a finite seven-dimensional Panda action")
        raw, _, _, info = self._env.step(action)
        # EnvRobosuite.step calls is_success() and stores its return value.
        return _observations(raw), bool(info["is_success"]["task"])

    def close(self):
        self._env.env.close()


def build_env(dataset_path: Path) -> PolicyEnv:
    from robomimic.utils import env_utils, file_utils, obs_utils

    metadata = file_utils.get_env_metadata_from_dataset(str(dataset_path))
    if (metadata["env_name"] not in {"Lift", "PickPlaceCan"}
            or metadata["env_version"] != "1.5.1" or metadata["type"] != 1
            or metadata["env_kwargs"]["robots"] != ["Panda"]):
        raise ValueError("expected robosuite 1.5.1 Panda Lift or PickPlaceCan")
    if obs_utils.OBS_KEYS_TO_MODALITIES is None:
        obs_utils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": list(KEYS), "rgb": []}})
    metadata["env_kwargs"]["hard_reset"] = True
    with _seeded(0):
        env = env_utils.create_env_from_metadata(
            metadata, render=False, render_offscreen=False, use_image_obs=False
        )
    return PolicyEnv(env)
