"""Regression checks for the headless evaluation adapter without MuJoCo."""

import random
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.policy_env import KEYS, PolicyEnv, _digest, _seeded


def test_seeded_restores_caller_rng_even_on_error():
    py_before = random.getstate()
    np_before = np.random.get_state()
    with pytest.raises(RuntimeError):
        with _seeded(42):
            first = random.random(), np.random.random()
            raise RuntimeError
    with _seeded(42):
        assert first == (random.random(), np.random.random())
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_before[0] == np_after[0] and np_before[2:] == np_after[2:]
    np.testing.assert_array_equal(np_before[1], np_after[1])
    with pytest.raises(ValueError):
        with _seeded(-1):
            pass


def test_digest_covers_state_geometry_and_observations():
    model = SimpleNamespace(geom_size=np.ones((1, 3)), body_mass=np.ones(1))
    state = np.arange(5.)
    sim = SimpleNamespace(model=model, get_state=lambda: state)
    obs = {key: np.ones(3) for key in KEYS}
    actual = _digest(sim, obs)
    assert actual == _digest(sim, dict(reversed(list(obs.items()))))
    for array in (state, model.geom_size, model.body_mass, *obs.values()):
        array.flat[0] += 1
        assert actual != _digest(sim, obs)
        array.flat[0] -= 1


def test_step_uses_native_task_success_and_keeps_only_policy_inputs():
    raw = {key: np.ones(3) for key in KEYS}
    raw["unused"] = np.zeros(1)
    env = PolicyEnv(SimpleNamespace(step=lambda a: (raw, 1.0, True, {"is_success": {"task": False}})))
    obs, success = env.step(np.zeros(7))
    assert tuple(obs) == KEYS and success is False
    raw["object"][0] = float("nan")
    assert obs["object"][0] == 1
    with pytest.raises(ValueError, match="invalid observation object"):
        env.step(np.zeros(7))
    for action in (np.zeros(6), np.full(7, np.inf)):
        with pytest.raises(ValueError, match="Panda action"):
            env.step(action)
