"""Optional CPU tests. No simulator, remote data, or GPU is required."""
import json

import numpy as np
import pytest


SHAPES = {"object": (10,), "robot0_eef_pos": (3,)}


@pytest.fixture(scope="module")
def factory():
    torch = pytest.importorskip("torch")
    pytest.importorskip("robomimic")
    from scripts.policy_bc import make_policy

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield make_policy
    finally:
        torch.set_num_threads(previous)


def test_cpu_bc_update_and_inference_checkpoint(factory, tmp_path):
    rng = np.random.default_rng(11)
    states = {k: rng.normal(size=(4, *s)).astype("f4") for k, s in SHAPES.items()}
    actions = rng.uniform(-1, 1, size=(4, 7)).astype("f4")
    samples = [{k: v[i] for k, v in states.items()} for i in range(4)]
    policy = factory(SHAPES, 7, 3)
    before = np.stack([policy.act(x) for x in samples])
    twin = factory(SHAPES, 7, 3)
    np.testing.assert_array_equal(before[0], twin.act(samples[0]))
    assert policy.update(states, actions) == pytest.approx(np.mean((actions - before) ** 2))
    after = policy.act(samples[0])
    assert not np.array_equal(before[0], after)
    path = tmp_path / "policy.pt"
    policy.save(path)
    with pytest.raises(FileExistsError):
        policy.save(path)
    check = factory(SHAPES, 7, 99).load(path)
    np.testing.assert_array_equal(check.act(samples[0]), after)
    assert json.loads(json.dumps(check.config())) == policy.config()
    with pytest.raises(RuntimeError, match="inference"):
        check.update(states, actions)
    # The actor input width is unchanged. Swapping features would corrupt actions.
    with pytest.raises(ValueError, match="observation order"):
        factory(dict(reversed(list(SHAPES.items()))), 7, 3).load(path)


def test_cpu_bc_rejects_malformed_transitions(factory):
    policy = factory(SHAPES, 7, 1)
    states = {k: np.zeros((4, *s), dtype="f4") for k, s in SHAPES.items()}
    with pytest.raises(ValueError, match="shape"):
        policy.update(states, np.zeros((3, 7), dtype="f4"))
    with pytest.raises(ValueError, match="finite"):
        policy.update(states, np.full((4, 7), np.nan, dtype="f4"))
    with pytest.raises(ValueError, match="observations"):
        policy.update({}, np.zeros((4, 7), dtype="f4"))
