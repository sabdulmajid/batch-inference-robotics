"""State-only robomimic behavior cloning on CPU, with inference checkpoints.

The caller controls sampling and the number of optimizer steps. Each update
uses a batch of single transitions, without temporal history or normalization.
"""
from collections import OrderedDict
import importlib.metadata
import math
from pathlib import Path

import numpy as np
import torch

from robomimic.algo import algo_factory
from robomimic.config import config_factory
from robomimic.utils import obs_utils


def make_policy(obs_shapes: dict[str, tuple], action_dim: int, seed: int):
    """Create the same initialized actor across data selections for a seed."""
    if importlib.metadata.version("robomimic") != "0.5.0":
        raise RuntimeError("Install the pinned robomimic 0.5.0 CPU environment")
    shapes = OrderedDict((k, tuple(shape)) for k, shape in obs_shapes.items())
    if not shapes or any(len(shape) != 1 or shape[0] < 1 for shape in shapes.values()) or action_dim < 1:
        raise ValueError("Expected nonempty vector observations and actions")

    cfg = config_factory("bc")
    cfg.train.cuda = False
    cfg.train.seed = seed
    cfg.train.seq_length = cfg.train.frame_stack = 1
    cfg.train.hdf5_normalize_obs = False
    cfg.observation.modalities.obs.low_dim = list(shapes)
    cfg.observation.modalities.obs.rgb = []
    cfg.algo.actor_layer_dims = (256, 256)
    cfg.algo.optim_params.policy.optimizer_type = "adam"
    cfg.algo.optim_params.policy.learning_rate.initial = 0.001
    cfg.algo.loss.l2_weight = 1.0
    cfg.algo.loss.l1_weight = cfg.algo.loss.cos_weight = 0.0
    cfg.lock()
    obs_utils.initialize_obs_utils_with_config(cfg)
    # Preserve the caller's RNG stream for sampling and simulator resets.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = algo_factory("bc", cfg, shapes, action_dim, torch.device("cpu"))
    return _Policy(model, seed)


def _tensor(x, shape):
    if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite float32 array of shape {shape}")
    return torch.from_numpy(x)


class _Policy:
    def __init__(self, model, seed):
        self.model = model
        self.seed = seed
        self.inference_only = False

    def config(self):
        """Record feature order explicitly, even when JSON keys are sorted."""
        model = self.model
        return dict(algorithm="robomimic.BC", robomimic="0.5.0", device="cpu", seed=int(self.seed),
                    obs_keys=list(model.obs_shapes), obs_shapes={k: list(v) for k, v in model.obs_shapes.items()},
                    action_dim=model.ac_dim, hidden=list(model.algo_config.actor_layer_dims),
                    activation="ReLU", output="tanh", normalization=None, frame_stack=1,
                    optimizer="Adam", learning_rate=model.algo_config.optim_params.policy.learning_rate.initial,
                    loss="MSE")

    def update(self, obs, actions):
        if self.inference_only:
            raise RuntimeError("Loaded checkpoints contain inference weights only")
        if actions.ndim != 2 or len(actions) == 0 or obs.keys() != self.model.obs_shapes.keys():
            raise ValueError("Expected a nonempty batch and the configured observations")
        self.model.set_train()
        # robomimic expects a sequence axis. Its BC adapter selects timestep zero.
        batch = self.model.process_batch_for_training({
            "actions": _tensor(actions, (len(actions), self.model.ac_dim)).unsqueeze(1),
            "obs": {k: _tensor(obs[k], (len(actions), *s)).unsqueeze(1)
                    for k, s in self.model.obs_shapes.items()},
        })
        info = self.model.train_on_batch(batch, epoch=1)
        loss = float(info["losses"]["action_loss"])
        if not math.isfinite(loss):
            raise ValueError("Nonfinite BC loss")
        return loss

    @torch.inference_mode()
    def act(self, obs):
        if self.model.nets.training:
            self.model.set_eval()
        features = {k: _tensor(np.asarray(obs[k], dtype=np.float32), s).unsqueeze(0)
                    for k, s in self.model.obs_shapes.items()}
        action = self.model.get_action(obs_dict=features)[0].numpy().copy()
        if action.shape != (self.model.ac_dim,) or not np.isfinite(action).all():
            raise ValueError("Invalid policy action")
        return action

    def save(self, path: Path):
        with Path(path).open("xb") as stream:
            torch.save({"config": self.config(), "nets": self.model.nets.state_dict()}, stream)

    def load(self, path: Path):
        """Restore a trusted local checkpoint for inference only."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = state["config"]
        if config != dict(self.config(), seed=config["seed"]):
            raise ValueError("Checkpoint does not match the policy or observation order")
        self.model.nets.load_state_dict(state["nets"], strict=True)
        self.model.set_eval()
        self.seed = config["seed"]
        self.inference_only = True
        return self
