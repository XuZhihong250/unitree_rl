"""Checkpoint boundary between the trained gait and the V3 terrain planner."""

import torch
from torch import nn

from .stages import V4_STAGES, V4_TASK


LOW_TASK = "unitree-h1-stairs-v3-low"
RESIDUAL_TASK = "unitree-h1-stairs-v3.1-residual"
HIGH_TASK = "unitree-h1-stairs-v3-high"
LOW_DIM = HIGH_DIM = 165
LOW_ACTIONS, HIGH_ACTIONS = 19, 5
HIDDEN_DIMS = (512, 256, 128)
RESIDUAL_SCALE = 0.20
_V21_TASK = "unitree-h1-stairs-v2.1"
_V21_DIM = 152


def stage_task(stage):
    if stage in V4_STAGES:
        return V4_TASK
    if stage in ("balance", "walk", "terrain"):
        return LOW_TASK
    if stage == "residual":
        return RESIDUAL_TASK
    if stage in ("stairs", "full"):
        return HIGH_TASK
    raise ValueError(f"Unknown V3 stage: {stage!r}")


def make_actor(task):
    """Match the RSL-RL ActorCritic actor, including the numbered layer names."""
    if task in (LOW_TASK, RESIDUAL_TASK):
        inputs, outputs = LOW_DIM, LOW_ACTIONS
    elif task == HIGH_TASK:
        inputs, outputs = HIGH_DIM, HIGH_ACTIONS
    else:
        raise ValueError(f"Unknown V3 task: {task!r}")
    layers = []
    for width in HIDDEN_DIMS:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


def _low_state(checkpoint, *, allow_v21=False, allow_residual=False):
    infos = checkpoint.get("infos") or {}
    task = infos.get("task")
    if allow_v21 and task == _V21_TASK:
        inputs = _V21_DIM
    elif task == LOW_TASK and stage_task(infos.get("stage")) == LOW_TASK:
        inputs = LOW_DIM
    elif allow_residual and task == RESIDUAL_TASK and infos.get("stage") == "residual":
        inputs = LOW_DIM
    else:
        raise ValueError(f"Expected a V3 low-level policy, received {task!r}.")

    model = checkpoint.get("model_state_dict")
    if not isinstance(model, dict):
        raise ValueError("Missing low-level model_state_dict.")
    state = {k.removeprefix("actor."): v for k, v in model.items()
             if k.startswith("actor.")}
    # Validate all tensors before writing any of them into a running policy.
    widths = (inputs, *HIDDEN_DIMS, LOW_ACTIONS)
    expected = {}
    for i, (src, dst) in enumerate(zip(widths, widths[1:])):
        expected[f"{2*i}.weight"] = (dst, src)
        expected[f"{2*i}.bias"] = (dst,)
    if state.keys() != expected.keys():
        raise ValueError("Low-level actor has missing or unexpected layers.")
    for name, shape in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"Expected low-level actor.{name} shape {shape}.")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"Invalid weights in low-level actor.{name}.")
    return state


def init_low(actor, checkpoint):
    """Warm start the actor only. A new critic and optimizer learn the new task."""
    state = _low_state(checkpoint, allow_v21=True)
    if state["0.weight"].shape[1] == _V21_DIM:
        # The original features keep their exact positions. Start with no influence
        # from the appended command and support information.
        state["0.weight"] = nn.functional.pad(state["0.weight"], (0, LOW_DIM - _V21_DIM))
    actor.load_state_dict(state, strict=True)


def _require_walk(checkpoint):
    infos = checkpoint.get("infos") if isinstance(checkpoint, dict) else None
    if not isinstance(infos, dict) or infos.get("task") != LOW_TASK or infos.get("stage") != "walk":
        raise ValueError("A V3.1 residual policy requires a V3 walk checkpoint.")
    return checkpoint


def pack_walk(checkpoint):
    """Only a walk actor can serve as the reference for a new residual policy."""
    return pack_low(_require_walk(checkpoint))


def pack_low(checkpoint):
    """Store an independent CPU snapshot inside the planner for standalone replay."""
    state = _low_state(checkpoint, allow_residual=True)
    source = checkpoint["infos"]
    infos = {"task": source["task"], "stage": source["stage"]}
    if infos["task"] == RESIDUAL_TASK:
        infos["walk"] = pack_walk(source.get("walk"))
    return {
        "infos": infos,
        "iter": int(checkpoint["iter"]),
        "model_state_dict": {f"actor.{k}": v.detach().to("cpu", copy=True) for k, v in state.items()},
    }


def combine_actions(base, residual):
    """Apply bounded corrections in normalized motor action units before filtering."""
    correction = RESIDUAL_SCALE * residual.clamp(-3., 3.).tanh()
    return (base.clamp(-2., 2.) + correction).clamp(-2., 2.)


class _ResidualMotor(nn.Module):
    def __init__(self, walk, residual):
        super().__init__()
        self.walk = walk
        self.residual = residual

    def forward(self, obs):
        return combine_actions(self.walk(obs), self.residual(obs))


def frozen_actor(checkpoint, device):
    """Restore the complete motor, including the reference for a residual policy."""
    state = _low_state(checkpoint, allow_residual=True)
    infos = checkpoint["infos"]
    # Loading a frozen controller must not consume the planner's random seed.
    with torch.random.fork_rng(devices=[]):
        actor = make_actor(infos["task"])
    actor.load_state_dict(state, strict=True)
    if infos["task"] == RESIDUAL_TASK:
        walk = frozen_actor(_require_walk(infos.get("walk")), "cpu")
        actor = _ResidualMotor(walk, actor)
    return actor.to(device).requires_grad_(False).eval()
