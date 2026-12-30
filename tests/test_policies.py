"""V3 controller loading, migration and independence from the training run."""

import io

import pytest
import torch
from torch import nn

from stairs.policies import (
    HIGH_DIM, HIGH_TASK, LOW_DIM, LOW_TASK, RESIDUAL_TASK, combine_actions, frozen_actor,
    init_low, make_actor, pack_low, pack_walk, stage_task,
)


def _checkpoint(actor, task=LOW_TASK):
    state = {f"actor.{key}": v for key, v in actor.state_dict().items()}
    state.update({"critic.0.weight": torch.ones(3), "log_std": torch.ones(19)})
    return {
        "infos": {"task": task, "stage": "walk", "curriculum": {"level": torch.zeros(2)}},
        "iter": 3119,
        "model_state_dict": state,
        "optimizer_state_dict": {"lr": 0.001},
    }


def test_task_boundaries_and_shapes():
    assert all(stage_task(s) == LOW_TASK for s in ("balance", "walk", "terrain"))
    assert stage_task("residual") == RESIDUAL_TASK
    assert all(stage_task(s) == HIGH_TASK for s in ("stairs", "full"))
    with pytest.raises(ValueError):
        stage_task("unknown")
    assert make_actor(LOW_TASK)(torch.randn(3, LOW_DIM)).shape == (3, 19)
    assert make_actor(RESIDUAL_TASK)(torch.randn(3, LOW_DIM)).shape == (3, 19)
    assert make_actor(HIGH_TASK)(torch.randn(3, HIGH_DIM)).shape == (3, 5)


def test_v21_warm_start_preserves_actions_and_allows_new_inputs_to_learn():
    source = make_actor(LOW_TASK)
    source[0] = nn.Linear(152, 512)
    checkpoint = _checkpoint(source, "unitree-h1-stairs-v2.1")
    checkpoint["infos"].pop("stage")
    fresh = make_actor(LOW_TASK)
    init_low(fresh, checkpoint)
    obs = torch.randn(7, LOW_DIM)
    actions = fresh(obs)
    torch.testing.assert_close(actions, source(obs[:, :152]))
    assert torch.count_nonzero(fresh[0].weight[:, 152:]) == 0
    assert checkpoint["model_state_dict"]["actor.0.weight"].shape == (512, 152)
    actions.sum().backward()
    assert torch.count_nonzero(fresh[0].weight.grad[:, 152:]) > 0


def test_embedded_actor_is_self_contained_frozen_and_can_initialize_another_low_policy():
    source = make_actor(LOW_TASK)
    obs = torch.randn(3, LOW_DIM)
    expected = source(obs).detach()
    packed = pack_low(_checkpoint(source))
    assert set(packed) == {"infos", "iter", "model_state_dict"}
    assert packed["infos"] == {"task": LOW_TASK, "stage": "walk"}
    assert packed["iter"] == 3119
    assert set(packed["model_state_dict"]) == {"actor." + key for key in source.state_dict()}
    with torch.no_grad():
        source[-1].bias.add_(1.0)
    buffer = io.BytesIO()
    torch.save({"infos": {"task": HIGH_TASK, "stage": "stairs", "low": packed}}, buffer)
    buffer.seek(0)
    embedded = torch.load(buffer, weights_only=True)["infos"]["low"]
    state = torch.random.get_rng_state()
    frozen = frozen_actor(embedded, "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    torch.testing.assert_close(frozen(obs), expected)
    trainable = make_actor(LOW_TASK)
    init_low(trainable, embedded)
    torch.testing.assert_close(trainable(obs), expected)
    assert all(p.requires_grad for p in trainable.parameters())


@pytest.mark.parametrize("task", ["unitree-h1-stairs-v1", "unitree-h1-stairs-v2", HIGH_TASK])
def test_wrong_version_or_layer_rejected_even_if_dimensions_match(task):
    actor = make_actor(LOW_TASK)
    checkpoint = _checkpoint(actor, task)
    with pytest.raises(ValueError):
        init_low(actor, checkpoint)
    with pytest.raises(ValueError):
        pack_low(checkpoint)
    with pytest.raises(ValueError):
        frozen_actor(checkpoint, "cpu")


def test_invalid_low_policy_cannot_be_embedded():
    checkpoint = _checkpoint(make_actor(LOW_TASK))
    checkpoint["infos"]["stage"] = "full"
    with pytest.raises(ValueError):
        pack_low(checkpoint)
    checkpoint["infos"]["stage"] = "terrain"
    state = checkpoint["model_state_dict"]
    state["actor.6.bias"] = torch.ones(5)
    with pytest.raises(ValueError, match="shape"):
        frozen_actor(checkpoint, "cpu")
    state["actor.6.bias"] = torch.full((19,), torch.nan)
    with pytest.raises(ValueError, match="Invalid weights"):
        pack_low(checkpoint)
    del state["actor.6.bias"]
    with pytest.raises(ValueError, match="layers"):
        pack_low(checkpoint)


def _residual_checkpoint(walk, correction):
    checkpoint = _checkpoint(correction, RESIDUAL_TASK)
    checkpoint["infos"].update(stage="residual", walk=pack_walk(_checkpoint(walk)))
    checkpoint["iter"] = 29
    return checkpoint


def test_residual_correction_is_bounded_and_zero_matches_the_motor_clamp():
    base = torch.tensor([[-4., -1., 0., .3, 1., 4.]])
    clipped = base.clamp(-2., 2.)
    assert torch.equal(combine_actions(base, torch.zeros_like(base)), clipped)
    raw = torch.tensor([[8., -8., .5, 1., 8., -8.]])
    action = combine_actions(base, raw)
    expected = (clipped + .20 * torch.tanh(raw.clamp(-3., 3.))).clamp(-2., 2.)
    torch.testing.assert_close(action, expected)
    assert (action - clipped).abs().max() <= .20
    assert combine_actions(base, -raw).abs().max() <= 2.


def test_frozen_zero_residual_reproduces_walk_even_for_saturated_actions():
    walk = make_actor(LOW_TASK)
    correction = make_actor(RESIDUAL_TASK)
    with torch.no_grad():
        walk[-1].bias[:2] = torch.tensor([-5., 5.])
        correction[-1].weight.zero_()
        correction[-1].bias.zero_()
    obs = torch.randn(13, LOW_DIM)
    frozen = frozen_actor(_residual_checkpoint(walk, correction), "cpu")
    assert torch.equal(frozen(obs), walk(obs).clamp(-2., 2.))


def test_planner_restores_both_actors_independently_from_training_and_source_files():
    walk, correction = make_actor(LOW_TASK), make_actor(RESIDUAL_TASK)
    obs = torch.randn(6, LOW_DIM)
    expected = combine_actions(walk(obs), correction(obs)).detach()
    checkpoint = _residual_checkpoint(walk, correction)
    low = pack_low(checkpoint)
    assert low["infos"]["task"] == RESIDUAL_TASK
    assert low["iter"] == 29 and low["infos"]["walk"]["iter"] == 3119
    for snapshot in (low, low["infos"]["walk"]):
        assert set(snapshot) == {"infos", "iter", "model_state_dict"}
        assert "curriculum" not in snapshot["infos"]
        assert all(k.startswith("actor.") and not v.requires_grad and v.device.type == "cpu"
                   for k, v in snapshot["model_state_dict"].items())
    with torch.no_grad():
        correction[-1].bias.add_(1.)
        checkpoint["infos"]["walk"]["model_state_dict"]["actor.6.bias"].zero_()
    buffer = io.BytesIO()
    torch.save({"infos": {"task": HIGH_TASK, "stage": "stairs", "low": low}}, buffer)
    buffer.seek(0)
    embedded = torch.load(buffer, weights_only=True)["infos"]["low"]
    state = torch.random.get_rng_state()
    frozen = frozen_actor(pack_low(embedded), "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)
    assert all(not module.training for module in frozen.modules())
    assert not any(p.requires_grad for p in frozen.parameters())
    torch.testing.assert_close(frozen(obs), expected)


@pytest.mark.parametrize("stage", ["terrain", "balance", "residual", "full"])
def test_non_walk_checkpoints_cannot_be_used_as_a_reference(stage):
    source = _checkpoint(make_actor(LOW_TASK), stage_task(stage))
    source["infos"]["stage"] = stage
    with pytest.raises(ValueError, match="walk"):
        pack_walk(source)


def test_invalid_or_missing_reference_is_rejected_and_residual_cannot_warm_start_walk():
    walk = make_actor(LOW_TASK)
    checkpoint = _residual_checkpoint(walk, make_actor(RESIDUAL_TASK))
    with pytest.raises(ValueError):
        init_low(walk, checkpoint)
    nested = checkpoint["infos"]["walk"]
    nested["model_state_dict"]["actor.0.weight"][0, 0] = torch.nan
    with pytest.raises(ValueError, match="Invalid weights"):
        pack_low(checkpoint)
    with pytest.raises(ValueError, match="Invalid weights"):
        frozen_actor(checkpoint, "cpu")
    del checkpoint["infos"]["walk"]
    with pytest.raises(ValueError, match="walk"):
        pack_low(checkpoint)
    with pytest.raises(ValueError, match="walk"):
        frozen_actor(checkpoint, "cpu")
