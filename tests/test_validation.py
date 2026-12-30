"""CPU regressions for first-attempt scoring and V3.1 model selection."""

import json
from types import SimpleNamespace

import pytest
import torch

from stairs import validation
from stairs.curriculum import StageCurriculum
from stairs.locomotion import residual_reward


def test_hold_reward_is_reduced_and_fall_does_not_earn_tracking():
    dt = .02
    tracking = torch.full((4,), 1.)
    points = torch.tensor([10.*dt, 5., -6., 10.*dt])
    correction = torch.zeros(4, 19)
    correction[3] = .2
    failed = torch.tensor([False, False, True, False])
    reward = residual_reward(tracking, points, correction, failed, dt) * dt
    torch.testing.assert_close(reward[:3], torch.tensor([.06, 1.02, -6.]))
    assert reward[3] < reward[0]


def test_model_selection_requires_flat_walking_and_improved_transfer():
    g = validation.Guard(2)
    assert g.observe(-1, {0: .97, 2: .4}) == "best"
    assert g.observe(49, {0: .8, 2: .9}) == "keep"
    assert g.observe(99, {0: .94, 2: .46}) == "best"
    assert g.observe(149, {0: .93, 2: .39, 3: .9}) == "keep"
    assert g.observe(199, {0: .85, 2: .5}) == "rollback"
    assert g.best["iteration"] == 99


def test_sudden_flat_failure_stops_without_waiting():
    g = validation.Guard(5)
    g.observe(10, {0: .95, 2: .5})
    assert g.observe(60, {0: .1, 2: .6}) == "rollback"
    assert g.best["iteration"] == 10


class TwoLanes:
    num_envs = max_episode_length = 2
    device = "cpu"

    def __init__(self):
        self.unwrapped = SimpleNamespace(
            stages=StageCurriculum(2, "cpu", "residual"),
            scene=SimpleNamespace(terrain=SimpleNamespace(terrain_levels=None)))

    def reset(self):
        self.unwrapped.scene.terrain.terrain_levels = self.unwrapped.stages.level.clone()
        self.ticks = 0
        return {"policy": torch.zeros(2, 19)}, {}

    def step(self, actions):
        self.ticks += 1
        ids = torch.arange(self.ticks)
        stats = {"final_success": torch.full((len(ids),), float(self.ticks == 2))}
        return {"policy": actions}, None, None, {"finished": (ids, stats)}


def test_validation_never_recounts_fast_falls_or_changes_training_curriculum():
    env = TwoLanes()
    original = env.unwrapped.stages
    actor = torch.nn.Identity()
    runner = SimpleNamespace(env=env, alg=SimpleNamespace(policy=SimpleNamespace(actor=actor)))
    state = torch.random.get_rng_state()
    assert validation.validate(runner, 221) == {0: 0., 2: 1.}
    assert torch.equal(torch.random.get_rng_state(), state)
    assert env.unwrapped.stages is original and actor.training
    assert env.ticks == 0 and original.level.tolist() == [2, 0]
    env.max_episode_length = 1
    with pytest.raises(RuntimeError, match="Incomplete"):
        validation.validate(runner, 221)
    assert env.unwrapped.stages is original


def test_guarded_blocks_restore_best_and_stop_on_regression(monkeypatch, tmp_path):
    class Runner:
        env = TwoLanes()
        current_learning_iteration = 7
        num_steps_per_env = 1
        writer = SimpleNamespace(add_scalar=lambda *args: None)
        trained = []

        def _prepare_logging_writer(self):
            pass

        def learn(self, num_learning_iterations, init_at_random_ep_len):
            self.trained.append((self.current_learning_iteration, num_learning_iterations))
            self.current_learning_iteration += num_learning_iterations - 1

        def save(self, path):
            torch.save({"iter": self.current_learning_iteration,
                        "infos": {"curriculum": self.env.unwrapped.stages.snapshot()}}, path)

        def restore(self, checkpoint, training):
            self.restored = checkpoint["iter"], training

    runs = iter([{0: 1., 2: .4}, {0: 1., 2: .6}, {0: 0., 2: .1}])
    monkeypatch.setattr(validation, "validate", lambda runner, seed: next(runs))
    args = SimpleNamespace(patience=2, validation_interval=5, seed=123, max_iterations=16)
    runner = Runner()
    validation.guarded_learn(runner, args, tmp_path)
    assert runner.trained == [(7, 5), (12, 5)]
    assert runner.restored == (11, True)
    rows = [json.loads(line) for line in (tmp_path / "validation.jsonl").read_text().splitlines()]
    assert [row["decision"] for row in rows] == ["best", "best", "rollback"]
    assert torch.load(tmp_path / "best.pt", weights_only=True)["iter"] == 11
