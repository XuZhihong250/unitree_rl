from types import SimpleNamespace

import pytest
import torch

from stairs.task import Episodes
from stairs.v4_metrics import REPORT, V4Metrics


class Trial:
    """Two synthetic lanes at 50 Hz. Pose and contact can vary independently."""

    def __init__(self, stage):
        self.ids = torch.arange(2)
        self.motion = SimpleNamespace(root=torch.zeros(2, 3))
        self.episodes = Episodes(2, "cpu", .02)
        self.episodes.reset(self.ids, self.motion.root[:, 0])
        self.v = V4Metrics(2, "cpu", stage, .02)
        self.v.reset(self.ids, self.motion.root[:, :2])
        self.cmd = torch.zeros(2, 5)
        self.off = torch.zeros(2, dtype=torch.bool)

    def tick(self, n=1, left=.5, active=True, first=False, clearance=.025, slip=0.):
        load = torch.tensor([left, 1. - left]).expand(2, 2)
        self.motion.contact = load > 0.
        for _ in range(n):
            self.episodes.steady += .02
            landed = self.v.record(
                self.motion, self.episodes, self.cmd, self.cmd[:, :2], self.cmd[:, 2], self.off,
                torch.full((2, 2), clearance), torch.full((2, 2), slip), load,
                torch.tensor([[True, False]]).expand(2, 2), self.off | active, self.off | first,
            )
        return landed

    def report(self, failed=None):
        return self.v.metrics(self.ids, self.off if failed is None else failed)

    def alternate(self):
        for _ in range(3):
            for left in (0., 1.):
                self.tick(3, left=left)
                assert self.tick(2).sum() == 2


def test_minimum_air_and_contact_duration_and_load_weighted_slip():
    run = Trial("v4_march")
    run.tick(2, left=0., slip=.3)
    assert not run.tick().any()
    assert run.tick()[:, 0].all()
    run.tick(6)
    result = run.report()
    assert set(REPORT) <= result.keys()
    assert result["left_steps"].tolist() == [1., 1.]
    assert not result["right_steps"].any()
    assert result["left_clearance_m"].tolist() == pytest.approx([.025, .025])
    assert not result["right_clearance_m"].any()
    assert result["single_support_ratio"][0] == pytest.approx(.2)
    assert result["double_support_ratio"][0] == pytest.approx(.8)
    assert result["transfer"][0] == pytest.approx(.6)
    assert result["slip_m"][0] == pytest.approx(.012)


def test_rejects_contact_chatter_low_clearance_uncommanded_lift_and_sliding():
    run = Trial("v4_march")
    run.tick(1, left=1.)
    run.tick(2)
    run.tick(5, left=0., clearance=.014)
    run.tick(2)
    run.tick(3, left=1., active=False)
    run.tick(2)
    run.tick(70, slip=.5)
    result = run.report()
    assert not result["left_steps"].any()
    assert not result["right_steps"].any()
    assert not result["quality"].any()
    assert not result["final_success"].any()


def test_march_requires_alternation_and_one_stable_second_after_stop():
    run = Trial("v4_march")
    for left in (0., 0., 0., 1., 1., 1.):
        run.tick(3, left=left)
        run.tick(2)
    run.tick(50, active=False)
    assert run.report()["alternating_steps"].tolist() == [2., 2.]
    assert not run.report()["final_success"].any()
    run.alternate()
    run.tick(49, active=False)
    assert not run.report()["final_success"].any()
    run.tick(active=False)
    result = run.report(run.ids == 1)
    assert result["final_success"].tolist() == [1., 0.]
    assert result["quality"][0] > .9


def test_walk_requires_net_distance_and_partial_reset_drops_only_own_step_state():
    run = Trial("v4_walk")
    run.alternate()
    run.motion.root[:, 0] = torch.tensor([1., .9])
    run.episodes.best_x.fill_(1.5)
    run.tick(50, active=False)
    assert run.report()["final_success"].tolist() == [1., 0.]
    run.v.reset(run.ids[1:], run.motion.root[1:, :2])
    result = run.report()
    for key in REPORT:
        assert torch.isfinite(result[key]).all()
        assert result[key][1] == 0
    assert result["left_steps"][0] == 3
    assert result["right_steps"][0] == 3
    assert result["quality"][0] > .9


def test_step_requires_continuous_same_foot_and_survival():
    run = Trial("v4_step")
    run.tick(7, left=.8, first=True)
    run.tick(6, left=.2, first=True)
    assert not run.report()["first_foot"].any()
    run.tick(4, left=.2, first=True)
    run.tick(2)
    result = run.report(run.ids == 1)
    assert result["first_support_s"].tolist() == pytest.approx([.20, .20])
    assert result["first_foot"].tolist() == [1., 1.]
    assert result["final_success"].tolist() == [1., 0.]


def test_stand_uses_peak_drift_and_final_steadiness():
    run = Trial("v4_stand")
    run.motion.root[1, 1] += .18
    run.tick(active=False)
    run.motion.root.zero_()
    run.tick(49, active=False)
    result = run.report()
    assert result["final_success"].tolist() == [1., 0.]
    assert result["double_support_ratio"].tolist() == [1., 1.]


@pytest.mark.parametrize("stage", ["v4_climb", "v4_stairs", "v4_full"])
def test_navigation_requires_current_top_hold_and_rejects_shuffling_for_quality(stage):
    run = Trial(stage)
    run.episodes.hold[:] = torch.tensor([.8, 1.])
    run.tick(50)
    assert run.report()["final_success"].tolist() == [0., 1.]
    assert not run.report()["quality"].any()
    run.episodes.hold.zero_()
    run.tick()
    assert not run.report()["final_success"].any()
