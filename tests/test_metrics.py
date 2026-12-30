from types import SimpleNamespace

import pytest
import torch

from stairs.metrics import V3Metrics
from stairs.task import Episodes


def _setup(stage, n=3):
    ids = torch.arange(n)
    m = SimpleNamespace(root=torch.zeros(n, 3))
    m.root[:, 0] = ids.float() * .2
    e = Episodes(n, "cpu", .02)
    e.reset(ids, m.root[:, 0])
    v = V3Metrics(n, "cpu", stage, e.dt)
    v.reset(ids, m.root[:, :2])
    return v, e, m, torch.zeros(n, 5), ids, torch.zeros(n, dtype=torch.bool)


def test_balance_counts_pushes_and_keeps_peak_drift_during_recovery():
    v, e, m, cmd, ids, none = _setup("balance")
    m.root[0, :2] += torch.tensor([.12, .16])
    for i in range(100):
        e.steady += e.dt
        v.record(m, e, cmd, cmd[:, :2], cmd[:, 2], (ids == 1) & (i in (0, 30)))
        m.root[0, :2].zero_()
    result = v.metrics(ids, ids == 2)
    assert result["final_success"].tolist() == [0., 1., 0.]
    assert result["survived"].tolist() == [1., 1., 0.]
    assert result["pushes"].tolist() == [0., 2., 0.]
    assert result["stop_drift_m"].tolist() == pytest.approx([.2, 0., 0.])
    v.reset(ids[1:], m.root[1:, :2])
    again = v.metrics(ids, none)
    assert again["pushes"].sum() == 0
    assert again["end_steady_s"].tolist() == pytest.approx([2., 0., 0.])
    assert torch.isfinite(again["speed_error"]).all()
    assert result["pushes"][1] == 2


def test_walk_end_requires_stopped_time_progress_and_tracking_even_at_stops():
    v, e, m, cmd, ids, none = _setup("walk", 5)
    cmd[:4, 0] = .3
    cmd[:4, 1] = .06
    cmd[:4, 2] = -.2
    for _ in range(50):
        e.steady += e.dt
        v.record(m, e, cmd, cmd[:, :2], cmd[:, 2], none)
    e.best_x += torch.tensor([.2, .1, .2, .2, 0.])
    cmd.zero_()
    m.root[:, 1] += .05
    measured = torch.zeros(5, 2)
    measured[2] = torch.tensor([.3, .4])
    yaw = torch.tensor([0., 0., 0., -.8, 0.])
    for _ in range(49):
        e.steady += e.dt
        v.record(m, e, cmd, measured, yaw, none)
    assert not v.metrics(ids, none)["final_success"].any()
    e.steady += e.dt
    v.record(m, e, cmd, measured, yaw, none)
    result = v.metrics(ids, none)
    assert result["final_success"].tolist() == [1., 0., 0., 0., 0.]
    assert result["end_steady_s"].tolist() == pytest.approx([1.] * 4 + [2.])
    assert result["speed_error"].tolist() == pytest.approx([0., 0., .25, 0., 0.])
    assert result["yaw_error"].tolist() == pytest.approx([0., 0., 0., .4, 0.])
    assert result["command_m"].tolist() == pytest.approx([.3] * 4 + [0.])
    assert result["stop_drift_m"][0].item() == pytest.approx(.05)
    cmd[:, 0] = .2
    v.record(m, e, cmd, cmd[:, :2], cmd[:, 2], none)
    assert not v.metrics(ids, none)["stop_drift_m"].any()
    assert not v.metrics(ids, none)["end_steady_s"].any()


@pytest.mark.parametrize("stage", ["terrain", "stairs", "full"])
def test_navigation_requires_current_hold_and_survival_even_after_prior_success(stage):
    v, e, m, cmd, ids, none = _setup(stage)
    e.steady.fill_(5.)
    e.best_hold.fill_(2.)
    e.hold.copy_(torch.tensor([0., 2., 1.]))
    v.record(m, e, cmd, cmd[:, :2], cmd[:, 2], none)
    result = v.metrics(ids.flip(0), torch.tensor([False, True, False]))
    assert result["end_steady_s"].tolist() == [1., 2., 0.]
    assert result["final_success"].tolist() == [1., 0., 0.]
