import math

import pytest
import torch

from stairs import balance


def test_spawn_is_just_above_ground_with_a_level_sole():
    leg = 0.1742 + 0.4 * math.cos(balance.HIP) + 0.4 * math.cos(balance.HIP + balance.KNEE)
    assert balance.SPAWN_Z - leg - balance.SOLE == pytest.approx(0.008)
    assert balance.HIP + balance.KNEE + balance.ANKLE == pytest.approx(0.)


def test_timed_start_and_goal_braking():
    time = torch.tensor([0., 1.4, 1.8, 2.2, 5., 9.])
    dist = torch.tensor([3., 3., 3., 3., 0.485, -0.1])
    torch.testing.assert_close(balance.walking_weight(time, dist), torch.tensor([0., 0., 0.5, 1., 0.5, 0.]))
    assert not balance.walking_weight(time, dist, True).any()


def test_ankle_feedback_has_correct_direction_and_is_bounded():
    x = torch.tensor([-1., 0., 0., 0., 1.])
    v = torch.tensor([0., -0.05, 0., 0.05, 0.])
    corr = balance.ankle_correction(x, v, 51.62)
    assert corr[0] < 0 and corr[1] < 0 and corr[2] == 0 and corr[3] > 0 and corr[4] > 0
    assert corr.abs().max() < 0.31


def test_finish_current_step_then_hold_until_reset():
    walk = torch.full((4,), 0.8)
    reached = torch.tensor([False, True, True, True])
    elapsed = torch.tensor([2., 2., 2.02, 6.])
    arrival = torch.tensor([0., 2., 2., 2.])
    cmd = balance.finish_step(walk, reached, elapsed, arrival, 0.02)
    torch.testing.assert_close(cmd, torch.tensor([0.8, 0.8, 0., 0.]), atol=1e-5, rtol=0.)
    assert torch.equal(balance.finish_step(walk, ~torch.ones_like(reached), elapsed, arrival, 0.02), walk)


def test_leg_reference_alternates_and_returns_to_standing_without_foot_tilt():
    phase = torch.tensor([[0.5], [1.5], [0.5]]) * math.pi
    walk = torch.tensor([[1.], [1.], [0.]])
    x = torch.full_like(walk, 0.03)
    vx = torch.full_like(walk, 0.04)
    hip, knee, ankle, strength = balance.leg_reference(phase, walk, x, vx)
    torch.testing.assert_close(knee, torch.tensor([[.2, 0.], [0., .2], [0., 0.]]))
    torch.testing.assert_close(strength, torch.tensor([[.4, 1.], [1., .4], [1., 1.]]))
    torch.testing.assert_close(hip + knee + ankle, torch.zeros_like(hip))
    assert not hip[-1].any() and not ankle[-1].any()


def test_terrain_geometry_is_independent_of_pelvis_height_and_misses_are_finite():
    hits = torch.tensor([[1., 1., 1.15, float("inf")]]).repeat(2, 1)
    f = balance.terrain_features(hits, torch.tensor([2., 1.9]), 1)
    assert torch.isfinite(f).all()
    torch.testing.assert_close(f[:, 0], torch.tensor([0., -0.1]))
    torch.testing.assert_close(f[0, 1:], f[1, 1:])
    assert f[0, 3] == pytest.approx(0.15, abs=1e-6)
    assert f[0, 4] < 0
