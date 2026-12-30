"""CPU checks for the command and contact interfaces shared by both V3 policies."""
import math
from types import SimpleNamespace

import torch

from stairs import balance, locomotion as motor


def test_rise_is_preserved_until_both_feet_have_cleared_the_step():
    ahead = torch.tensor([[.08, torch.inf], [.08, .08], [.08, .08], [torch.inf, torch.nan]])
    ankles = balance.SOLE + torch.tensor([[0., 0.], [.08, 0.], [.08, .08], [0., .08]])
    ground = torch.tensor([0., .08, .08, torch.inf])
    torch.testing.assert_close(motor.upcoming_rise(ground, ahead, ankles),
                               torch.tensor([.08, .08, 0., 0.]))


def test_plan_respects_settle_ramp_arrival_and_obstacle_height():
    time = torch.tensor([0., balance.SETTLE_S, balance.SETTLE_S + balance.RAMP_S / 2,
                         4., 4., 4., 4.])
    target = torch.tensor([[2., 0.]]).repeat(len(time), 1)
    target[5, 0] = .25
    rise = torch.zeros_like(time)
    rise[4] = .08
    arrived = torch.arange(len(time)) == 6
    command = motor.command_from_plan(torch.zeros(len(time), 5), target, rise, time, arrived)
    assert command.shape == (7, 5)
    assert not command[[0, 1, 6]].any()
    torch.testing.assert_close(command[2, 0], .5 * command[3, 0])
    assert 0 < command[4, 0] < command[3, 0]
    assert command[4, 3] > command[3, 3]
    assert 0 < command[5, 0] < command[3, 0]  # trailing foot still has to land


def test_extreme_planner_outputs_remain_bounded_and_stop_overrides_them():
    raw = torch.tensor([1., -1., 1.])[:, None].expand(-1, 5) * 1.e4
    target = torch.tensor([[3., 20.], [3., -20.], [3., 20.]])
    command = motor.command_from_plan(raw, target, torch.tensor([5., -1., 5.]),
                                      torch.full((3,), 8.), torch.tensor([False, False, True]))
    assert torch.isfinite(command).all()
    assert (command[:2] <= torch.tensor([.4, .09, .4, .21, .06]) + 1.e-6).all()
    assert (command[:2] >= torch.tensor([.09, -.09, -.4, .015, -.045]) - 1.e-6).all()
    assert (command[0, 1:3] > 0).all() and (command[1, 1:3] < 0).all()
    assert not command[2].any()


def test_support_ignores_unloaded_foot_and_defaults_to_midpoint_in_flight():
    load = motor.support_fraction(torch.tensor([[120., 40.], [12., 40.], [90., -5.], [0., 0.]]))
    torch.testing.assert_close(load, torch.tensor([[.75, .25], [0., 1.], [1., 0.], [.5, .5]]))


def test_phase_reacts_to_touchdown_and_delayed_support_and_resets_on_stop():
    phase = torch.full((4, 1), math.pi / 2)
    airborne = torch.tensor([[0., 0.], [.08, 0.], [0., .08], [0., .08]])
    contact = torch.tensor([[True, True], [True, True], [True, False], [True, False]])
    walking = torch.tensor([[True], [True], [True], [False]])
    nxt, air = motor.advance_phase(phase, airborne, contact, walking, .02)
    assert nxt.shape == phase.shape and air.shape == airborne.shape
    assert phase[0] < nxt[2] < nxt[0] < nxt[1] < math.pi
    assert not nxt[3].any()
    torch.testing.assert_close(air, torch.tensor([[0., 0.], [0., 0.], [0., .1], [0., 0.]]))
    # A planted foot must not generate a second touchdown correction.
    after, _ = motor.advance_phase(nxt, air, contact, walking, .02)
    torch.testing.assert_close(after[1] - nxt[1], after[0] - nxt[0])


def test_knee_flexion_shortens_the_nominal_leg_by_the_requested_clearance():
    height = torch.tensor([-.02, 0., .02, .08, .16, .21, 2.])
    flex = motor.swing_flexion(height)
    initial = .8 * math.cos(balance.KNEE / 2.)
    shortened = initial - .8 * torch.cos((balance.KNEE + flex) / 2.)
    torch.testing.assert_close(shortened, height.clamp(0., .21))


def test_alternate_feet_keep_nominal_sole_pitch_and_stop_without_swing():
    phase = torch.tensor([[.5], [1.5], [.5]]) * math.pi
    command = torch.tensor([[.25, .02, .1, .05, .01]]).repeat(3, 1)
    command[2] = 0.
    center = torch.tensor([[.04, .08]]).repeat(3, 1)
    load = torch.tensor([[0., 1.], [1., 0.], [1., 0.]])
    hip, knee, ankle, roll, yaw, gain = motor.foot_targets(
        phase, command, center, center, load, torch.tensor([1., -1.]))
    torch.testing.assert_close(hip + knee + ankle, torch.zeros_like(hip))
    assert knee[0, 0] > 0 and knee[1, 1] > 0
    assert knee[0, 1] == knee[1, 0] == 0.
    for angle in (hip, knee, ankle, roll, yaw):
        assert not angle[2].any()
    torch.testing.assert_close(gain[2], torch.ones(2))


def test_measured_load_selects_the_leg_for_lateral_placement_correction():
    phase = torch.full((4, 1), math.pi / 2)
    command = torch.tensor([[.25, 0., 0., .04, 0.]]).repeat(4, 1)
    center = torch.tensor([[0., 0.], [0., .08], [0., 0.], [0., .08]])
    load = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    _, _, _, roll, _, gain = motor.foot_targets(
        phase, command, center, command[:, :2], load, torch.tensor([1., -1.]))
    correction = roll[1::2] - roll[::2]
    assert correction[0, 1] > 0 and correction[1, 0] > 0
    torch.testing.assert_close(correction.diagonal(), torch.zeros(2))
    assert gain[0, 0] > gain[2, 0]  # same phase, different measured support


def test_motor_reward_distinguishes_tracking_support_slip_and_stopping():
    command = torch.tensor([[.30, 0., 0., .05, 0.]]).repeat(9, 1)
    command[7:] = 0.
    contact = torch.tensor([[False, True]]).repeat(9, 1)
    contact[3] = False
    contact[7:] = True
    velocity = torch.zeros(9, 3)
    velocity[[0, 2, 3, 4, 5, 6, 8], 0] = .30
    slide = torch.zeros(9, 2)
    slide[2, 1] = .50
    motion = SimpleNamespace(up=torch.ones(9), velocity=velocity, spin=torch.zeros(9),
                             contact=contact, slide=slide)
    clearance = torch.tensor([[.05, 0.]]).repeat(9, 1)
    clearance[4, 0] = 0.
    power = torch.zeros(9)
    power[5] = 100.
    turn = torch.zeros(9)
    turn[6] = .4
    scores = motor.motor_reward(command, velocity[:, :2], turn, motion, power,
                                torch.full((9, 1), math.pi / 2), clearance, torch.zeros(9))
    assert scores.shape == (9,) and torch.isfinite(scores).all()
    assert (scores[0] > scores[1:7]).all()
    assert scores[3] <= 0  # no support
    assert scores[7] > scores[8]  # requested stop
