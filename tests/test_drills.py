import pytest
import torch

from stairs.drills import DURATIONS, FINAL_STOP_S, PUSH_TIMES, Drills


def test_eval_walk_contains_two_ramped_bouts_and_a_final_stop():
    d = Drills(4, "cpu", "walk", training=False)
    for t in [0., 1.4, 6.2, 7.0, 7.8, FINAL_STOP_S["walk"], DURATIONS["walk"]]:
        assert not d.command(t).any()
    speeds = d.command(torch.tensor([[1.8], [3.], [5.8], [9.]]))[:, 0]
    torch.testing.assert_close(speeds, torch.tensor([.10, .20, .10, .30]))
    assert not d.command(3.5)[:, 1:3].any()
    left = d.command(10.)[:, 1:3]
    right = d.command(11.)[:, 1:3]
    torch.testing.assert_close(left, -right)
    assert left[0, 1] * left[1, 1] < 0
    d.reset([1, 2])
    torch.testing.assert_close(d.command(10.)[:, 1:3], left)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("stage", ["balance", "walk"])
def test_quiet_periods_and_one_tick_cardinal_impulses(training, stage):
    d = Drills(8, "cpu", stage, training=training)
    dt = .02
    assert DURATIONS[stage] - FINAL_STOP_S[stage] >= 2.
    ticks = torch.arange(round(DURATIONS[stage] / dt))
    pushes = torch.stack([d.push(t * dt, dt) for t in ticks])
    active = pushes.norm(dim=2) > 0.
    assert (active.sum(0) == 4).all()
    assert not active[ticks * dt <= 1.4].any()
    assert not active[ticks * dt >= FINAL_STOP_S[stage]].any()
    assert not (active[1:] & active[:-1]).any()
    assert ((pushes > 0).sum(0) == 1).all()
    assert ((pushes < 0).sum(0) == 1).all()
    if not training:
        expected = torch.tensor(PUSH_TIMES[stage])
        torch.testing.assert_close(ticks[active[:, 0]] * dt, expected)
        size = .05 if stage == "balance" else .06
        torch.testing.assert_close(pushes.norm(dim=2)[active], torch.full((32,), size))
    if stage == "balance":
        assert not d.command(torch.linspace(0., 10., 8)).any()
    assert not d.command(FINAL_STOP_S[stage]).any()
    assert not d.command(1.).any()


def test_side_by_side_comparison_uses_identical_commands_and_impulses():
    d = Drills(4, "cpu", "walk", training=False, paired=True)
    d.reset([1, 3])
    for values in (d.command(10.), d.push(2.8, .02), d.push(5., .02)):
        torch.testing.assert_close(values, values[:1].expand_as(values))


def test_training_walk_reset_is_local_and_commands_are_bounded():
    torch.manual_seed(52)
    d = Drills(128, "cpu", "walk", training=True)
    before = d.command(3.)
    d.reset(torch.arange(64))
    after = d.command(3.)
    torch.testing.assert_close(before[64:], after[64:])
    assert (before[:64, 0] != after[:64, 0]).any()
    assert not d.command(7.).any()
    t = torch.arange(0., 16., .02)
    cmd = torch.stack([d.command(s) for s in t])
    assert torch.isfinite(cmd).all()
    assert (cmd.abs() <= torch.tensor([.38, .08, .35, .07, .04])).all()
    assert (cmd[:, :, 0] >= 0.).all()
    assert (cmd[:, :, 3][cmd[:, :, 0] > 0] >= .02).all()
    assert (cmd[:, :, 0].sum(0) * .02 < 6).all()
    torch.testing.assert_close(cmd[:, :, 2].sum(0) * .02, torch.zeros(128), atol=.001, rtol=0)


def test_pushes_can_be_scaled_or_disabled():
    for scale in [0., .5, 2.]:
        d = Drills(1, "cpu", "balance", training=False, push_scale=scale)
        torch.testing.assert_close(d.push(2.4, .02), torch.tensor([[scale * .05, 0.]]))
    with pytest.raises(ValueError):
        Drills(1, "cpu", "balance", training=True, push_scale=-1.)
