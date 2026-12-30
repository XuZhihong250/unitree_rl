"""Exercise the batched reward and curriculum logic on CPU, without Isaac Sim."""

import pytest
import torch

from stairs.task import Courses, Curriculum, Episodes, Motion, fallen
from stairs.terrain import SPAWN_EDGE


def _courses(count=1, level=5):
    courses = Courses(seed=42, cols=count, count=count, device="cpu")
    ids = torch.arange(count)
    courses.assign(ids, torch.full_like(ids, level), ids)
    return courses


def _standing(x, z):
    n = x.numel()
    root = torch.stack((x, torch.zeros_like(x), z + 1.0), dim=1)
    feet = root[:, None, :] + torch.tensor([[0, -0.12, -0.91], [0, 0.12, -0.91]])
    return Motion(root, feet, torch.ones(n, 2, dtype=torch.bool), torch.ones(n),
                  torch.zeros(n, 3), torch.zeros(n), torch.zeros(n, 2))


def _tick(episodes, courses, motion, failed=None, power=0.0):
    n = len(motion.root)
    if failed is None:
        failed = torch.zeros(n, dtype=torch.bool)
    return episodes.update(courses, motion, failed, torch.full((n,), power))


def test_mid_and_top_bonuses_are_once_per_episode_even_after_reentry():
    c = _courses()
    e = Episodes(1, "cpu", dt=0.02)
    mid = _standing(c.mid_x + 0.2, c.mid_z)
    top = _standing(c.top_x + 0.2, c.top_z)
    start = _standing(torch.zeros(1), torch.zeros(1))
    for platform, bonus, hold in [(mid, 3, 0), (top, 5, 0.2)]:
        progress = (platform.root[:, 0] - e.best_x).item()
        reward = _tick(e, c, platform).item()
        assert reward == pytest.approx(3 * progress + 1 + bonus + hold)
        assert _tick(e, c, platform).item() == pytest.approx(hold)
        assert _tick(e, c, start).item() == 0
        assert _tick(e, c, platform).item() == pytest.approx(hold)
    assert e.arrival.item() == pytest.approx(0.10)
    assert e.hold.item() == pytest.approx(0.02)
    assert e.best_hold.item() == pytest.approx(0.04)


@pytest.mark.parametrize("hz", [20, 50])
def test_standing_pays_per_second_and_success_requires_continuous_hold(hz):
    c = _courses(level=0)
    e = Episodes(1, "cpu", dt=1 / hz)
    top = _standing(c.top_x + 0.3, c.top_z)
    _tick(e, c, top)
    top.velocity[:, 0] = 0.4
    assert _tick(e, c, top).item() == 0
    assert e.hold.item() == 0
    top.velocity.zero_()
    ids = torch.arange(1)
    flags = torch.tensor([False])
    total = sum(_tick(e, c, top).item() for _ in range(hz - 1))
    assert e.metrics(ids, ids, flags, flags)["success"].item() == 0
    total += _tick(e, c, top).item()
    assert total == pytest.approx(10 + 5)  # sustained rate plus first full second
    assert sum(_tick(e, c, top).item() for _ in range(hz)) == pytest.approx(10)
    top.velocity[:, 0] = 0.4
    _tick(e, c, top)
    top.velocity.zero_()
    assert sum(_tick(e, c, top).item() for _ in range(hz)) == pytest.approx(10)
    assert e.metrics(ids, ids, flags, flags)["success"].item() == 1
    assert e.best_step.item() == 0


def test_top_requires_both_feet_inside_at_correct_height_and_upright():
    c = _courses(6)
    e = Episodes(6, "cpu", dt=0.02)
    m = _standing(c.top_x + 0.3, c.top_z)
    m.contact[0, 0] = False
    m.feet[1, 1, 0] = c.top_x[1] - 0.1
    m.feet[2, 0, 2] += 0.2
    m.feet[3, 1, 1] = c.half_width[3]
    m.up[4] = 0.85
    m.root[5, 2] -= 0.4
    _tick(e, c, m)
    assert not e.reached.any()
    assert not e.hold.any()


def test_new_step_requires_planted_foot_and_cannot_be_farmed():
    c = _courses(level=3)
    e = Episodes(1, "cpu", dt=0.02)
    first = _standing(c.stairs[:, 0, 0] + 0.15, c.stairs[:, 0, 1])
    second = _standing(c.stairs[:, 1, 0] + 0.15, c.stairs[:, 1, 1])
    first.contact[:] = False
    assert _tick(e, c, first).item() == 0
    first.contact[:, 0] = True
    first.slide[:, 0] = 0.6
    assert _tick(e, c, first).item() == 0
    first.slide.zero_()
    assert _tick(e, c, first).item() == pytest.approx(3 * first.root[0, 0].item() + 1)
    dx = (second.root - first.root)[0, 0].item()
    assert _tick(e, c, second).item() == pytest.approx(3 * dx + 1)
    assert _tick(e, c, first).item() == _tick(e, c, second).item() == 0
    assert e.best_step.item() == 2
    torch.testing.assert_close(e.best_height, c.stairs[:, 1, 1])


def test_progress_requires_forward_motion_of_both_pelvis_and_support():
    c = _courses(level=0)
    e = Episodes(1, "cpu", dt=0.02)
    m = _standing(torch.zeros(1), torch.zeros(1))
    m.root[:, 0] = 0.4
    assert _tick(e, c, m).item() == 0.
    m.feet[:, 1, 0] = 0.5
    m.contact[:, 1] = False
    assert _tick(e, c, m).item() == 0.
    m.contact[:] = False
    assert _tick(e, c, m).item() == 0.
    m.contact[:, 1] = True
    assert _tick(e, c, m).item() == pytest.approx(1.2)
    m.root[:, 0] += 0.2
    assert _tick(e, c, m).item() == pytest.approx(0.3)
    assert _tick(e, c, m).item() == 0.


def test_each_fall_condition_and_lane_exit_override_arrival():
    c = _courses(8)
    e = Episodes(8, "cpu", dt=0.02)
    m = _standing(c.top_x + 0.3, c.top_z)
    m.up[0] = 0.4
    torso = torch.arange(8) == 1
    clearance = torch.ones(8)
    clearance[2] = 0.3
    m.root[3, 0] = SPAWN_EDGE
    m.root[4, 0] = c.end_x[4]
    m.root[5, 1] = -c.half_width[5]
    m.root[6, 2] = -0.2
    fell = fallen(m.up, torso, clearance)
    outside = c.outside(m.root)
    assert fell.nonzero().flatten().tolist() == [0, 1, 2]
    assert outside.nonzero().flatten().tolist() == [3, 4, 5, 6]
    rewards = _tick(e, c, m, fell | outside)
    assert (rewards[:7] == -6).all() and rewards[7] > 5
    assert e.reached.tolist() == [False] * 7 + [True]
    assert not e.best_step[:7].any()


def test_metrics_and_reset_are_isolated_by_environment():
    c = _courses(2)
    e = Episodes(2, "cpu", dt=0.1)
    top = _standing(c.top_x + 0.2, c.top_z)
    for _ in range(10):
        _tick(e, c, top, power=5.0)
    ids = torch.tensor([1, 0])
    flags = torch.tensor([True, False])
    metrics = e.metrics(ids, torch.tensor([4, 5]), flags, ~flags)
    assert metrics["level"].tolist() == [5, 4]
    assert metrics["fall"].tolist() == [0, 1]
    assert metrics["outside"].tolist() == [1, 0]
    torch.testing.assert_close(metrics["height_m"], c.top_z[ids])
    for key, value in [("arrival_s", 0.1), ("energy_j", 5.0), ("duration_s", 1.0),
                       ("hold_s", 1.0), ("reached", 1.0), ("success", 1.0)]:
        assert metrics[key].tolist() == pytest.approx([value, value])
    e.reset(torch.tensor([1]), torch.tensor([-0.2]))
    assert e.best_x[1].item() == pytest.approx(-0.2)
    reset = e.metrics(ids, ids, flags, ~flags)
    for key in ("reached", "success", "arrival_s", "hold_s", "energy_j", "duration_s", "steps", "height_m"):
        assert reset[key][0] == 0 and reset[key][1] == metrics[key][1]
    rewards = _tick(e, c, top)
    assert rewards[0] == 1 and rewards[1] > 5


def test_start_balance_is_not_goal_success_or_a_repeatable_reward():
    c = _courses(level=0)
    e = Episodes(1, "cpu", 0.02)
    m = _standing(torch.zeros(1), torch.zeros(1))
    for _ in range(100):
        assert _tick(e, c, m).item() == 0.
    idx = torch.arange(1)
    flags = torch.tensor([False])
    stats = e.metrics(idx, idx, flags, flags)
    assert stats["start_balanced"].item() == 1
    assert stats["success"].item() == stats["hold_s"].item() == 0
    assert stats["balance_s"].item() == pytest.approx(2, abs=1e-5)
    e.reset(idx, torch.zeros(1))
    for _ in range(76):
        m.contact[:, 0] = False
        _tick(e, c, m)
    m.contact[:, 0] = True
    for _ in range(60):
        _tick(e, c, m)
    assert e.start_steady.item() == 0.  # balance after the initial period is separate


def test_v1_event_values_remain_available_for_prior_checkpoints():
    c = _courses(level=0)
    e = Episodes(1, "cpu", 0.02, legacy=True)
    m = _standing(c.top_x + 0.3, c.top_z)
    e.best_x.copy_(m.root[:, 0])
    assert _tick(e, c, m).item() == pytest.approx(100.2)
    assert _tick(e, c, m, torch.tensor([True])).item() == -50.


def test_goal_diagnostics_wait_for_braking_and_reset_independently():
    c = _courses(2, level=0)
    e = Episodes(2, "cpu", 0.1, diagnose=True)
    m = _standing(c.top_x + 0.3, c.top_z)
    ids = torch.arange(2)
    flags = torch.zeros(2, dtype=torch.bool)
    for _ in range(10):
        _tick(e, c, m)
    assert e.metrics(ids, ids, flags, flags)["goal_frames"].sum() == 0
    m.spin[0] = 0.75
    m.contact[1, 0] = False
    _tick(e, c, m)
    stats = e.metrics(ids, ids, flags, flags)
    assert stats["goal_low_spin"].tolist() == [0., 1.]
    assert stats["goal_both_feet"].tolist() == [1., 0.]
    assert stats["goal_frames"].tolist() == [1., 1.]
    assert stats["goal_stable"].sum() == 0
    e.reset(ids[:1], torch.zeros(1))
    assert e.metrics(ids, ids, flags, flags)["goal_frames"].tolist() == [0., 1.]


def test_curriculum_promotes_on_two_of_last_three_then_clears_history():
    c = Curriculum(2, "cpu")
    ids = torch.arange(2)
    for outcomes in ([True, True], [False, False], [True, False], [True, True]):
        c.update(ids, torch.tensor(outcomes))
    assert c.level.tolist() == [1, 0]
    c.update(torch.tensor([1]), torch.tensor([True]))
    assert c.level.tolist() == [1, 1]
    for _ in range(12):
        c.update(ids, torch.tensor([True, True]))
    assert c.level.tolist() == [5, 5]


def test_curriculum_snapshot_does_not_follow_later_training():
    c = Curriculum(2, "cpu")
    saved = c.snapshot()
    for _ in range(3):
        c.update(torch.arange(2), torch.tensor([True, False]))
    assert c.level.tolist() == [1, 0]
    assert saved["level"].tolist() == saved["history"].tolist() == [0, 0]


def test_resuming_fixed_curriculum_remains_fixed():
    c = Curriculum(2, "cpu")
    c.restore(Curriculum(1, "cpu", level=3).snapshot())
    for _ in range(3):
        c.update(torch.arange(2), torch.ones(2))
    assert c.fixed and c.level.tolist() == [3, 3]


def test_curriculum_restores_partial_history_across_batch_sizes_and_honors_fixed_level():
    c = Curriculum(2, "cpu")
    c.update(torch.arange(2), torch.tensor([True, False]))
    c.update(torch.arange(2), torch.tensor([True, True]))
    larger = Curriculum(4, "cpu")
    larger.restore(c.snapshot())
    assert larger.level.tolist() == [1, 1, 0, 0]
    larger.update(torch.arange(4), torch.ones(4, dtype=torch.bool))
    assert larger.level.tolist() == [1, 1, 1, 1]
    c.restore(larger.snapshot())
    assert c.history.tolist() == [1, 0]
    fixed = Curriculum(2, "cpu", level=3)
    fixed.restore(c.snapshot())
    for _ in range(2):
        fixed.update(torch.arange(2), torch.tensor([True, True]))
    assert fixed.level.tolist() == [3, 3]
