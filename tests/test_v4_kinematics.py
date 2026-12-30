"""H1 USD geometry and batched swing/IK checks without Isaac Sim."""

import pytest
import torch

from stairs.v4_kinematics import leg_fk, leg_ik, sole_geometry, swing_path


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return request.param


def test_sole_box_and_world_translation(device):
    pos = torch.tensor([[[1., .2, .062], [-1., -.2, .142]]], device=device)
    quat = torch.tensor([1., 0., 0., 0.], device=device).expand(1, 2, 4)
    expected = torch.tensor([[[[1.19, .215, 0.], [1.19, .185, 0.],
                               [.91, .215, 0.], [.91, .185, 0.]],
                              [[-.81, -.185, .08], [-.81, -.215, .08],
                               [-1.09, -.185, .08], [-1.09, -.215, .08]]]], device=device)
    torch.testing.assert_close(sole_geometry(pos, quat), expected)


def test_wxyz_quaternions_rotate_toes_and_heels(device):
    # Scaled quaternions for +90 degrees about Z and +90 degrees about Y.
    quat = torch.tensor([[[1., 0., 0., 1.], [1., 0., 1., 0.]]], device=device)
    corners = sole_geometry(torch.zeros(1, 2, 3, device=device), quat)
    torch.testing.assert_close(corners[0, 0, 0], quat.new_tensor([-.015, .19, -.062]))
    torch.testing.assert_close(corners[0, 1, 0], quat.new_tensor([-.062, .015, -.19]))
    torch.testing.assert_close(corners[0, 1, 3], quat.new_tensor([-.062, -.015, .09]))


@pytest.mark.parametrize("step", [.1, 0., -.1])
def test_swing_lifts_before_traversing_and_descends_onto_target(device, step):
    t = torch.linspace(-.1, 1.1, 121, dtype=torch.float64, device=device)
    start = t.new_tensor([.2, -.1, .15]).expand(len(t), 3)
    end = t.new_tensor([.5, .1, .15 + step]).expand_as(start)
    path = swing_path(start, end, t, torch.full_like(t, .07))
    torch.testing.assert_close(path[t <= 0], start[t <= 0])
    torch.testing.assert_close(path[t >= 1], end[t >= 1])
    torch.testing.assert_close(path[t <= .2, :2], start[t <= .2, :2])
    torch.testing.assert_close(path[t >= .8, :2], end[t >= .8, :2])
    torch.testing.assert_close(path[60], t.new_tensor([.35, 0., .22 + max(step, 0.)]))
    assert torch.all(path[:61, 2].diff() >= -1e-12)
    assert torch.all(path[60:, 2].diff() <= 1e-12)
    assert torch.all(path[:, :2].diff(dim=0) >= -1e-12)


def test_neutral_legs_match_h1_axes_and_lengths(device):
    joints = torch.tensor([-.01, .14, -.13, 0.], device=device)[:, None, None].expand(-1, 1, 2)
    x, y, drop, pitch = leg_fk(*joints)
    torch.testing.assert_close(x, torch.full_like(x, -.04785372))
    torch.testing.assert_close(drop, torch.full_like(drop, .79660476))
    torch.testing.assert_close(y, torch.zeros_like(y))
    torch.testing.assert_close(pitch, torch.zeros_like(pitch))
    torch.testing.assert_close(torch.stack(leg_ik(x, y, drop, pitch)), joints)


def test_reachable_targets_round_trip_and_have_correct_signs(device):
    x = torch.tensor([[.1, -.1], [-.08, .11]], dtype=torch.float64, device=device)
    y = x.new_tensor([[.08, -.08], [-.05, .07]])
    drop = x.new_tensor([[.7, .7], [.68, .75]])
    pitch = x.new_tensor([[.04, -.04], [-.06, .02]])
    hip, knee, ankle, roll = leg_ik(x, y, drop, pitch)
    assert hip[0, 0] < hip[0, 1]
    assert torch.all(roll * y > 0)
    assert torch.all(knee > 0)
    torch.testing.assert_close(leg_fk(hip, knee, ankle, roll), (x, y, drop, pitch))


def test_unreachable_targets_respect_usd_limits(device):
    x = torch.tensor([[0., 0.], [12., -12.]], device=device)
    y = x.new_tensor([[0., 0.], [8., -8.]])
    drop = x.new_tensor([[-.5, 1.2], [.3, .3]])
    pitch = x.new_tensor([[0., 0.], [1.5, -1.5]])
    joints = leg_ik(x, y, drop, pitch)
    for q, (lo, hi) in zip(joints, [(-3.14, 2.53), (0., 2.05), (-.87, .52), (-.43, .43)]):
        assert torch.isfinite(q).all()
        assert torch.all((q >= lo - 1e-6) & (q <= hi + 1e-6))
    torch.testing.assert_close(joints[1][0], x.new_tensor([2.05, 0.]))
    torch.testing.assert_close(joints[3][1], x.new_tensor([.43, -.43]))
