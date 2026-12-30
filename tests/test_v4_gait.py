import torch

from stairs.task import Courses
from stairs.v4_gait import ACTIONS, Gait, IDLE, LAND, SHIFT, SWING, TRANSFER, landing, surface_at, tread


def test_rough_surface_and_block_top_agree_with_mesh():
    course = Courses(123, 2, 2, "cpu", "v4_full")
    course.assign(torch.arange(2), torch.tensor([1, 5]), torch.tensor([0, 1]))
    x = course.strip[:, 1:10, 0]
    at_left = surface_at(course, x, -course.half_width[:, None].expand_as(x))
    at_right = surface_at(course, x, course.half_width[:, None].expand_as(x))
    torch.testing.assert_close(at_left, course.strip[:, 1:10, 1])
    torch.testing.assert_close(at_right, course.strip[:, 1:10, 2])
    boxes = course.boxes
    torch.testing.assert_close(surface_at(course, boxes[:, :, 0], boxes[:, :, 1])[1], boxes[1, :, 4])


def test_both_feet_target_same_tread_before_next_riser():
    # A sharp change in policy cannot move a latched endpoint over the next edge.
    stairs = torch.tensor([[[.6, .04], [.91, .08], [100., -10.]]]).expand(3, -1, -1)
    start = torch.tensor([[.15, .1, .062], [.24, .1, .062], [.36, -.1, .062]])
    stance = torch.tensor([[.32, -.1, .062], [.39, -.1, .062], [.711, .1, .102]])
    end = landing(start, stance, torch.tensor([1., 1., -1.]), torch.ones(3, ACTIONS), stairs, False)
    assert end[0, 0] + .19 < .60
    assert (end[1:, 0] - .09 >= .60).all()
    assert (end[1:, 0] + .19 < .91).all()
    torch.testing.assert_close(end[:, 2], torch.tensor([.062, .102, .102]))
    x = torch.tensor([[.59, .60, 1.1]]).expand(3, -1)
    torch.testing.assert_close(tread(x, stairs), torch.tensor([[0., .04, .08]]).expand(3, -1))


def test_uphill_requires_continuous_load_at_expected_landing():
    g = Gait(2, "cpu", .02, False)
    g.reset(torch.arange(2), True)
    g.mode.fill_(TRANSFER)
    g.lifted.fill_(True)
    g.start[:, 2] = .062
    g.end[:] = torch.tensor([.72, .10, .102])
    feet = torch.tensor([[[.72, .10, .102], [.38, -.10, .062]]]).repeat(2, 1, 1)
    feet[1, 0, 0] = .58  # collision on the wrong side of the edge
    for _ in range(9):
        g.update(torch.ones(2, dtype=torch.bool), feet, torch.ones(2, 2, dtype=torch.bool),
                 torch.tensor([[.65, .35]]).expand(2, -1), torch.zeros(2, ACTIONS),
                 torch.tensor([[[.60, .04]]]).expand(2, -1, -1))
    assert g.left.all()
    g.update(torch.ones(2, dtype=torch.bool), feet, torch.ones(2, 2, dtype=torch.bool),
             torch.tensor([[.65, .35]]).expand(2, -1), torch.zeros(2, ACTIONS),
             torch.tensor([[[.60, .04]]]).expand(2, -1, -1))
    assert g.left.tolist() == [False, True]


def test_must_transfer_load_then_land_and_partial_reset():
    g = Gait(2, "cpu", .02, False)
    g.reset(torch.arange(2), torch.tensor([True, False]))
    feet = torch.tensor([[[0., .1, .062], [0., -.1, .062]]]).expand(2, -1, -1)
    contact = torch.ones(2, 2, dtype=torch.bool)
    load = torch.full((2, 2), .5)
    correction = torch.zeros(2, ACTIONS)
    stairs = torch.tensor([[[100., -10.]]]).expand(2, -1, -1)

    def tick(n=1):
        for _ in range(n):
            g.update(torch.ones(2, dtype=torch.bool), feet, contact, load, correction, stairs)

    tick(20)
    assert g.mode.tolist() == [SHIFT, SHIFT]
    load[0] = torch.tensor([.2, .8])
    tick()
    assert g.mode[0] == SHIFT
    tick()
    assert g.mode.tolist() == [SWING, SHIFT]
    endpoint = g.end[0].clone()
    correction.fill_(1.)
    contact[0, 0] = False
    tick(20)
    assert g.mode[0] == LAND
    torch.testing.assert_close(g.end[0], endpoint)
    contact[0, 0] = True
    load[0] = .5
    tick(2)
    assert g.mode[0] == TRANSFER and g.completed[0]
    tick(6)
    assert g.mode[0] == IDLE and not g.left[0]
    g.reset(torch.tensor([1]), True)
    assert g.left[1] and g.mode[1] == IDLE and not g.end[1].any()
    torch.testing.assert_close(g.end[0], endpoint)
