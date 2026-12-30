"""Batched, contact-gated step planning in lane coordinates. All lengths in m."""

import torch

from .balance import SOLE
from .v4_kinematics import swing_path

IDLE, SHIFT, SWING, LAND, TRANSFER = range(5)
# Position is relative to the hip pitch centre. Roll also rotates the 115 mm hip link.
HIP_X, HIP_Y, HIP_Z = .039468, .20286, .1742
NEUTRAL_X = -.048
HALF_WIDTH = .105
DROP = .777
ACTIONS = 9


def tread(x, stairs):
    """Height of the last riser behind each query. Padded rows have z=-10."""
    edge, height = stairs.unbind(-1)
    shape = x.shape
    flat = x.reshape(len(stairs), -1)
    levels = (flat[:, :, None] >= edge[:, None]).sum(-1)
    return torch.where(levels > 0, height.gather(1, (levels - 1).clamp_min(0)), 0.).reshape(shape)


def surface_at(course, x, y):
    """Simulation map height at sole, edge and landing queries. Coordinates are lane-local."""
    z = tread(x, course.stairs)
    if not hasattr(course, "strip"):
        return z
    shape = x.shape
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
    sx, left, right = course.strip.unbind(-1)
    i = ((x[..., None] > sx[:, None]).sum(2) - 1).clamp(0, sx.shape[1] - 2)
    x0, x1 = sx.gather(1, i), sx.gather(1, i + 1)
    u = ((x - x0) / (x1 - x0).clamp_min(1e-5)).clamp(0., 1.)
    v = (.5 + y / (2. * course.half_width[:, None])).clamp(0., 1.)
    # Two triangles share the diagonal from (0,0) to (1,1).
    floor = (left.gather(1, i) * (1. - torch.maximum(u, v))
             + right.gather(1, i + 1) * torch.minimum(u, v)
             + right.gather(1, i) * (v - u).relu() + left.gather(1, i + 1) * (u - v).relu())
    floor = torch.where(z.reshape_as(floor) > 0., z.reshape_as(floor), floor)
    bx, by, hw, hd, top = course.boxes[:, None].unbind(-1)
    on = ((x[..., None] - bx).abs() <= hw) & ((y[..., None] - by).abs() <= hd)
    return torch.where(on, top, floor[..., None]).amax(2).reshape(shape)


def landing(start, stance, side, correction, stairs, march, course=None, capture=None):
    """Leave heel and toe margins. A trailing foot joins the leading foot on the tread."""
    length, width, _, _, _, _, placement, lateral, _ = correction.unbind(1)
    end_x = stance[:, 0] + .031 + .025 * length
    if capture is not None:
        end_x = end_x + capture
    edge, height = stairs.unbind(-1)
    ahead = (edge > start[:, :1] - .05) & (height > 0.)
    first = edge.masked_fill(~ahead, 100.).amin(1)
    # Approach the lip with toes clear. Cross only within reach of the stance ankle.
    cross = (first - stance[:, 0] < .248) & (first < 99.)
    next_edge = edge.masked_fill(edge <= first[:, None], 100.).amin(1)
    on_step = torch.minimum(first + .121 + .017 * placement, next_edge - .195)
    end_x = torch.where(cross, on_step, torch.minimum(end_x, first - .206))
    end_y = stance[:, 1] + side * (2. * HALF_WIDTH + .032 * width) + .035 * lateral
    end_z = (tread(end_x, stairs) if course is None else surface_at(course, end_x, end_y)) + SOLE
    if march:
        end_x = start[:, 0] + .012 * placement
        end_y = start[:, 1] + .012 * lateral
        end_z = torch.full_like(end_x, SOLE)
    return torch.stack((end_x, end_y, end_z), dim=1)


def smooth(p):
    x = p.clamp(0., 1.)
    return x * x * (3. - 2. * x)


class Gait:
    """Touchdown must be observed before support is exchanged. Never advance on a timer alone."""

    def __init__(self, count, device, dt, march):
        self.dt, self.march = dt, march
        self.mode = torch.zeros(count, device=device, dtype=torch.long)
        self.left = torch.zeros(count, device=device, dtype=torch.bool)
        self.side = torch.tensor([[1., -1.]], device=device)
        self.t = torch.zeros(count, device=device)
        self.params = torch.zeros(count, ACTIONS, device=device)
        self.start = torch.zeros(count, 3, device=device)
        self.end = torch.zeros_like(self.start)
        self.path = torch.zeros_like(self.end)
        self.duration = torch.zeros_like(self.t)
        self.height = torch.zeros_like(self.t)
        self.lifted = torch.zeros_like(self.left)
        self.completed = torch.zeros_like(self.left)
        self.ready = torch.zeros_like(self.t)
        self.phase = torch.zeros_like(self.t)
        self.shift = torch.zeros_like(self.t)
        self.preload = torch.zeros_like(self.t)

    def reset(self, ids, lead):
        self.left[ids] = lead
        for buf in (self.mode, self.t, self.start, self.end, self.path, self.params, self.duration,
                    self.height, self.ready, self.phase, self.lifted, self.completed, self.shift, self.preload):
            buf[ids] = 0

    @property
    def swing(self):
        return torch.stack((self.left, ~self.left), dim=1)

    def update(self, request, feet, contact, load, correction, stairs, course=None, capture=None):
        self.t += self.dt
        swing = self.swing
        support = (load * ~swing).sum(1)
        stance_down = (contact & ~swing).any(1)
        down = (contact & swing).any(1)
        preparing = self.mode == SHIFT
        moving = self.mode == SWING
        landing_now = self.mode == LAND
        transfer = self.mode == TRANSFER
        self.lifted |= moving & ~down & stance_down
        # Require two consecutive readings before takeoff or touchdown.
        approved = preparing & stance_down & (support > .65) & (self.t >= .12)
        planted = landing_now & down & (support < .85)
        # For an ascent, wait for the leading foot on the higher surface.
        # A toe strike against the vertical face must not release the rear foot.
        uphill = (self.end[:, 2] - self.start[:, 2]) > .002
        bearing = (transfer & down & (support <= .45) & self.lifted
                   & ((feet[..., 0] * swing).sum(1) >= self.end[:, 0] - .035)
                   & (((feet[..., 2] * swing).sum(1) - self.end[:, 2]).abs() < .035))
        self.ready.copy_(torch.where(approved | planted | bearing, self.ready + self.dt, 0.))
        takeoff = approved & (self.ready >= .039)
        touchdown = planted & (self.ready >= .039)
        end_swing = moving & (self.t >= self.duration)
        self.completed.copy_(touchdown & self.lifted)
        exchange = transfer & (self.t >= .10) & down & (support < .65)
        exchange &= ~uphill | (self.ready >= .20 - 1e-5)
        # Return to a double-support posture if transfer stalls. Retry the same leg.
        retry = (preparing & (self.t > .85)) | (landing_now & (self.t > .40)) | (transfer & (self.t > .65))
        start = (self.mode == IDLE) & request & down & stance_down & (self.t >= .10)
        self.left ^= exchange
        for event, to in ((start, SHIFT), (takeoff, SWING), (end_swing, LAND),
                          (touchdown, TRANSFER), (exchange | retry, IDLE)):
            self.mode.masked_fill_(event, to)
        changed = start | takeoff | end_swing | touchdown | exchange | retry
        self.t.masked_fill_(changed, 0.)
        self.ready.masked_fill_(changed, 0.)
        self.lifted.masked_fill_(start, False)

        # Latch geometry and timing, even if the policy changes halfway through the step.
        swing_xyz = torch.where(self.left[:, None], feet[:, 0], feet[:, 1])
        stance_xyz = torch.where(self.left[:, None], feet[:, 1], feet[:, 0])
        side = self.left.float() * 2. - 1.
        end = landing(swing_xyz, stance_xyz, side, correction, stairs, self.march, course, capture)
        self.start.copy_(torch.where(takeoff[:, None], swing_xyz, self.start))
        self.end.copy_(torch.where(takeoff[:, None], end, self.end))
        self.params.copy_(torch.where(takeoff[:, None], correction, self.params))
        dist = (self.end - self.start).abs()
        self.duration.copy_((.255 if self.march else .242) + .30 * dist[:, 0].clamp_max(.45)
                            + .45 * dist[:, 2] + .03 * self.params[:, 3])
        self.height.copy_(.043 + .015 * self.params[:, 2] + .15 * dist[:, 2])
        moving = self.mode == SWING
        after = (self.mode == LAND) | (self.mode == TRANSFER)
        self.phase.copy_(torch.where(moving, (self.t / self.duration).clamp_max(1.), after.float()))
        self.path.copy_(swing_path(self.start, self.end, self.phase, self.height))
        # Positive shift moves COM to the left. Smoothly return over both feet at landing.
        preparing = self.mode == SHIFT
        ramp = smooth(self.t / (.23 + .06 * correction[:, 5]))
        amount = torch.where(preparing, ramp, moving * (1. - smooth((self.phase - .32) / .68)))
        self.shift.copy_(-side * amount * ((.050 if self.march else .057) + .010 * correction[:, 4]))
        self.preload.copy_(preparing * .009 * smooth((self.t - .27) / .24))
