"""Batched task rules in course-local metres. No Isaac or renderer dependency."""

from dataclasses import dataclass

import torch

from .balance import SETTLE_S, SOLE, hold_checks
from .terrain import MAX_STEPS, SPAWN_EDGE, layouts


@dataclass
class Motion:
    root: torch.Tensor        # [N,3] pelvis position relative to this lane's origin
    feet: torch.Tensor        # [N,2,3] ankle positions in the same frame
    contact: torch.Tensor     # [N,2] upward support forces above threshold
    up: torch.Tensor          # cosine between pelvis up and world up
    velocity: torch.Tensor    # [N,3] world linear velocity
    spin: torch.Tensor        # [N] norm of angular velocity
    slide: torch.Tensor       # [N,2] horizontal foot speeds


class Courses:
    """Keep collision metadata and all episode lookups on the simulation device."""

    def __init__(self, seed, cols, count, device, stage=None):
        catalog = [c for row in layouts(seed, cols, stage=stage) for c in row]
        self.cols = cols
        self._catalog = {}
        for key in ("top_x", "top_z", "end_x", "mid_x", "mid_end_x", "mid_z", "half_width"):
            self._catalog[key] = torch.tensor([getattr(c, key) for c in catalog], device=device,
                                              dtype=torch.float32)
        stairs = [list(c.steps) + [(100., -10.)] * (MAX_STEPS - len(c.steps)) for c in catalog]
        self._catalog["stairs"] = torch.tensor(stairs, device=device, dtype=torch.float32)
        if stage in ("v4_stairs", "v4_full"):
            # The approach is a strip of sloped quads. Keep the same vertices
            # as the collision mesh, including flat lanes and the padded tail.
            rough = []
            blocks = []
            for c in catalog:
                strip = [(.7, 0., 0.), *c.rough, (100., 0., 0.)]
                rough.append(strip + [(100., 0., 0.)] * (11 - len(strip)))
                boxes = [(b.x, b.y, .5 * b.length, .5 * b.width, c.mid_z + b.height) for b in c.blocks]
                blocks.append(boxes + [(100., 0., 0., 0., -10.)] * (2 - len(boxes)))
            self._catalog["strip"] = torch.tensor(rough, device=device, dtype=torch.float32)
            self._catalog["boxes"] = torch.tensor(blocks, device=device, dtype=torch.float32)
        for key, values in self._catalog.items():
            setattr(self, key, values[:1].expand(count, *values.shape[1:]).clone())

    def assign(self, ids, level, variant):
        index = level * self.cols + variant
        for key, values in self._catalog.items():
            getattr(self, key)[ids] = values[index]

    def outside(self, root):
        return ((root[:, 0] < SPAWN_EDGE + 0.1) | (root[:, 0] > self.end_x - 0.1)
                | (root[:, 1].abs() > self.half_width - 0.06) | (root[:, 2] < -0.1))

    def target(self, root):
        # Steer into the platform interior and decelerate ahead of the far edge.
        return torch.stack((self.top_x + 0.85 - root[:, 0], -root[:, 1]), dim=1)


def fallen(up, torso_contact, clearance):
    """The minimal H1 has no pelvis collider. Measure clearance above local ground."""
    return torso_contact | (up < 0.50) | (clearance < 0.43)


class Curriculum:
    """Each robot advances after two successes in its last three attempts."""

    def __init__(self, count, device, level=None):
        self.fixed = level is not None
        self.level = torch.full((count,), level or 0, device=device, dtype=torch.long)
        self.history = torch.zeros(count, device=device, dtype=torch.long)

    def update(self, ids, success):
        if self.fixed:
            return
        bits = ((self.history[ids] << 1) | success.long()) & 7
        promote = (bits & (bits - 1)) != 0
        self.level[ids] = (self.level[ids] + promote.long()).clamp_max(5)
        self.history[ids] = torch.where(promote, 0, bits)

    def snapshot(self):
        return {"level": self.level.to("cpu", copy=True), "history": self.history.to("cpu", copy=True),
                "fixed": self.fixed}

    def restore(self, saved):
        if self.fixed:
            return
        self.fixed = saved["fixed"]
        # Subsample evenly on a smaller GPU, repeat on a larger one.
        n = len(self.level)
        indices = torch.arange(n) * len(saved["level"]) // n
        for name in ("level", "history"):
            getattr(self, name).copy_(saved[name][indices])


class Episodes:
    """Update exactly once per physics control step, before automatic resets."""

    def __init__(self, count, device, dt, legacy=False, diagnose=False):
        self.dt = dt
        self.legacy = legacy
        self.diagnose = diagnose
        self._fields = {}
        for key in ("best_x", "best_height", "energy", "arrival", "elapsed", "hold",
                    "best_hold", "best_step", "mid", "reached", "steady", "best_steady",
                    "start_steady", "spawn_x"):
            dtype = torch.bool if key in ("mid", "reached") else torch.float32
            self._fields[key] = torch.zeros(count, dtype=dtype, device=device)
            setattr(self, key, self._fields[key])
        if diagnose:
            for name in ("frames", "on_platform", "upright", "slow", "low_spin", "both_feet",
                         "low_slide", "stable"):
                self._fields["goal_" + name] = torch.zeros(count, device=device)

    def reset(self, ids, spawn_x):
        for buf in self._fields.values():
            buf[ids] = 0
        self.best_x[ids] = spawn_x
        self.spawn_x[ids] = spawn_x

    def update(self, course: Courses, m: Motion, failed, power):
        """Return points for this frame. Events are discrete, holding is per second."""
        self.elapsed += self.dt
        self.energy += power * self.dt
        x, y, z = m.feet.unbind(-1)
        inside = y.abs() < course.half_width[:, None] - 0.07
        support = (m.contact & inside & (m.slide < 0.45) & (m.up[:, None] > 0.80)
                   & ~failed[:, None])
        # Ankle origin is above the sole. Match x AND height of the actual tread.
        surface_z = z - (0.065 if self.legacy else SOLE)
        steps = (x[..., None] >= course.stairs[:, None, :, 0] + 0.015).sum(-1)
        floor = course.stairs[:, :, 1].gather(1, (steps - 1).clamp_min(0))
        planted = support & (steps > 0) & ((surface_z - floor).abs() < 0.055)
        step = torch.where(planted, steps, 0).amax(1)
        new_step = step > self.best_step
        self.best_step.copy_(torch.maximum(self.best_step, step))
        self.best_height.copy_(torch.maximum(self.best_height, torch.where(planted, floor, 0.).amax(1)))

        def on_platform(start, end, height):
            feet_on = (support & (x > start[:, None] + 0.09) & (x < end[:, None] - 0.14)
                       & ((surface_z - height[:, None]).abs() < 0.055))
            return (feet_on.all(1) & (m.root[:, 2] - height > 0.77) & (m.up > 0.90)
                    & (m.root[:, 0] > start) & (m.root[:, 0] < end))

        landing = (course.mid_x >= 0) & on_platform(course.mid_x, course.mid_end_x, course.mid_z)
        first_mid = landing & ~self.mid
        self.mid |= landing
        top = on_platform(course.top_x, course.end_x, course.top_z)
        first_top = top & ~self.reached
        self.arrival.copy_(torch.where(first_top, self.elapsed, self.arrival))
        self.reached |= top

        checks = hold_checks(m.up, m.velocity.norm(dim=1), m.spin, m.contact, m.slide)
        calm = (checks["upright"] & checks["slow"] & checks["low_spin"]
                & checks["both_feet"] & checks["low_slide"])
        quiet = calm & support.all(1) & (m.root[:, 2] - surface_z.amax(1) > 0.77)
        self.steady.copy_(torch.where(quiet, self.steady + self.dt, 0.))
        self.best_steady.copy_(torch.maximum(self.steady, self.best_steady))
        self.start_steady.copy_(torch.where(self.elapsed <= SETTLE_S + 1e-5,
                                            self.best_steady, self.start_steady))
        stable = top & (calm if self.legacy else quiet)
        if self.diagnose:
            # Give the policy one second to brake. Count missed conditions even
            # after it drifts away, up to the end of this particular episode.
            sample = self.reached & (self.elapsed >= self.arrival + 1.0 - 1e-5) & ~failed
            self._fields["goal_frames"] += sample
            for name, ok in dict(checks, on_platform=top, stable=stable).items():
                self._fields["goal_" + name] += sample & ok
        previously_stable = self.best_hold >= 1.0 - 1e-5
        self.hold.copy_(torch.where(stable, self.hold + self.dt, 0.))
        self.best_hold.copy_(torch.maximum(self.hold, self.best_hold))
        current = torch.minimum(m.root[:, 0], course.top_x + 0.5)
        if not self.legacy:
            # Leaning over stationary feet or kicking forward is not a step.
            planted_x = x.masked_fill(~support, -torch.inf).amax(1)
            current = torch.minimum(current, planted_x)
        progress = (current - self.best_x).clamp_min(0.) * support.any(1)
        self.best_x += progress
        if self.legacy:
            return (3.0 * progress + 2.0 * new_step + 10.0 * first_mid + 100.0 * first_top
                    + 10.0 * self.dt * stable - 50.0 * failed)
        first_hold = ~previously_stable & (self.best_hold >= 1.0 - 1e-5)
        return (3.0 * progress + 1.0 * new_step + 3.0 * first_mid + 5.0 * first_top
                + 5.0 * first_hold + 10.0 * self.dt * stable - 6.0 * failed)

    def metrics(self, ids, level, fell, outside):
        return {
            **{k: v[ids] for k, v in self._fields.items() if k.startswith("goal_")},
            "level": level[ids].float(),
            "start_balanced": (self.start_steady[ids] >= 1.0 - 1e-5).float(),
            "balance_s": self.best_steady[ids],
            "progress_m": self.best_x[ids] - self.spawn_x[ids],
            "reached": self.reached[ids].float(),
            "success": (self.best_hold[ids] >= 1.0 - 1e-5).float(),
            "hold_s": self.best_hold[ids],
            "arrival_s": self.arrival[ids],
            "height_m": self.best_height[ids],
            "steps": self.best_step[ids],
            "energy_j": self.energy[ids],
            "fall": fell[ids].float(),
            "outside": outside[ids].float(),
            "duration_s": self.elapsed[ids],
        }
