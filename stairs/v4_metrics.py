"""Physical gait events and stage-specific end-of-episode checks for H1 V4."""

import torch

from .metrics import V3Metrics
from .stages import V4_FLAT


REPORT = ("quality", "left_steps", "right_steps", "alternating_steps",
          "left_clearance_m", "right_clearance_m", "single_support_ratio",
          "double_support_ratio", "transfer", "slip_m", "first_support_s", "first_foot")


class V4Metrics(V3Metrics):
    """Support ratios and peak sole clearances use active movement ticks.

    Standing uses the full episode. Slip integrates the load-weighted speed of
    touching sole corners throughout the episode, including the final stop.
    """

    def __init__(self, count, device, stage, dt):
        super().__init__(count, device, stage, dt)
        for name in ("single", "double", "samples", "transfer_sum", "slip_m", "first_s",
                     "best_first_s", "alternating", "net_x"):
            self._fields[name] = torch.zeros(count, device=device)
        for name in ("counts", "peak", "air_s", "land_s"):
            self._fields[name] = torch.zeros(count, 2, device=device)
        for name in ("armed", "last_foot"):
            self._fields[name] = torch.zeros(count, 2, device=device, dtype=torch.bool)
        self._fields["first_left"] = torch.zeros(count, device=device, dtype=torch.bool)
        for name, buf in self._fields.items():
            setattr(self, name, buf)

    def record(self, motion, episodes, command, local_velocity, yaw_rate, pushed,
               clearance, slip, load, swing, active, first_support):
        """Return newly landed steps [N, 2]. The plan alone cannot score a step."""
        super().record(motion, episodes, command, local_velocity, yaw_rate, pushed)
        self.net_x.copy_(motion.root[:, 0] - episodes.spawn_x)
        if self.stage in V4_FLAT:
            # Marching has zero commanded forward velocity even during a step.
            self.stop_s.copy_(torch.where(active, 0., self.stop_s + self.dt))
            self.end_steady_s.copy_(torch.minimum(self.stop_s, episodes.steady))
            self._anchor.copy_(torch.where(active[:, None], motion.root[:, :2], self._anchor))
            self.stop_drift_m.masked_fill_(active, 0.)

        contact = motion.contact
        sample = active | (self.stage == "v4_stand")
        self.samples += sample
        self.single += sample & (contact[:, 0] ^ contact[:, 1])
        self.double += sample & contact.all(1)
        # Average load on the planned support foot. Flight contributes zero.
        self.transfer_sum += (load * (contact & ~swing)).sum(1) * sample
        self.slip_m += self.dt * (load * slip * contact).sum(1)

        # Reject foot chatter, simultaneous flight and uncommanded spawn drops.
        supported = (contact & (load > .55)).flip(1)
        free = active[:, None] & ~contact & supported
        self.peak.copy_(torch.maximum(self.peak, torch.where(free, clearance, 0.)))
        high = free & (clearance >= .015)
        self.air_s.copy_(torch.where(high, self.air_s + self.dt, 0.))
        self.armed |= self.air_s >= .04 - 1e-6
        self.armed &= contact | supported
        planted = self.armed & contact & (load >= .10)
        self.land_s.copy_(torch.where(planted, self.land_s + self.dt, 0.))
        landed = self.land_s >= .04 - 1e-6
        self.armed &= ~landed
        self.counts += landed
        self.alternating += (landed & ~self.last_foot).any(1)
        self.last_foot.copy_(torch.where(landed.any(1, keepdim=True), landed, self.last_foot))

        # Require continuous loading on the same foot, even if both have crossed.
        left = load[:, 0] > load[:, 1]
        duration = torch.where(left == self.first_left, self.first_s, 0.) + self.dt
        self.first_s.copy_(torch.where(first_support, duration, 0.))
        self.first_left.copy_(left)
        self.best_first_s.copy_(torch.maximum(self.best_first_s, self.first_s))
        return landed

    def metrics(self, ids, failed):
        result = super().metrics(ids, failed)
        stable = result["end_steady_s"]
        success = stable >= 1. - 1e-5
        first = self.best_first_s[ids]
        first_ok = first >= .20 - 1e-5
        samples = self.samples[ids].clamp_min(1.)
        single = self.single[ids] / samples
        counts = self.counts[ids]
        alternate = self.alternating[ids]
        balanced = counts.amin(1)
        # Repeating one leg or shuffling the soles cannot earn full gait credit.
        gait = (alternate / 6.).clamp_max(1.) * (single / .20).clamp_max(1.)
        hold = stable.clamp(0., 1.)
        if self.stage == "v4_stand":
            drift = result["stop_drift_m"]
            success &= drift < .15
            quality = hold * (1. - drift / .30).clamp_min(0.)
        elif self.stage in ("v4_march", "v4_walk"):
            success &= (balanced >= 3) & (alternate >= 6)
            quality = gait * (.7 + .3 * hold)
            if self.stage == "v4_walk":
                # Require sustained, supported forward progress at the finish.
                distance = torch.minimum(self.net_x[ids], self.progress_m[ids])
                success &= distance >= 1.
                quality *= distance.clamp(0., 1.)
        elif self.stage == "v4_step":
            success = first_ok
            quality = (.3 + .7 * (first / .20).clamp_max(1.)) * gait
        else:
            quality = gait * (.4 + .6 * hold)
        mean_slip = self.slip_m[ids] / (self.ticks[ids].clamp_min(1.) * self.dt)
        quality *= torch.exp(-3. * mean_slip) * (.5 + .5 * result["survived"])
        result.update(
            final_success=(success & ~failed).float(), quality=quality.clamp(0., 1.),
            left_steps=counts[:, 0], right_steps=counts[:, 1], alternating_steps=alternate,
            left_clearance_m=self.peak[ids, 0], right_clearance_m=self.peak[ids, 1],
            single_support_ratio=single, double_support_ratio=self.double[ids] / samples,
            transfer=self.transfer_sum[ids] / samples, slip_m=self.slip_m[ids],
            first_support_s=first, first_foot=first_ok.float(),
        )
        return result
