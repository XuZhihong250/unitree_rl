"""V3 final-state checks and batched command tracking, independent of Isaac Sim."""

import torch


class V3Metrics:
    """Record once after Episodes.update and read terminal metrics before reset."""

    def __init__(self, count, device, stage, dt):
        self.stage = stage
        self.dt = dt
        self._anchor = torch.zeros(count, 2, device=device)
        self._fields = {}
        for name in ("ticks", "speed_sum", "yaw_sum", "command_m", "pushes",
                     "stop_drift_m", "stop_s", "end_steady_s", "progress_m"):
            self._fields[name] = torch.zeros(count, device=device)
            setattr(self, name, self._fields[name])

    def reset(self, ids, spawn_xy):
        self._anchor[ids] = spawn_xy
        for buf in self._fields.values():
            buf[ids] = 0.

    def record(self, motion, episodes, command, local_velocity, yaw_rate, pushed):
        """Commands and measured XY velocities must share the robot heading frame."""
        self.ticks += 1
        self.speed_sum += (local_velocity - command[:, :2]).norm(dim=1)
        self.yaw_sum += (yaw_rate - command[:, 2]).abs()
        self.command_m += self.dt * command[:, 0].clamp_min(0.)
        self.pushes += pushed
        self.progress_m.copy_(episodes.best_x - episodes.spawn_x)

        # Remember the pose just before the first stopped tick, including any
        # displacement during that tick. A new walking bout clears prior drift.
        stopped = command[:, 0].abs() < .01
        xy = motion.root[:, :2]
        self._anchor.copy_(torch.where(stopped[:, None], self._anchor, xy))
        drift = (xy - self._anchor).norm(dim=1)
        self.stop_drift_m.copy_(torch.where(stopped, torch.maximum(drift, self.stop_drift_m), 0.))
        if self.stage in ("balance", "walk"):
            self.stop_s.copy_(torch.where(stopped, self.stop_s + self.dt, 0.))
            self.end_steady_s.copy_(torch.minimum(self.stop_s, episodes.steady))
        else:
            # The current hold already requires both feet on the destination.
            self.end_steady_s.copy_(episodes.hold)

    def metrics(self, ids, failed):
        """Score the final second. Any fall or lane exit cancels prior success."""
        ticks = self.ticks[ids].clamp_min(1.)
        speed = self.speed_sum[ids] / ticks
        yaw = self.yaw_sum[ids] / ticks
        distance = self.command_m[ids]
        drift = self.stop_drift_m[ids]
        end = self.end_steady_s[ids]
        success = ~failed & (end >= 1. - 1e-5)
        if self.stage == "balance":
            success &= drift < .15
        elif self.stage == "walk":
            success &= (distance > 0.) & (self.progress_m[ids] >= .5 * distance)
            success &= (speed <= .18) & (yaw <= .35)
        return {
            "final_success": success.float(),
            "end_steady_s": end,
            "survived": (~failed).float(),
            "speed_error": speed,
            "yaw_error": yaw,
            "command_m": distance,
            "pushes": self.pushes[ids],
            "stop_drift_m": drift,
        }
