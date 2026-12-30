"""Free-base standing and walking drills, independent of Isaac Sim.

Times are per-environment episode seconds. Commands are in the robot's
heading frame. A push is an instantaneous horizontal change in world velocity.
"""

import math

import torch

from .balance import RAMP_S, SETTLE_S

DURATIONS = {"balance": 10., "walk": 16.}
# For balance, start scoring the final recovery after the last disturbance.
FINAL_STOP_S = {"balance": 7.5, "walk": 13.2}
PUSH_TIMES = {"balance": (2.4, 4., 5.6, 7.2), "walk": (2.8, 5., 9.4, 11.8)}


class Drills:
    """Sample training trials on reset. Evaluation trials depend only on lane ID."""

    def __init__(self, count, device, stage, training, push_scale=1.0, paired=False):
        if stage not in DURATIONS:
            raise ValueError("Drills expects a balance or walk stage")
        if not math.isfinite(push_scale) or push_scale < 0:
            raise ValueError("push_scale must be finite and nonnegative")
        self.stage = stage
        self.training = training
        self.paired = paired
        self.count = count
        self.device = device
        self.push_scale = push_scale
        self._times = torch.tensor(PUSH_TIMES[stage], device=device)
        self._directions = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], device=device)
        self._events = torch.arange(4, device=device)
        self._push_at = torch.empty(count, 4, device=device)
        self._impulses = torch.empty(count, 4, 2, device=device)
        self._starts = torch.empty(count, 2, device=device)
        self._ends = torch.empty_like(self._starts)
        self._targets = torch.empty(count, 2, 5, device=device)
        self.reset(torch.arange(count, device=device))

    def reset(self, ids):
        """Change only the specified trials, even when lanes reset asynchronously."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
        n = ids.numel()
        if self.training:
            offset = torch.randint(4, (n,), device=self.device)
            self._push_at[ids] = self._times + torch.empty(n, 4, device=self.device).uniform_(-.16, .16)
            strength = torch.empty(n, 4, 1, device=self.device).uniform_(.4, 1.25)
        else:
            offset = torch.zeros_like(ids) if self.paired else ids
            self._push_at[ids] = self._times
            strength = 1.
        direction = self._directions[(offset[:, None] + self._events) % 4]
        base = .05 if self.stage == "balance" else .06
        self._impulses[ids] = direction * strength * (base * self.push_scale)
        if self.stage == "balance":
            return

        self._starts[ids, 0] = SETTLE_S
        self._ends[ids, 1] = FINAL_STOP_S["walk"]
        if self.training:
            # Leave a full stop between bouts. Train straight and turning trials.
            self._ends[ids, 0] = torch.empty(n, device=self.device).uniform_(5.8, 6.5)
            self._starts[ids, 1] = torch.empty(n, device=self.device).uniform_(7.6, 8.)
            turning = torch.rand(n, 2, device=self.device) < .65
            self._targets[ids, :, 0] = torch.empty(n, 2, device=self.device).uniform_(.12, .38)
            self._targets[ids, :, 1] = turning * torch.empty(n, 2, device=self.device).uniform_(-.08, .08)
            self._targets[ids, :, 2] = turning * torch.empty(n, 2, device=self.device).uniform_(-.35, .35)
            self._targets[ids, :, 3] = torch.empty(n, 2, device=self.device).uniform_(.02, .07)
            self._targets[ids, :, 4] = torch.empty(n, 2, device=self.device).uniform_(-.04, .04)
        else:
            self._ends[ids, 0] = 6.2
            self._starts[ids, 1] = 7.8
            self._targets[ids, 0] = self._targets.new_tensor([.20, 0., 0., .035, 0.])
            self._targets[ids, 1] = self._targets.new_tensor([.30, .04, .20, .05, 0.])
            self._targets[ids, 1, 1:3] *= (1 - 2 * (offset % 2))[:, None]

    def _time(self, time_s):
        return torch.as_tensor(time_s, device=self.device, dtype=torch.float32).reshape(-1).expand(self.count)

    def command(self, time_s):
        """Return [forward, lateral, yaw rate, swing clearance, placement bias]."""
        if self.stage == "balance":
            return self._targets.new_zeros(self.count, 5)
        time = self._time(time_s)[:, None]
        ramp = (torch.minimum(time - self._starts, self._ends - time) / RAMP_S).clamp(0., 1.)
        # A two-second S turn during each plateau returns the requested heading
        # to its starting value. Limit drift across the finite training lane.
        phase = (time - (self._starts + self._ends) * .5).clamp(-1., 1.)
        turn = (phase * math.pi).sin() * (phase.abs() < 1.)
        command = (self._targets * ramp[:, :, None]).sum(1)
        command[:, 1:3] *= turn.sum(1, keepdim=True)
        # Clearance describes the apex of the swing, even during acceleration.
        command[:, 3] = (self._targets[:, :, 3] * (ramp > 0.)).sum(1)
        return command

    def push(self, time_s, dt):
        """Return [N, 2] delta-v in m/s. Call once per control tick, before stepping."""
        if self.push_scale == 0:
            return self._impulses.new_zeros(self.count, 2)
        # Match tick numbers rather than comparing seconds for exact equality.
        tick = (self._time(time_s)[:, None] / dt).round()
        fired = tick == (self._push_at / dt).round()
        return (self._impulses * fired[:, :, None]).sum(1)
