"""Course selection and per-environment mastery, independent of the simulator."""

import torch


class StageCurriculum:
    """Per-environment difficulty with regular practice on easier terrain.

    A signed streak counts successes (+) or failures (-) on the main level.
    V3 alternates flat ground and the previous level every fifth reset. V3.1
    keeps flat, ramp and low-step experience in every normal training batch.
    V4 single-step stages keep one lane per height plus two adaptive learners
    per eight environments. Practice results never change learner streaks.
    """

    # Starting level and maximum level in automatic mode.
    LIMITS = {"balance": (0, 0), "walk": (0, 0), "terrain": (0, 5), "residual": (2, 5),
              "stairs": (2, 3), "full": (3, 5),
              "v4_stand": (0, 0), "v4_march": (0, 0), "v4_walk": (0, 0),
              "v4_step": (2, 5), "v4_climb": (2, 5), "v4_stairs": (2, 3), "v4_full": (3, 5)}
    # Nonnegative numbers are fixed practice levels. -1 follows mastery.
    _single_mix = (0, 1, 3, -1, 2, 4, 5, -1)
    _mixes = {"residual": (0, 1, 2, -1), "v4_step": _single_mix, "v4_climb": _single_mix}
    _min_lanes = 4  # flat, low and medium practice plus the first learner
    _buffers = ("level", "mastery", "history", "turn")

    def __init__(self, count, device, stage, level=None):
        if stage not in self.LIMITS:
            raise ValueError(f"Unknown curriculum stage: {stage}")
        initial, self.limit = self.LIMITS[stage]
        if level is not None and (not 0 <= level <= 5 or (self.limit == 0 and level != 0)):
            raise ValueError(f"Invalid fixed level {level} for {stage}.")
        self.stage = stage
        self.fixed = level is not None or self.limit == 0
        self.level = torch.full((count,), initial if level is None else level,
                                device=device, dtype=torch.long)
        self.mastery = self.level.clone()
        self.history = torch.zeros_like(self.level)
        lanes = torch.arange(count, device=device)
        self._mix = None
        if stage in self._mixes and not self.fixed:
            self._mix = torch.tensor(self._mixes[stage], device=device)
            # Tiny batches start on a learner and rotate roles across episodes.
            self.turn = (lanes - int(count < self._min_lanes)) % len(self._mix)
            role = self._mix[self.turn]
            self.level.copy_(torch.where(role < 0, self.mastery, role))
            if count >= self._min_lanes:
                self.mastery.copy_(self.level)
        else:
            # Stagger practice even when the whole batch resets together.
            self.turn = lanes % 10

    def update(self, ids, success):
        if self.fixed:
            return
        main = self.mastery[ids]
        previous = self.history[ids]
        streak = torch.where(success.bool(), previous.clamp_min(0) + 1, previous.clamp_max(0) - 1)
        active = self._mix[self.turn[ids]] < 0 if self._mix is not None else self.level[ids] == main
        streak = torch.where(active, streak, previous)
        up, down = streak >= 2, streak <= -3
        main = (main + up.long() - down.long()).clamp(0, self.limit)
        self.history[ids] = torch.where(up | down, 0, streak)
        if self._mix is not None:
            minimum = 2 if self.stage == "residual" else 1
            self.mastery[ids] = torch.where(active, main.clamp_min(minimum), self.mastery[ids])
            if self.level.numel() < self._min_lanes:
                self.turn[ids] = (self.turn[ids] + 1) % len(self._mix)
            role = self._mix[self.turn[ids]]
            self.level[ids] = torch.where(role < 0, self.mastery[ids], role)
            return
        self.mastery[ids] = main
        turn = (self.turn[ids] + 1) % 10
        self.turn[ids] = turn
        sampled = torch.where(turn == 5, (main - 1).clamp_min(0), main)
        self.level[ids] = torch.where(turn == 0, 0, sampled)

    def snapshot(self):
        state = {name: getattr(self, name).to("cpu", copy=True) for name in self._buffers}
        return dict(state, stage=self.stage, fixed=self.fixed)

    def restore(self, saved):
        if self.fixed:
            return
        if saved["stage"] != self.stage:
            raise ValueError("Only restore a curriculum when resuming the same stage.")
        self.fixed = saved["fixed"]
        n = self.level.numel()
        old_n = len(saved["level"])
        if self._mix is not None and not self.fixed and old_n != n:
            # Uniform subsampling could pick only flat lanes. Preserve the new
            # mix and transfer whole adaptive records between learner lanes.
            def learners(turn):
                if len(turn) < self._min_lanes:
                    return torch.arange(len(turn))
                return torch.where(self._mix.cpu()[turn.cpu()] < 0)[0]

            src, dst = learners(saved["turn"]), learners(self.turn)
            matched = src[torch.arange(len(dst)) * len(src) // len(dst)]
            for name in ("mastery", "history"):
                buf = getattr(self, name)
                buf[dst] = saved[name][matched].to(buf.device)
            role = self._mix[self.turn]
            self.level.copy_(torch.where(role < 0, self.mastery, role))
            return
        # Evenly subsample or repeat entire environment records on batch resizing.
        index = torch.arange(n) * old_n // n
        for name in self._buffers:
            getattr(self, name).copy_(saved[name][index])
