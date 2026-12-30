"""V3.1 model selection. Validation episodes never enter the PPO rollout buffer."""

import json
import math

import torch

from .curriculum import StageCurriculum


def validation_levels(count, device):
    # The first two lanes cover both retention and transfer, even on a small GPU.
    pattern = torch.tensor([0, 2, 1, 3, 0, 2, 4, 5], device=device)
    return pattern[torch.arange(count, device=device) % len(pattern)]


class Guard:
    """Protect flat walking and rank eligible policies by non-flat success."""

    def __init__(self, patience):
        self.patience = patience
        self.bad = 0
        self.best = None
        self.floor = None

    def observe(self, iteration, rates):
        flat, small = rates[0], rates[2]
        # Sparse successes higher up are valuable, but cannot buy a large
        # regression on the first step. Rates are per terrain, not per reset.
        score = sum(weight * rates.get(level, 0.) for level, weight in
                    ((1, .15), (2, .55), (3, .15), (4, .075), (5, .075)))
        record = dict(iteration=iteration, rates=rates, score=score)
        if self.best is None:
            self.floor = min(.90, flat)
            self.best = record
            return "best"
        safe = flat >= self.floor and small >= self.best["rates"][2] - .05
        if safe and score > self.best["score"] + 1e-8:
            self.best = record
            self.bad = 0
            return "best"
        serious = flat < self.floor - .20 or score < self.best["score"] - .25
        worse = not safe or score < self.best["score"] - .08
        self.bad = self.bad + 1 if worse else 0
        return "rollback" if serious or self.bad >= self.patience else "keep"


@torch.inference_mode()
def _trials(env, actor, levels):
    raw = env.unwrapped
    raw.stages.level.copy_(levels)
    raw.stages.mastery.copy_(levels)
    obs, _ = env.reset()
    if not torch.equal(raw.scene.terrain.terrain_levels, levels):
        raise RuntimeError("Validation levels do not match physical terrain.")
    results = torch.full_like(levels, -1.)
    for tick in range(1, env.max_episode_length + 1):
        action = actor(obs["policy"])
        obs, _, _, extras = env.step(action)
        if "finished" in extras:
            ids, stats = extras["finished"]
            pending = results[ids] < 0
            results[ids[pending]] = stats["final_success"][pending].long()
            if (results >= 0).all():
                break
        if tick % 300 == 0:
            print(f"[VALIDATING] tick={tick}/{env.max_episode_length}, "
                  f"finished={int((results >= 0).sum())}/{env.num_envs}")
    if (results < 0).any():
        raise RuntimeError("Incomplete validation. The candidate will not be promoted.")
    return results


@torch.inference_mode()
def validate(runner, seed):
    """Temporarily replace the curriculum and reset all lanes at a rollout boundary."""
    env = runner.env
    raw = env.unwrapped
    training = raw.stages
    actor = runner.alg.policy.actor
    device = torch.device(env.device)
    levels = validation_levels(env.num_envs, device)
    devices = [device] if device.type == "cuda" else []
    try:
        raw.stages = StageCurriculum(env.num_envs, device, "residual", level=0)
        actor.eval()
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            results = _trials(env, actor, levels)
            if env.num_envs == 1:
                step = torch.full_like(levels, 2)
                results = torch.cat((results, _trials(env, actor, step)))
                levels = torch.cat((levels, step))
        return {i: float(results[levels == i].float().mean()) for i in levels.unique().tolist()}
    finally:
        raw.stages = training
        actor.train()
        # No validation state, reward or action is used for the next update.
        env.reset()


def guarded_learn(runner, args, log_dir):
    """Measure the starting policy, then validate after complete PPO blocks."""
    env = runner.env
    best_path = log_dir / "best.pt"
    guard = Guard(args.patience)
    start = runner.current_learning_iteration
    end = start + args.max_iterations
    horizon = math.ceil(env.max_episode_length / runner.num_steps_per_env)
    # Resetting more often would prevent ANY completed successful episode.
    interval = max(horizon, args.validation_interval)
    if interval != args.validation_interval:
        print(f"[GUARD] Validation interval rounded up to one episode ({interval} updates).")
    seed = (args.seed + 7919) % (2**31)
    runner._prepare_logging_writer()
    print(f"[GUARD] interval={interval} patience={args.patience} seed={seed}")
    # The initial baseline is resumable. -1 means zero updates in a new run.
    runner.current_learning_iteration = start - 1
    completed = start
    while True:
        iteration = runner.current_learning_iteration
        rates = validate(runner, seed)
        decision = guard.observe(iteration, rates)
        if decision == "best":
            runner.save(best_path)
        for level, rate in rates.items():
            runner.writer.add_scalar(f"Validation/level_{level}", rate, completed)
        result = dict(iteration=iteration, seed=seed, rates=rates, decision=decision,
                      best_iteration=guard.best["iteration"], flat_floor=guard.floor,
                      bad_checks=guard.bad, interval=interval)
        with (log_dir / "validation.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        print("[VALIDATION]", json.dumps(result))
        if decision == "rollback":
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
            runner.restore(checkpoint, training=True)
            env.unwrapped.stages.restore(checkpoint["infos"]["curriculum"])
            print(f"[ROLLBACK] Training stopped. Restored best iteration {checkpoint['iter']}.")
            break
        if completed == end:
            break
        runner.current_learning_iteration = completed
        count = min(interval, end - completed)
        runner.learn(num_learning_iterations=count, init_at_random_ep_len=False)
        completed += count
    print(f"[BEST] iteration={guard.best['iteration']} {best_path}")
