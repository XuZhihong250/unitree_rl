"""RSL-RL 3.1 training, checkpointing and deterministic policy evaluation."""

from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import time

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from .policies import (HIGH_TASK, HIDDEN_DIMS, LOW_TASK, RESIDUAL_TASK, frozen_actor,
                       init_low, pack_low, pack_walk, stage_task)
from .validation import guarded_learn
from .stages import V4_FLAT, V4_STAGES, V4_TASK

LEGACY = "unitree-h1-stairs-v1"
BALANCE_PREVIEW = "unitree-h1-stairs-v2"
TASK = "unitree-h1-stairs-v2.1"
STAGED_TASKS = (LOW_TASK, HIGH_TASK, RESIDUAL_TASK, V4_TASK)


class ValidationStop(Exception):
    """An independent validator requested a stop at the next completed update."""


def config(interval, legacy=False, stage=None):
    noise = 0.65 if legacy else 0.24
    if stage:
        noise = 0.12 if stage_task(stage) == LOW_TASK else 0.28
    settings = {
        "num_steps_per_env": 32, "save_interval": interval, "logger": "tensorboard",
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "policy": {
            "class_name": "ActorCritic", "init_noise_std": noise, "noise_std_type": "log",
            "actor_obs_normalization": legacy, "critic_obs_normalization": legacy,
            "actor_hidden_dims": list(HIDDEN_DIMS), "critic_hidden_dims": list(HIDDEN_DIMS),
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4,
            "learning_rate": 0.0002 if stage else 0.0003, "schedule": "adaptive", "desired_kl": 0.01,
            "gamma": 0.995, "lam": 0.95, "entropy_coef": 0.0005, "max_grad_norm": 1.,
            "value_loss_coef": 1., "use_clipped_value_loss": True, "clip_param": 0.2,
        },
    }
    if stage == "residual":
        settings["obs_groups"]["critic"].append("context")
        settings["policy"]["init_noise_std"] = .15
        settings["algorithm"].update(learning_rate=5e-5, schedule="fixed",
                                     num_learning_epochs=3, max_grad_norm=.5)
    elif stage in V4_STAGES:
        settings["obs_groups"]["critic"].append("context")
        settings["policy"]["init_noise_std"] = .25
        settings["algorithm"].update(learning_rate=1e-4, schedule="fixed",
                                     num_learning_epochs=4, max_grad_norm=.5)
    return settings


class StairRunner(OnPolicyRunner):
    logger_type = "tensorboard"  # Used by RSL-RL save() before learn() creates the writer.
    low_checkpoint = None
    walk_checkpoint = None
    _last_saved = None

    def save(self, path, infos=None):
        # Publish only complete files so a simultaneous play command can use latest.
        path = Path(path)
        # RSL-RL requests both the interval save and a final save on the same
        # update. Windows may still be inspecting the first file at that time.
        identity = (path, self.current_learning_iteration)
        if self._last_saved == identity and path.is_file():
            return
        temp = path.with_suffix(".partial")
        raw = self.env.unwrapped
        stage = raw.cfg.stage
        metadata = {"task": TASK, "curriculum": raw.stages.snapshot()}
        if stage:
            metadata.update(task=stage_task(stage), stage=stage)
            if stage == "residual":
                if self.walk_checkpoint is None:
                    raise ValueError("Cannot save a correction without its frozen walk actor.")
                metadata["walk"] = self.walk_checkpoint
            if metadata["task"] == HIGH_TASK:
                if self.low_checkpoint is None:
                    raise ValueError("Cannot save a V3 planner without its low-level actor.")
                metadata["low"] = self.low_checkpoint
        super().save(str(temp), metadata)
        for delay in (.05, .1, .2, .4, .8, None):
            try:
                temp.replace(path)
                self._last_saved = identity
                return
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)

    def restore(self, checkpoint, training):
        self.alg.policy.load_state_dict(checkpoint["model_state_dict"])
        if training:
            self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if self.walk_checkpoint is not None:
                for group in self.alg.optimizer.param_groups:
                    group["lr"] = self.cfg["algorithm"]["learning_rate"]
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            self.current_learning_iteration = checkpoint["iter"] + 1

    def log(self, locs, *args, **kwargs):
        stage = self.env.unwrapped.cfg.stage
        bounds = (0.06, 0.30)
        if stage:
            bounds = (0.08, 0.50) if stage_task(stage) in (HIGH_TASK, V4_TASK) else (0.04, 0.22)
        with torch.no_grad():
            self.alg.policy.log_std.clamp_(math.log(bounds[0]), math.log(bounds[1]))
        if not all(math.isfinite(float(x)) for x in locs["loss_dict"].values()):
            raise FloatingPointError("Non-finite PPO loss. Stopped before saving this update.")
        # Average time-to-goal over arrivals only, never counting failures as zero seconds.
        records = locs["ep_infos"]
        if records:
            arrival = torch.cat([info.pop("Task/arrival_s") for info in records])
            arrival = arrival[arrival > 0]
            if arrival.numel():
                self.writer.add_scalar("Task/arrival_s", arrival.mean(), locs["it"])
        super().log(locs, *args, **kwargs)
        if stage in V4_STAGES and (Path(self.log_dir) / "STOP").is_file():
            self.save(Path(self.log_dir) / f"model_{self.current_learning_iteration}.pt")
            raise ValidationStop


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding="utf-8")


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    info = checkpoint.get("infos") or {}
    task = info.get("task")
    if task in STAGED_TASKS:
        if stage_task(info.get("stage")) != task:
            raise ValueError("Task and stage disagree in this checkpoint.")
        if task == HIGH_TASK and not info.get("low"):
            raise ValueError("This V3 planner is missing its embedded low-level actor.")
        if task == RESIDUAL_TASK and not info.get("walk"):
            raise ValueError("The V3.1 residual checkpoint is missing its walk actor.")
    elif task not in (TASK, BALANCE_PREVIEW, LEGACY):
        raise ValueError("Select a model_*.pt created by this H1 stairs project.")
    return checkpoint


def prepare_checkpoint(cfg, args):
    checkpoint = read_checkpoint(args.checkpoint) if getattr(args, "checkpoint", None) else None
    info = checkpoint["infos"] if checkpoint is not None else {}
    stage = getattr(args, "stage", None) or info.get("stage")
    cfg.stage = args.stage = stage
    role = stage_task(stage) if stage else None
    training = args.mode == "train"
    if training and stage == "residual":
        if info.get("stage") not in ("walk", "residual"):
            raise ValueError("Initialize residual from a walk checkpoint or resume a residual run.")
        args.validation_interval = args.validation_interval or 50
        args.patience = args.patience or 2
    elif training and (args.validation_interval is not None or args.patience is not None):
        raise ValueError("--validation_interval and --patience apply only to residual training.")
    if stage in ("balance", "walk", *V4_FLAT):
        if args.level not in (None, 0):
            raise ValueError(f"{stage} uses level 0.")
        args.level = 0
    if role == V4_TASK and args.mode == "stand":
        raise ValueError("Use evaluate --stage v4_stand --checkpoint MODEL for V4.")
    if checkpoint is not None and (role == V4_TASK) != (info["task"] == V4_TASK):
        raise ValueError("V4 foot control and V1–V3.1 joint policies have incompatible observation/action spaces.")
    if getattr(args, "low_checkpoint", None) and not (training and role == HIGH_TASK and checkpoint is None):
        raise ValueError("--low_checkpoint is only for a new stairs/full planner.")
    if training and role == HIGH_TASK and checkpoint is None and not getattr(args, "low_checkpoint", None):
        raise ValueError("Supply a V3 motor policy with --low_checkpoint to initialize the planner.")
    if role in (HIGH_TASK, RESIDUAL_TASK) and getattr(args, "compare", None):
        raise ValueError("Replay policies with embedded actors separately so each uses its own controller.")
    if checkpoint is not None:
        if role and info["task"] != role:
            from_walk = role == RESIDUAL_TASK and info.get("stage") == "walk" and info["task"] == LOW_TASK
            if not (training and (from_walk or (role == LOW_TASK and info["task"] == TASK))):
                raise ValueError("This checkpoint is incompatible with the selected stage. "
                                 "Use --low_checkpoint to freeze a V3 motor policy in a new planner.")
        cfg.legacy = info["task"] == LEGACY
        cfg.balance_preview = info["task"] == BALANCE_PREVIEW
        if cfg.balance_preview and args.mode == "train":
            raise ValueError("This experimental V2 checkpoint predates the gait controller. "
                             "Use play/evaluate, or omit --checkpoint to train V2.1.")
        if cfg.legacy and args.mode in ("train", "stand"):
            raise ValueError("V1 uses different observations and joint control. Use play/evaluate for V1, "
                             "or train without --checkpoint to start V3 balance training.")
        if args.mode in ("play", "evaluate") and args.level is None:
            curriculum = info["curriculum"]
            levels = curriculum["mastery"] if "mastery" in curriculum else curriculum["level"]
            args.level = int(levels.mode().values)
            print(f"[MODEL] Most frequent saved training level: {args.level}. Override with --level.")
    return checkpoint


def train_or_play(raw, args, app, root, checkpoint):
    training = args.mode == "train"
    stage = raw.cfg.stage
    task = stage_task(stage) if stage else TASK
    info = checkpoint["infos"] if checkpoint is not None else {}
    warm_start = training and checkpoint is not None and stage != info.get("stage")
    low = walk = None
    if task == RESIDUAL_TASK:
        walk = pack_walk(checkpoint if warm_start else info["walk"])
        raw.walk_actor = frozen_actor(walk, raw.device)
        print(f"[FROZEN] walk iteration={walk['iter']}")
    if task == HIGH_TASK:
        source = info["low"] if checkpoint is not None else read_checkpoint(args.low_checkpoint)
        low = pack_low(source)
        raw.low_actor = frozen_actor(low, raw.device)
        print(f"[FROZEN] stage={low['infos']['stage']} iteration={low['iter']}")
    if checkpoint is not None and training and not warm_start:
        raw.stages.restore(info["curriculum"])
    env = RslRlVecEnvWrapper(raw, clip_actions=3.)
    settings = config(getattr(args, "save_interval", 50), raw.cfg.legacy, stage)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = None
    if training:
        log_dir = root / "logs" / (stamp + "_" + args.run_name)
        log_dir.mkdir(parents=True)
        write_json(log_dir / "run.json", {
            "task": task, "stage": stage, "args": vars(args), "ppo": settings,
            "initial_iteration": checkpoint["iter"] if checkpoint is not None and not warm_start else -1,
            "warm_start": warm_start, "robot": raw.cfg.scene.robot.spawn.usd_path,
            "frozen_low": {"stage": low["infos"]["stage"], "iter": low["iter"]} if low else None,
            "frozen_walk": {"iter": walk["iter"]} if walk else None,
            "terrain_variants": raw.courses.cols, "dt": raw.step_dt, "horizon": raw.max_episode_length,
        })
        shutil.copytree(root / "stairs", log_dir / "source" / "stairs", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(root / "main.py", log_dir / "source")
        print("[RUN]", log_dir)
    torch.backends.cuda.matmul.allow_tf32 = True
    runner = StairRunner(env, settings, log_dir=str(log_dir) if log_dir else None, device=env.device)
    runner.low_checkpoint = low
    runner.walk_checkpoint = walk
    if warm_start:
        # A stage switch changes its objective. Keep only the actor and, for
        # planners, the same frozen controller. Reset critic, optimizer and level.
        if task == RESIDUAL_TASK:
            # Zero mean corrections reproduce the source exactly before PPO.
            with torch.no_grad():
                runner.alg.policy.actor[-1].weight.zero_()
                runner.alg.policy.actor[-1].bias.zero_()
        elif task == LOW_TASK:
            init_low(runner.alg.policy.actor, checkpoint)
        else:
            state = {k.removeprefix("actor."): v for k, v in checkpoint["model_state_dict"].items()
                     if k.startswith("actor.")}
            runner.alg.policy.actor.load_state_dict(state, strict=True)
        print(f"[WARM START] {info.get('stage', info['task'])} -> {stage}")
    elif checkpoint is not None:
        runner.restore(checkpoint, training)
        print("[LOADED] completed update index:", checkpoint["iter"])
    elif training:
        # Start with small residuals around the stabilizing controller.
        with torch.no_grad():
            runner.alg.policy.actor[-1].weight.mul_(0. if task == V4_TASK else .01)
            runner.alg.policy.actor[-1].bias.zero_()
    if args.mode == "stand":
        from .runtime import stand
        stand(raw, args, app, root, runner.get_inference_policy(device=env.device))
        return
    if training:
        level = int(raw.stages.level[0]) if raw.stages.fixed else "auto"
        print(f"[PPO] {args.num_envs} envs x {runner.num_steps_per_env} steps, "
              f"start={runner.current_learning_iteration}, additional={args.max_iterations}, "
              f"level={level}")
        try:
            if task == V4_TASK:
                # The incoming controller competes with trained models on the
                # new stage. A cold start at -1 reproduces --reference exactly.
                initial = runner.current_learning_iteration - 1
                runner.current_learning_iteration = initial
                runner.save(log_dir / f"model_{initial}.pt")
                runner.current_learning_iteration = initial + 1
            if task == RESIDUAL_TASK:
                guarded_learn(runner, args, log_dir)
            else:
                runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)
                print("[TRAIN OK]", log_dir / f"model_{runner.current_learning_iteration}.pt")
        except KeyboardInterrupt:
            print("[STOP] Last fully written checkpoint is in", log_dir)
        except ValidationStop:
            print("[STOP] Independent validation detected regression. See", log_dir / "STOP")
        finally:
            if task == V4_TASK:
                (log_dir / "DONE").write_text(str(runner.current_learning_iteration), encoding="utf-8")
            if runner.writer is not None:
                runner.writer.flush()
                runner.writer.close()
    else:
        replay(runner, args, app, root, stamp)


@torch.inference_mode()
def replay(runner, args, app, root, stamp):
    env = runner.env
    policy = runner.get_inference_policy(device=env.device)
    if getattr(args, "reference", False):
        print("[REFERENCE] Using the V4 controller without policy corrections.")
        zero = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        policy = lambda batch: zero
    obs = env.get_observations()
    compare = getattr(args, "compare", None)
    if compare:
        actors = [runner.alg.policy]
        for path in compare[1:]:
            network = deepcopy(actors[0])
            other = read_checkpoint(path)
            cfg = env.unwrapped.cfg
            expected = LEGACY if cfg.legacy else BALANCE_PREVIEW if cfg.balance_preview else TASK
            if cfg.stage:
                expected = stage_task(cfg.stage)
                if other["infos"].get("stage") != cfg.stage:
                    raise ValueError("--compare requires policies from the same stage.")
            if other["infos"]["task"] != expected:
                raise ValueError("--compare requires models from the same task version.")
            network.load_state_dict(other["model_state_dict"])
            actors.append(network.eval())
        print("[LEFT TO RIGHT]", *compare)
        x = float(env.unwrapped.scene.env_origins[0, 0])
        mid = float(env.unwrapped.courses.end_x[0]) * 0.45
        env.unwrapped.sim.set_camera_view((x - 3.1 * len(actors), 0., 3.5 * len(actors)),
                                          (x + mid, 0., 0.6))

        def policy(batch):
            return torch.cat([actor.act_inference(batch[i:i + 1]) for i, actor in enumerate(actors)])
    evaluating = args.mode == "evaluate"
    limit = env.max_episode_length if evaluating else (args.steps or env.max_episode_length)
    initial_lanes = env.unwrapped.scene.terrain.terrain_types.cpu().tolist()
    results = {}
    steps = 0
    for _ in range(limit):
        if not app.is_running():
            break
        start = time.perf_counter()
        obs, reward, dones, extras = env.step(policy(obs))
        runner.alg.policy.reset(dones)
        steps += 1
        if not (torch.isfinite(reward).all() and torch.isfinite(obs["policy"]).all()):
            raise FloatingPointError("Non-finite observations or rewards during playback.")
        if "finished" in extras:
            ids, stats = extras["finished"]
            rows = torch.stack(list(stats.values()), 1).cpu().tolist()
            for idx, row in zip(ids.tolist(), rows):
                episode = dict(zip(stats, row))
                if (idx == 0 or compare) and not evaluating:
                    message = (f"[EPISODE] robot={idx + 1} fall={int(episode['fall'])} "
                               f"duration={episode['duration_s']:.2f}s progress={episode['progress_m']:.2f}m")
                    if args.stage in ("balance", "walk"):
                        message += (f" pushes={int(episode['pushes'])} speed_error={episode['speed_error']:.3f}"
                                    f" stop={episode['end_steady_s']:.2f}s")
                    else:
                        message += (f" reached={int(episode['reached'])} height={episode['height_m']:.2f}m"
                                    f" hold={episode['hold_s']:.2f}s")
                    if args.stage:
                        message += f" final_success={int(episode['final_success'])}"
                    if args.stage in V4_STAGES:
                        message += (f" L/R={int(episode['left_steps'])}/{int(episode['right_steps'])}"
                                    f" quality={episode['quality']:.3f}")
                    print(message)
                # Faster failures must not count for more than the long episodes.
                if idx not in results:
                    results[idx] = {"env_id": idx, "variant": initial_lanes[idx], **episode}
        if evaluating and len(results) == env.num_envs:
            break
        if not evaluating and not args.headless and not args.fast:
            time.sleep(max(0., env.unwrapped.step_dt - (time.perf_counter() - start)))
    if not evaluating:
        print(f"[PLAY OK] steps={steps} level={args.level}")
        return
    if len(results) != env.num_envs:
        raise RuntimeError(f"Evaluation incomplete, {len(results)}/{env.num_envs} finished.")
    rows = [results[i] for i in range(env.num_envs)]
    keys = ["reached", "success", "height_m", "hold_s", "fall", "outside", "energy_j",
            "duration_s", "start_balanced", "balance_s", "progress_m"]
    if env.unwrapped.cfg.stage:
        keys.extend(("final_success", "end_steady_s", "survived", "speed_error", "yaw_error",
                     "command_m", "pushes", "stop_drift_m", "steps"))
    if args.stage in V4_STAGES:
        from .v4_metrics import REPORT
        keys.extend(REPORT)
    averages = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
    times = [row["arrival_s"] for row in rows if row["reached"]]
    averages["arrival_s"] = sum(times) / len(times) if times else None
    frames = sum(row["goal_frames"] for row in rows)
    after_arrival = None
    if frames:
        after_arrival = {key.removeprefix("goal_"): sum(row[key] for row in rows) / frames
                         for key in rows[0] if key.startswith("goal_") and key != "goal_frames"}
        after_arrival["frames"] = int(frames)
        after_arrival["episodes"] = sum(row["goal_frames"] > 0 for row in rows)
        print("[AFTER ARRIVAL]", json.dumps(after_arrival))
    output = root / "outputs" / f"evaluation_{stamp}.json"
    output.parent.mkdir(exist_ok=True)
    write_json(output, {"args": vars(args), "mean": averages, "after_arrival": after_arrival,
                        "episodes": rows})
    print("[EVALUATION]", json.dumps(averages))
    print("[SAVED]", output)
