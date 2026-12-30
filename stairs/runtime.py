"""Create the same environment for inspection, training and policy replay."""

from datetime import datetime
import json
import time
import torch

from .environment import StairCfg, StairEnv, configure_balance
from .stages import V4_STAGES


@torch.inference_mode()
def stand(env, args, app, root, policy=None):
    """Measure first-attempt standing. Never let a reset hide an earlier fall."""
    if policy is None:
        obs, _ = env.reset()
    else:
        obs = env.observation_manager.compute()
    data = env.scene["robot"].data
    start = data.root_pos_w[:, :2].clone()
    initial_ankle = data.body_pos_w[:, env.feet, 2].mean().item()
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    drift = torch.zeros(env.num_envs, device=env.device)
    longest = torch.zeros_like(drift)
    lifetime = torch.zeros_like(drift)
    for _ in range(args.steps):
        if not app.is_running():
            print("[STAND] window closed before diagnostic completed")
            return
        tick = time.perf_counter()
        if policy is not None:
            actions = policy(obs).clamp(-3., 3.)
        elif args.noise:
            actions.normal_(std=args.noise)
        obs, _, failed, timeout, extras = env.step(actions)
        lifetime += active.float()
        if "finished" in extras:
            ids, stats = extras["finished"]
            longest[ids] = torch.where(active[ids], stats["balance_s"], longest[ids])
        active &= ~failed
        longest = torch.where(active & ~timeout, env.episodes.best_steady, longest)
        travel = (data.root_pos_w[:, :2] - start).norm(dim=1)
        drift = torch.maximum(drift, travel * (active & ~timeout))
        if not active.any():
            break
        if not args.headless:
            time.sleep(max(0., env.step_dt - (time.perf_counter() - tick)))
    success = active & (longest >= 1. - 1e-5) & (drift < 0.15)
    result = {
        "version": 3 if env.cfg.stage else 1 if args.legacy else 2 if env.cfg.balance_preview else 2.1,
        "stage": env.cfg.stage,
        "envs": env.num_envs, "seed": args.seed,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None, "noise": args.noise,
        "level": args.level, "test_s": args.steps * env.step_dt, "initial_ankle_m": initial_ankle,
        "survived": int(active.sum()), "balanced": int(success.sum()),
        "mean_duration_s": float(lifetime.mean()) * env.step_dt,
        "mean_best_stable_s": float(longest.mean()), "mean_max_drift_m": float(drift.mean()),
    }
    output = root / "outputs" / ("stand_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("[STAND]", json.dumps(result))
    print("[SAVED]", output)


def check(env, args):
    obs, _ = env.reset()
    robot = env.scene["robot"].data
    local = robot.root_pos_w - env.scene.env_origins
    assert (local[:, :2].abs() < 0.3).all() and (local[:, 2] > 0.95).all()
    assert torch.isfinite(obs["policy"]).all()
    assert (env.scene.terrain.terrain_levels == args.level).all()
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    resets = 0
    supported = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for i in range(args.steps):
        if i >= 25:
            actions.normal_(std=0.55)
        obs, reward, term, trunc, _ = env.step(actions)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        resets += int((term | trunc).sum())
        force = env.scene["contact"].data.net_forces_w[:, env.sensor_feet, 2]
        supported |= (force > 12.).any(1)
        if i == 14:
            feet_z = robot.body_pos_w[:, env.feet, 2] - env.scene.env_origins[:, 2:3]
            print("[CHECK] mean ankle z at 0.30s:", feet_z.mean().item())
    if args.steps >= 25 and not supported.all():
        raise RuntimeError(f"Missing foot contacts in {int((~supported).sum())} environments.")
    print(f"[CHECK OK] envs={env.num_envs} level={args.level} steps={args.steps} "
          f"obs={obs['policy'].shape[1]} actions={actions.shape[1]} resets={resets} "
          f"foot_support={int(supported.sum())}")
    if args.probe_top:
        probe_top(env, actions.zero_())


def probe_top(env, actions):
    """Diagnostic only. Place H1 on the goal, then verify automatic rollovers."""
    env.reset()
    robot = env.scene["robot"]
    pose = robot.data.root_pose_w.clone()
    pose[:, 0] += env.courses.top_x + 0.9
    pose[:, 2] += env.courses.top_z
    robot.write_root_pose_to_sim(pose)
    env.scene.write_data_to_sim()
    env.sim.forward()
    if env.cfg.stage in V4_STAGES:
        env.scene.update(dt=0.)
    awards = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    hold = torch.zeros(env.num_envs, device=env.device)
    env.episodes.best_x.copy_(pose[:, 0] - env.scene.env_origins[:, 0])
    # Include V4's 1.3 s settling period plus a full measured second.
    for _ in range(125 if env.cfg.stage in V4_STAGES else 90):
        _, reward, _, _, _ = env.step(actions)
        threshold = .8 if env.cfg.stage == "residual" else 4.
        awards += (reward > threshold).long() * (env.episodes.best_hold < 0.5)
        hold = torch.maximum(hold, env.episodes.best_hold)
    stable = hold >= 1. - 1e-5
    print(f"[TOP PROBE] scripted placement, awarded={int((awards == 1).sum())}/{env.num_envs}, "
          f"stable_1s={int(stable.sum())}, minimum hold={float(hold.min()):.2f}s")
    if not (awards == 1).all() or not stable.all():
        raise RuntimeError("Expected one arrival and a full second of stable contact in every lane.")
    env.episode_length_buf[:] = env.max_episode_length - 1
    _, _, _, timeout, _ = env.step(actions)
    assert timeout.all() and not env.episodes.reached.any()
    spawn = robot.data.root_pos_w - env.scene.env_origins
    assert (spawn[:, :2].abs() < 0.3).all()
    print("[TOP PROBE OK] timeout reset to low starting area")


def preview(env, args, app):
    env.reset()
    origin = env.scene.env_origins[0].cpu().tolist()
    end = float(env.courses.end_x[0])
    height = float(env.courses.top_z[0])
    center = (origin[0] + 0.42 * end - 0.85, origin[1], origin[2] + 0.5 * height + 0.22)
    distance = 0.96 * (end + 1.5)
    env.sim.set_camera_view((center[0] - 0.34 * distance, center[1] - distance,
                             center[2] + max(3., distance * 0.45)), center)
    if args.snapshot:
        from PIL import Image
        for _ in range(32):
            image = env.render()
        if image.std() < 1.:
            raise RuntimeError("Isaac Sim returned an empty render.")
        args.snapshot.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(image).save(args.snapshot)
        print("[SNAPSHOT]", args.snapshot.resolve())
        return
    print("[PREVIEW] Static start pose. Close the Isaac Sim window to exit.")
    frames = 0
    while app.is_running() and (args.steps is None or frames < args.steps):
        env.sim.render()
        frames += 1
        time.sleep(0.01)


def run(args, app, root):
    cfg = StairCfg()
    cfg.legacy = getattr(args, "legacy", False)
    cfg.stand_only = args.mode == "stand"
    cfg.diagnose_goal = args.mode == "evaluate"
    from .ppo import prepare_checkpoint
    checkpoint = prepare_checkpoint(cfg, args)
    if not cfg.legacy:
        configure_balance(cfg)
    if cfg.stage in V4_STAGES:
        from .v4_motor import configure_v4
        configure_v4(cfg, args)
        print(f"[V4] stage={cfg.stage} duration={cfg.episode_length_s}s")
    elif cfg.stage:
        from .motor import configure_v3
        configure_v3(cfg, args)
        print(f"[V3] stage={cfg.stage} duration={cfg.episode_length_s}s")
    elif args.push_scale is not None:
        raise ValueError("--push_scale needs a V3 balance or walk policy.")
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.scene.terrain.terrain_generator.seed = args.seed
    cfg.fixed_level = args.level
    if args.device:
        cfg.sim.device = args.device
    local = root / "assets" / "H1" / "physics_minimal.usda"
    if args.robot_usd or local.is_file():
        cfg.scene.robot.spawn.usd_path = (args.robot_usd or local).as_posix()
    print("[H1]", cfg.scene.robot.spawn.usd_path)
    if args.mode == "preview":
        cfg.viewer.origin_type = "world"
    if args.mode in ("preview", "play"):
        cfg.scene.terrain.terrain_generator.only_level = args.level
        cfg.scene.terrain.terrain_generator.num_cols = args.num_envs
        cfg.scene.terrain.max_init_terrain_level = args.level
    if getattr(args, "compare", None):
        cfg.viewer.origin_type = "world"
        cfg.scene.terrain.terrain_generator.repeat_lane = True
        cfg.events.root.params["pose_range"] = {}
        cfg.events.joints.params["position_range"] = (1., 1.)
        cfg.events.material.params.update(static_friction_range=(1., 1.), dynamic_friction_range=(0.75, 0.75))
    env = StairEnv(cfg, render_mode="rgb_array" if getattr(args, "snapshot", None) else None)
    try:
        if args.mode == "check":
            check(env, args)
        elif args.mode == "stand" and checkpoint is None:
            stand(env, args, app, root)
        elif args.mode == "preview":
            preview(env, args, app)
        else:
            from .ppo import train_or_play
            train_or_play(env, args, app, root, checkpoint)
    finally:
        env.close()
