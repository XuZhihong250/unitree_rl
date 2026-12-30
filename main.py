"""Command-line entry point. Keep Torch and simulator imports after AppLauncher."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from stairs.stages import V4_FLAT, V4_STAGES

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
LAUNCHER = os.environ.get("H1_LAUNCHER", "python main.py")
DEPS = ROOT / (".deps" if sys.platform == "win32" else ".deps-linux")
COMMANDS = ("preview", "check", "stand", "train", "play", "evaluate", "validate", "dashboard", "test", "setup")
STAGES = ("balance", "walk", "terrain", "residual", "stairs", "full") + V4_STAGES


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def stage_runs(stage):
    for run in LOGS.glob("*/run.json"):
        try:
            info = json.loads(run.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            # Another trainer might still be publishing its metadata.
            continue
        if info.get("stage") == stage:
            yield run.parent


def checkpoint_path(name):
    name = os.fspath(name)
    if name == "latest" or name.startswith("latest:") or name in {
            "best:" + stage for stage in ("residual", *V4_STAGES)}:
        stage = name.partition(":")[2]
        folders = LOGS.glob("*/") if name == "latest" else stage_runs(stage)
        if stage in ("residual", *V4_STAGES):
            # Resolve both selectors within one run, even after a rollback.
            folder = max(folders, default=None,
                         key=lambda p: ((p / "run.json").stat().st_mtime_ns, p.name))
            if folder is None:
                raise FileNotFoundError(f"No {stage} run found. Train --stage {stage} first.")
            best = folder / "best.pt"
            if name.startswith("best:"):
                if not best.is_file():
                    raise FileNotFoundError(f"No validated best.pt in {folder}. Wait for validation or specify a path.")
                return best
            folders = [folder]
        files = [model for folder in folders for model in folder.glob("model_*.pt") if model.is_file()]
        if not files:
            if stage == "residual" and best.is_file():
                raise FileNotFoundError(f"No numbered model in {folder}. Use --checkpoint best:residual.")
            raise FileNotFoundError(f"No saved model for {name}. Run train first or specify an existing path.")
        return max(files, key=lambda path: path.stat().st_mtime_ns)
    path = Path(name).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def main():
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print(f"Usage: {LAUNCHER} {{" + "|".join(COMMANDS) + "} [options]")
        return 0
    mode = sys.argv.pop(1)
    if mode not in COMMANDS:
        raise SystemExit("Unknown command: " + mode)
    if mode == "validate":
        from stairs.v4_validation import main as validate
        return validate(sys.argv[1:], ROOT)
    if mode == "setup":
        return subprocess.call([sys.executable, "-m", "pip", "install", "--no-deps", "--upgrade",
                                "--target", str(DEPS), "tensordict==0.8.3"])
    if mode == "test":
        import pytest
        return pytest.main([str(ROOT / "tests"), "-p", "no:cacheprovider", "-q", *sys.argv[1:]])
    parser = argparse.ArgumentParser(prog=f"{LAUNCHER} {mode}")
    if mode == "dashboard":
        from tensorboard import program
        parser.add_argument("--port", type=positive, default=6006)
        args = parser.parse_args()
        board = program.TensorBoard()
        board.configure(argv=[None, "--logdir", str(LOGS), "--host", "127.0.0.1", "--port", str(args.port)])
        return board.main()

    from isaaclab.app import AppLauncher
    args = parse_simulation_args(mode, parser, AppLauncher.add_app_launcher_args)
    app = AppLauncher(args).app
    try:
        from stairs.runtime import run
        run(args, app, ROOT)
    except Exception:
        # Report errors before Kit shuts down its logging backend.
        traceback.print_exc()
        # Fast shutdown can exit the process inside app.close(). Give Kit
        # the failure code too, so WSL scripts do not continue a failed run.
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        return 1
    finally:
        app.close()
    return 0


def parse_simulation_args(mode, parser, add_app_args):
    env_counts = {"train": 1024, "check": 16, "evaluate": 64, "play": 1, "preview": 1, "stand": 1}
    parser.add_argument("--num_envs", type=positive, default=env_counts[mode])
    parser.add_argument("--seed", type=int, default=123 if mode in ("play", "evaluate", "stand") else 42)
    parser.add_argument("--level", type=int, choices=range(6),
                        help="0 flat to 5 full. Train uses a curriculum. Play/evaluate use the saved level.")
    parser.add_argument("--robot_usd", type=Path, help="local Isaac Lab H1 USD with matching joint names")
    parser.add_argument("--stage", choices=STAGES, help="New runs default to balance, replay uses saved stage.")
    parser.add_argument("--push_scale", type=float, default=None,
                        help="balance/walk velocity perturbation multiplier, 0 disables, default 1")
    if mode == "train":
        parser.add_argument("--low_checkpoint", help="V3 motor policy frozen into a new stairs/full policy")
        parser.add_argument("--max_iterations", type=positive, default=3000, help="additional PPO updates")
        parser.add_argument("--save_interval", type=positive, default=50)
        parser.add_argument("--validation_interval", type=positive, help="residual PPO updates between validations")
        parser.add_argument("--patience", type=positive, help="residual validations before triggering protection")
        parser.add_argument("--run_name", default="h1")
    if mode in ("train", "play", "evaluate"):
        models = parser.add_mutually_exclusive_group()
        models.add_argument("--checkpoint", default=None if mode == "train" else "latest",
                            help="model file, latest, latest:STAGE or best:STAGE")
        if mode in ("play", "evaluate"):
            models.add_argument("--reference", action="store_true", help="V4 controller with zero PPO corrections")
        if mode == "play":
            models.add_argument("--compare", nargs="+", metavar="MODEL", help="show 2-4 checkpoints side by side")
    if mode in ("check", "play", "preview"):
        parser.add_argument("--steps", type=positive, default=100 if mode == "check" else None,
                            help="control ticks (play defaults to one full episode horizon)")
    if mode == "play":
        parser.add_argument("--fast", action="store_true", help="do not pace GUI playback to real time")
    if mode == "check":
        parser.add_argument("--probe_top", action="store_true",
                            help="extra physics diagnostic, place H1 directly on the top to check rewards")
    if mode == "stand":
        parser.add_argument("--steps", type=positive, default=500, help="1 to 1500 steps at 50 Hz")
        source = parser.add_mutually_exclusive_group()
        source.add_argument("--legacy", action="store_true", help="use the original V1 zero-action controller")
        source.add_argument("--checkpoint", help="test a V2/V3 policy with a zero walking command")
        source.add_argument("--noise", type=float, default=0., help="test noisy V2 actions without a policy")
    if mode == "preview":
        parser.add_argument("--snapshot", type=Path, help="save the actual Isaac Sim viewport to a PNG and exit")
    add_app_args(parser)
    args = parser.parse_args()
    args.mode = mode
    if getattr(args, "reference", False):
        if args.stage not in V4_STAGES:
            parser.error("--reference requires an explicit V4 stage.")
        args.checkpoint = None
        if args.level is None:
            args.level = 0 if args.stage in V4_FLAT else 2
    if args.push_scale is not None and not 0 <= args.push_scale <= 5:
        parser.error("--push_scale must be between 0 and 5")
    if getattr(args, "low_checkpoint", None):
        if args.checkpoint or args.stage not in ("stairs", "full"):
            parser.error("--low_checkpoint is for a new stairs/full run. Resume with --checkpoint alone.")
        try:
            args.low_checkpoint = checkpoint_path(args.low_checkpoint)
        except FileNotFoundError as exc:
            parser.error(str(exc))
    if mode == "train" and args.stage in ("stairs", "full") and not (args.low_checkpoint or args.checkpoint):
        parser.error("Supply --low_checkpoint for a new planner, or --checkpoint to resume a planner.")
    if mode == "train" and not args.checkpoint and not args.stage:
        args.stage = "balance"
    if mode == "train" and args.stage == "residual" and not args.checkpoint:
        parser.error("--stage residual requires --checkpoint with a V3 walk or V3.1 residual model.")
    if mode == "train" and args.stage not in (None, "residual") and (
            args.validation_interval is not None or args.patience is not None):
        parser.error("--validation_interval and --patience apply only to residual training.")
    if args.level is None and (mode == "stand" or args.stage in ("balance", "walk", *V4_FLAT)):
        args.level = 0
    if args.level is None and mode in ("preview", "check"):
        args.level = 5
    if args.stage in ("balance", "walk", *V4_FLAT) and args.level != 0:
        parser.error(f"{args.stage} uses flat ground at level 0.")
    if args.stage and mode == "stand" and (args.legacy or args.noise or not args.checkpoint):
        parser.error("Use stand --checkpoint for V3, or evaluate --stage balance to test pushes.")
    if args.stage and mode == "check" and args.probe_top and args.stage in ("balance", "walk", *V4_FLAT, "v4_step"):
        parser.error("The top probe is only for navigation stages.")
    if mode == "stand" and (args.steps > 1500 or not 0 <= args.noise <= 1):
        parser.error("stand needs --steps <= 1500 and --noise between 0 and 1")
    if args.seed < 0 or args.seed >= 2**31:
        parser.error("seed must be in [0, 2**31)")
    if mode == "train" and (not args.run_name or any(not (c.isalnum() or c in "-_") for c in args.run_name)):
        parser.error("run_name should contain only letters, digits, '-' or '_'")
    if getattr(args, "compare", None):
        if not 2 <= len(args.compare) <= 4:
            parser.error("pass 2 to 4 model paths after --compare")
        try:
            args.compare = [checkpoint_path(p) for p in args.compare]
        except FileNotFoundError as exc:
            parser.error(str(exc))
        args.num_envs = len(args.compare)
        args.checkpoint = args.compare[0]
    if getattr(args, "checkpoint", None):
        try:
            args.checkpoint = checkpoint_path(args.checkpoint)
        except FileNotFoundError as exc:
            parser.error(str(exc))
        print("[MODEL]", args.checkpoint)
    if mode in ("check", "evaluate"):
        args.headless = True
    if mode == "preview" and args.snapshot:
        args.headless = args.enable_cameras = True
    elif mode == "preview" and args.headless:
        parser.error("preview opens a live window. Use check for headless validation.")
    if args.robot_usd:
        args.robot_usd = args.robot_usd.resolve(strict=True)
    if sys.platform == "win32" and "/app/vulkan=" not in args.kit_args:
        args.kit_args = (args.kit_args + " --/app/vulkan=false").strip()
    return args


if __name__ == "__main__":
    raise SystemExit(main())
