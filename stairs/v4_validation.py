"""Evaluate published V4 checkpoints in separate Isaac processes, outside PPO."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


LEVELS = {
    "v4_stand": (0,), "v4_march": (0,), "v4_walk": (0,),
    "v4_step": (0, 1), "v4_climb": (1, 5),
    "v4_stairs": (2, 3), "v4_full": (3, 5),
}


def resolve_run(root, selector):
    """Pin the watcher to one training directory, even if another run starts."""
    logs = (root / "logs").resolve()
    if selector.startswith("latest:"):
        stage = selector.partition(":")[2]
        if stage not in LEVELS:
            raise ValueError("Expected latest:STAGE with a V4 stage.")
        matches = []
        for path in logs.glob("*/run.json"):
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("stage") == stage:
                    matches.append((path.stat().st_mtime_ns, path.parent.name, path.parent))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
        if not matches:
            raise ValueError(f"No {stage} run in {logs}. Start training first.")
        run = max(matches)[2]
    else:
        run = Path(selector).expanduser()
    if run.is_symlink() or run.resolve().parent != logs:
        raise ValueError(f"Choose a training directory directly under {logs}.")
    run = run.resolve()
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if metadata.get("stage") not in LEVELS:
        raise ValueError("Only V4 runs support independent validation.")
    return run, metadata


def latest_model(run):
    # A training save renames .partial to .pt only after closing the file.
    candidates = []
    for path in run.glob("model_*.pt"):
        match = re.fullmatch(r"model_(-?\d+)\.pt", path.name)
        if match and path.is_file() and not path.is_symlink():
            candidates.append((int(match[1]), path))
    return max(candidates, default=(None, None))


def evaluate(root, model, level, settings, robot_usd):
    command = [sys.executable, "-u", str(root / "main.py"), "evaluate",
               "--checkpoint", str(model), "--level", str(level),
               "--num_envs", str(settings["num_envs"]), "--seed", str(settings["seed"])]
    if robot_usd:
        command += ["--robot_usd", robot_usd]
    print(f"[EVALUATING] {model.name} level={level}", flush=True)
    result = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    saved = [line.removeprefix("[SAVED] ").strip() for line in result.stdout.splitlines()
             if line.startswith("[SAVED] ")]
    if result.returncode or not saved:
        raise RuntimeError(f"Evaluation failed (exit {result.returncode}).\n{result.stdout[-2500:]}")
    output = Path(saved[-1])
    report = json.loads(output.read_text(encoding="utf-8"))
    expected = dict(settings, checkpoint=str(model), level=level)
    if (any(report["args"].get(k) != v for k, v in expected.items())
            or len(report["episodes"]) != settings["num_envs"]):
        raise ValueError(f"Incomplete or mismatched evaluation: {output}")
    rates = {k: float(report["mean"][k]) for k in ("final_success", "fall", "quality")}
    if not all(0. <= v <= 1. for v in rates.values()):
        raise ValueError(f"Invalid evaluation rates: {output}")
    return dict(rates, report=str(output))


def rank(rates, best, bad_checks):
    """Require retention at every tested difficulty. A plateau is not a regression."""
    score = sum(.6 * r["final_success"] + .2 * r["quality"] + .2 * (1. - r["fall"])
                for r in rates.values()) / len(rates)
    if best:
        for level, current in rates.items():
            old = best["rates"][level]
            # A change exactly at the cutoff must not stop training. For
            # example, 8/10 - 7/10 rounds slightly above one tenth.
            if (old["final_success"] - current["final_success"] > .10 + 1e-8
                    or current["fall"] - old["fall"] > .10 + 1e-8
                    or old["quality"] - current["quality"] > .15 + 1e-8):
                return score, "regression", bad_checks + 1
        if score <= best["score"] + 1e-8:
            return score, "keep", 0
    return score, "best", 0


def publish_best(model):
    with tempfile.NamedTemporaryFile(dir=model.parent, suffix=".partial", delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copyfile(model, temp)
        temp.replace(model.parent / "best.pt")
    finally:
        temp.unlink(missing_ok=True)


def validate(root, args):
    run, metadata = resolve_run(root, args.run)
    settings = dict(stage=metadata["stage"], seed=args.seed, num_envs=args.num_envs)
    training = metadata.get("args", {})
    fixed = training.get("level")
    levels = LEVELS[settings["stage"]] if fixed is None else (fixed,)
    history, done, stop = run / "validation.jsonl", run / "DONE", run / "STOP"
    best = last = None
    if history.is_symlink():
        raise ValueError("Refusing to append to a linked validation history.")
    if history.exists():
        for line in history.read_text(encoding="utf-8").splitlines():
            last = json.loads(line)
            if (any(last.get(k) != v for k, v in settings.items())
                    or set(last["rates"]) != set(map(str, levels))):
                raise ValueError("Keep the same stage, levels, seed and num_envs for selection. "
                                 "Use evaluate for separate trials.")
            if last["decision"] == "best":
                best = last
    print(f"[VALIDATION] run={run} levels={levels} seed={args.seed} num_envs={args.num_envs}", flush=True)
    while True:
        # Read DONE before listing models so the final checkpoint cannot be missed.
        finished = done.exists()
        iteration, model = latest_model(run)
        baseline = metadata.get("initial_iteration")
        # Even a watcher started after training must protect the incoming
        # controller. Do not double-test it if it is the only published file.
        check_first = (last is None and baseline is not None and iteration is not None
                       and iteration > baseline)
        if check_first:
            iteration = baseline
            model = run / f"model_{baseline}.pt"
            if not model.is_file() or model.is_symlink():
                raise ValueError(f"Missing initial checkpoint {model}.")
        final_check = finished or not args.watch
        if model is None and final_check:
            raise ValueError(f"No numbered checkpoint in {run}.")
        if model and (not last or iteration >= last["iteration"] + (1 if final_check else args.interval)):
            rates = {str(i): evaluate(root, model, i, settings, training.get("robot_usd")) for i in levels}
            score, decision, bad = rank(rates, best, last["bad_checks"] if last else 0)
            if decision == "best":
                publish_best(model)
            last = dict(settings, iteration=iteration, rates=rates, score=score,
                        decision=decision, bad_checks=bad,
                        best_iteration=iteration if decision == "best" else best["iteration"])
            if decision == "best":
                best = last
            with history.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(last, allow_nan=False) + "\n")
            print("[VALIDATION]", json.dumps(last), flush=True)
            if bad >= args.patience and not done.exists() and not stop.exists():
                stop.write_text(f"{bad} regressions. Best iteration: {best['iteration']}\n", encoding="utf-8")
                print("[STOP] Requested trainer stop at next update.", flush=True)
        if check_first:
            continue
        if final_check or stop.exists():
            break
        time.sleep(5)
    if best:
        print(f"[BEST] iteration={best['iteration']} {run / 'best.pt'}")


def main(argv, root):
    launcher = os.environ.get("H1_LAUNCHER", "python main.py")
    parser = argparse.ArgumentParser(prog=f"{launcher} validate", description=__doc__)
    parser.add_argument("--run", required=True, help="V4 directory in logs/ or latest:v4_march etc.")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--interval", type=int, default=50, help="Minimum updates between checks in watch mode")
    parser.add_argument("--patience", type=int, default=2, help="Consecutive regressions before requesting STOP")
    parser.add_argument("--watch", action="store_true", help="Watch for new checkpoints until DONE or STOP")
    args = parser.parse_args(argv)
    if min(args.num_envs, args.interval, args.patience) < 1 or not 0 <= args.seed < 2**31:
        parser.error("Expected positive counts and a seed in [0, 2**31).")
    try:
        validate(root, args)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    return 0
