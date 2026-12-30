"""Use tiny checkpoint stand-ins and a fake evaluator. No Torch or simulator needed."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from stairs import v4_validation as validation


def new_run(root, stage="v4_march", index=1, level=None):
    run = root / "logs" / f"test run {index}"
    run.mkdir(parents=True)
    path = run / "run.json"
    path.write_text(json.dumps(dict(stage=stage, args={"level": level})), encoding="utf-8")
    os.utime(path, (index, index))
    return run


def history(run):
    return [json.loads(line) for line in (run / "validation.jsonl").read_text(encoding="utf-8").splitlines()]


def test_finished_run_protects_zero_action_controller(tmp_path, monkeypatch):
    run = new_run(tmp_path)
    (run / "run.json").write_text(json.dumps(dict(stage="v4_march", initial_iteration=-1)))
    (run / "model_-1.pt").write_bytes(b"reference")
    (run / "model_16.pt").write_bytes(b"trained")
    (run / "DONE").touch()

    def simulate(root, model, level, settings, robot_usd):
        return dict(final_success=1. if model.stem == "model_-1" else .6, quality=.9, fall=0.)

    monkeypatch.setattr(validation, "evaluate", simulate)
    validation.main(["--run", str(run)], tmp_path)
    assert [row["iteration"] for row in history(run)] == [-1, 16]
    assert (run / "best.pt").read_bytes() == b"reference"


def test_latest_is_scoped_to_v4_run_not_newest_model(tmp_path):
    old = new_run(tmp_path)
    (old / "model_90.pt").touch()
    current = new_run(tmp_path, index=2)
    (current / "model_99.partial").touch()
    legacy = new_run(tmp_path, "residual", 3)
    assert validation.resolve_run(tmp_path, "latest:v4_march")[0] == current
    assert validation.latest_model(current) == (None, None)
    for selector in (str(legacy), "latest:residual", str(tmp_path), "latest:v4_walk"):
        with pytest.raises(ValueError):
            validation.resolve_run(tmp_path, selector)
    assert list(legacy.iterdir()) == [legacy / "run.json"]


def test_one_shot_checks_complete_reports_and_reuses_same_result(tmp_path, monkeypatch):
    run = new_run(tmp_path, "v4_step")
    (run / "model_9.pt").touch()
    model = run / "model_10.pt"
    model.write_bytes(b"weights")
    (run / "DONE").touch()
    calls = []

    def simulate(command, cwd, **kwargs):
        assert command[:4] == [validation.sys.executable, "-u", str(tmp_path / "main.py"), "evaluate"]
        assert cwd == tmp_path
        options = dict(zip(command[4::2], command[5::2]))
        level = int(options["--level"])
        assert Path(options["--checkpoint"]) == model
        calls.append(level)
        args = dict(stage="v4_step", level=level, checkpoint=str(model),
                    num_envs=int(options["--num_envs"]), seed=int(options["--seed"]))
        output = tmp_path / f"report {level}.json"
        output.write_text(json.dumps(dict(args=args, episodes=[{}, {}],
                                          mean=dict(final_success=.5, fall=.25, quality=.8))))
        return SimpleNamespace(returncode=0, stdout=f"messages\n[SAVED] {output}\nclosing\n")

    monkeypatch.setattr(validation.subprocess, "run", simulate)
    argv = ["--run", str(run), "--num_envs", "2"]
    for _ in range(2):
        assert validation.main(argv, tmp_path) == 0
    assert calls == [0, 1]
    row, = history(run)
    assert row["decision"] == "best" and row["iteration"] == 10
    assert row["score"] == pytest.approx(.61)
    assert (run / "best.pt").read_bytes() == model.read_bytes()
    assert not list(run.glob("*.partial"))
    with pytest.raises(SystemExit):
        validation.main([*argv, "--seed", "124"], tmp_path)


@pytest.mark.parametrize("problem", ["failed", "missing", "incomplete", "nan", "mismatch"])
def test_bad_reports_cannot_promote_or_stop(tmp_path, monkeypatch, problem):
    run = new_run(tmp_path)
    model = run / "model_50.pt"
    model.touch()
    output = tmp_path / "report.json"
    args = dict(stage="v4_march", level=0, checkpoint=str(model),
                num_envs=1, seed=42 if problem == "mismatch" else 123)
    output.write_text(json.dumps(dict(args=args, episodes=[] if problem == "incomplete" else [{}],
                                      mean=dict(final_success=1., fall=0., quality="NaN" if problem == "nan" else 1.))))
    result = SimpleNamespace(returncode=int(problem == "failed"),
                             stdout="" if problem == "missing" else f"[SAVED] {output}")
    monkeypatch.setattr(validation.subprocess, "run", lambda *a, **kw: result)
    with pytest.raises(SystemExit) as failure:
        validation.main(["--run", str(run), "--num_envs", "1"], tmp_path)
    assert failure.value.code == 1
    assert {p.name for p in run.iterdir()} == {"run.json", "model_50.pt"}


def test_watch_pins_run_and_tests_last_short_interval(tmp_path, monkeypatch):
    run = new_run(tmp_path, "v4_climb", level=4)
    updates = iter((0, 20, 50, 56))
    seen = []

    def advance(seconds):
        update = next(updates)
        (run / f"model_{update}.pt").write_text(str(update))
        if update == 20:
            new_run(tmp_path, "v4_climb", index=2)
        if update == 56:
            (run / "DONE").touch()

    def simulate(root, model, level, settings, robot_usd):
        assert model.parent == run and level == 4
        seen.append(model.name)
        return dict(final_success=1., fall=0., quality=.1 if len(seen) == 3 else .8)

    monkeypatch.setattr(validation.time, "sleep", advance)
    monkeypatch.setattr(validation, "evaluate", simulate)
    validation.main(["--run", "latest:v4_climb", "--watch", "--patience", "1"], tmp_path)
    assert seen == ["model_0.pt", "model_50.pt", "model_56.pt"]
    assert [row["decision"] for row in history(run)] == ["best", "keep", "regression"]
    assert not (run / "STOP").exists()


def test_regression_is_per_level_and_survives_watcher_restart(tmp_path, monkeypatch):
    run = new_run(tmp_path, "v4_step")

    def simulate(root, model, level, settings, robot_usd):
        update = int(model.stem.split("_")[1])
        # Steep transfer gains cannot buy a large regression on flat ground.
        if update > 50:
            return dict(final_success=1., fall=0. if level else .3, quality=.99)
        return dict(final_success=.5, fall=.1, quality=.5 + update / 200)

    monkeypatch.setattr(validation, "evaluate", simulate)
    argv = ["--run", "latest:v4_step", "--patience", "2"]
    for i in (0, 50, 100, 100):
        (run / f"model_{i}.pt").write_text(str(i))
        validation.main(argv, tmp_path)
        assert not (run / "STOP").exists()
    (run / "model_150.pt").touch()
    validation.main([*argv, "--watch"], tmp_path)
    assert (run / "STOP").exists()
    assert [r["bad_checks"] for r in history(run)] == [0, 0, 1, 2]
    assert (run / "best.pt").read_text() == "50"
    assert (run / "model_150.pt").exists()


def test_exact_retention_cutoffs_do_not_trigger_stop():
    best = dict(rates={"0": dict(final_success=.8, fall=.1, quality=.8)}, score=.82)
    rates = {"0": dict(final_success=.7, fall=.2, quality=.65)}
    assert validation.rank(rates, best, 1)[1:] == ("keep", 0)
    for key, value in (("final_success", .6999), ("fall", .2001), ("quality", .6499)):
        worse = {"0": {**rates["0"], key: value}}
        assert validation.rank(worse, best, 1)[1:] == ("regression", 2)
