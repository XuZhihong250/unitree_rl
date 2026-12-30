"""Exercise checkpoint lookup and argument validation without starting Isaac Sim."""

import argparse
import json
import os
import sys

import pytest

import main


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "LOGS", tmp_path)

    def create(stage, index, *files):
        folder = tmp_path / f"run_{index}"
        folder.mkdir()
        metadata = folder / "run.json"
        metadata.write_text(json.dumps({"stage": stage}), encoding="utf-8")
        os.utime(metadata, (index, index))
        for file in files:
            (folder / file).touch()
        return folder

    return create


def parse(monkeypatch, mode, *args):
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    return main.parse_simulation_args(
        mode, argparse.ArgumentParser(), lambda parser: parser.set_defaults(kit_args="", headless=False))


def test_residual_selectors_stay_in_same_run(runs):
    old = runs("residual", 1, "best.pt", "model_99.pt")
    new = runs("residual", 2, "best.pt", "model_20.pt", "model_30.pt", "model_31.partial")
    walk = runs("walk", 3, "best.pt", "model_365.pt")
    os.utime(new / "model_20.pt", (10, 10))
    (old / "best.pt").touch()
    assert main.checkpoint_path("best:residual") == new / "best.pt"
    assert main.checkpoint_path("latest:residual") == new / "model_30.pt"
    assert main.checkpoint_path("latest:walk") == walk / "model_365.pt"
    assert main.checkpoint_path(old / "best.pt") == old / "best.pt"


def test_empty_residual_run_has_clear_errors_without_stale_fallback(runs):
    runs("residual", 1, "best.pt", "model_5.pt")
    current = runs("residual", 2, "best.partial")
    with pytest.raises(FileNotFoundError, match="best.pt"):
        main.checkpoint_path("best:residual")
    (current / "best.pt").touch()
    with pytest.raises(FileNotFoundError, match="best:residual"):
        main.checkpoint_path("latest:residual")


def test_walk_transfer_and_residual_resume(monkeypatch, runs):
    walk = runs("walk", 1, "model_365.pt")
    model = runs("residual", 2, "best.pt")
    args = parse(monkeypatch, "train", "--stage", "residual", "--checkpoint", "latest:walk")
    assert args.checkpoint == walk / "model_365.pt"
    assert args.level is args.validation_interval is args.patience is None
    args = parse(monkeypatch, "train", "--checkpoint", "best:residual",
                 "--validation_interval", "40", "--patience", "2")
    assert args.checkpoint == model / "best.pt"
    assert (args.validation_interval, args.patience) == (40, 2)


@pytest.mark.parametrize("mode", ["play", "evaluate"])
def test_residual_replay(monkeypatch, runs, mode):
    model = runs("residual", 1, "best.pt")
    args = parse(monkeypatch, mode, "--stage", "residual", "--level", "2", "--checkpoint", "best:residual")
    assert (args.stage, args.level, args.checkpoint) == ("residual", 2, model / "best.pt")
    assert args.headless == (mode == "evaluate")


@pytest.mark.parametrize("args, message", [
    (["--stage", "residual"], "requires --checkpoint"),
    (["--stage", "terrain", "--patience", "1"], "only to residual"),
    (["--validation_interval", "0"], "positive integer"),
    (["--patience", "-1"], "positive integer"),
])
def test_reject_invalid_training_options(monkeypatch, capsys, args, message):
    with pytest.raises(SystemExit) as exc:
        parse(monkeypatch, "train", *args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_v4_reference_and_best(monkeypatch, runs):
    runs("v4_march", 1, "best.pt", "model_30.pt")
    folder = runs("v4_march", 2, "best.pt", "model_10.pt")
    assert main.checkpoint_path("best:v4_march") == folder / "best.pt"
    args = parse(monkeypatch, "evaluate", "--reference", "--stage", "v4_march")
    assert args.level == 0 and args.checkpoint is None
    args = parse(monkeypatch, "play", "--reference", "--stage", "v4_step")
    assert args.level == 2 and args.checkpoint is None
    for params in (("--reference",), ("--stage", "walk", "--reference"),
                   ("--reference", "--stage", "v4_walk", "--level", "1")):
        with pytest.raises(SystemExit):
            parse(monkeypatch, "evaluate", *params)
