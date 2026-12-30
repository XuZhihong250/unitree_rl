"""CPU regressions for the terrain catalogue and per-environment practice."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stairs.curriculum import StageCurriculum
from stairs.task import Courses
from stairs.terrain import CourseGenerator, layouts


def test_stage_layouts_preserve_original_stair_courses_and_spawn_clearance():
    original = layouts(42, 4)
    assert layouts(42, 4, "stairs") == layouts(42, 4, "full") == original
    for stage in ("walk", "balance"):
        for c in layouts(42, 4, stage)[0]:
            assert not c.steps and not c.rough and not c.blocks
            assert c.end_x == 8.5
    practice = layouts(42, 4, "terrain")
    assert practice[0] == original[0]
    assert [row[:1] for row in practice] == layouts(42, 1, "terrain")
    for c in practice[1]:
        assert c.rough and not c.steps and not c.blocks
        assert c.rough[0][0] > 0.7 and c.rough[-1][0] < c.top_x
    for level, row in enumerate(practice[2:], 2):
        for c in row:
            assert c.steps == ((c.top_x, c.top_z),) and c.top_x > 1.0
            if level == 5:
                assert 0.10 <= c.top_z <= 0.14
                box, = c.blocks
                assert c.rough[-1][0] < box.x - box.length / 2 < box.x + box.length / 2 < c.top_x
                assert box.width / 2 < abs(box.y) < c.half_width - box.width / 2
            else:
                assert c.top_z == (0.02, 0.05, 0.08)[level - 2]
                assert not c.rough and not c.blocks


@pytest.mark.parametrize("stage,first_riser", [("terrain", 2), ("v4_step", 1), ("v4_climb", 1)])
def test_practice_collision_matches_metadata(stage, first_riser):
    pytest.importorskip("trimesh")
    metadata = Courses(10, 1, 6, "cpu", stage=stage)
    ids = torch.arange(6)
    metadata.assign(ids, ids, torch.zeros_like(ids))
    for level in range(first_riser, 6):
        cfg = SimpleNamespace(seed=10, num_rows=6, num_cols=1, only_level=level, stage=stage)
        gen = CourseGenerator(cfg)
        course = layouts(10, 1, stage)[level][0]
        assert metadata.stairs[level, 0].tolist() == pytest.approx([course.top_x, course.top_z])
        assert metadata.top_z[level].item() == pytest.approx(course.top_z)
        local = gen.terrain_mesh.vertices - gen.terrain_origins[level, 0]
        assert gen.terrain_mesh.area_faces.min() > 0
        assert local[:, 2].max() == pytest.approx(course.top_z)
        assert local[:, 0].max() == pytest.approx(course.end_x)
        assert local[np.isclose(local[:, 2], course.top_z), 0].min() == pytest.approx(course.top_x)


@pytest.mark.parametrize("stage,start,limit", [("terrain", 0, 5), ("stairs", 2, 3), ("full", 3, 5),
                                                ("v4_stairs", 2, 3), ("v4_full", 3, 5)])
def test_mastery_can_promote_demote_and_rehearse(stage, start, limit):
    c = StageCurriculum(10, "cpu", stage)
    ids = torch.arange(10)
    success = torch.ones(10, dtype=torch.bool)
    assert (c.level == start).all()
    c.update(ids, success)
    assert (c.mastery == start).all()
    for _ in range(19):
        c.update(ids, success)
    assert (c.mastery == limit).all()
    assert (c.level == 0).sum() == 1
    assert (c.level == limit - 1).sum() == 1
    assert (c.level == limit).sum() == 8
    for _ in range(2):
        c.update(ids, ~success)
    assert (c.mastery == limit).all()
    for _ in range(25):
        c.update(ids, ~success)
    assert not c.mastery.any() and not c.level.any()


def test_rehearsal_results_do_not_change_the_streak():
    c = StageCurriculum(10, "cpu", "full")
    ids = torch.tensor([9, 4])
    c.update(ids, torch.tensor([True, False]))
    assert c.level[ids].tolist() == [0, 2]
    c.update(ids, torch.tensor([True, True]))
    assert c.history[ids].tolist() == [1, -1]
    assert c.level[ids].tolist() == [3, 3]
    c.update(ids, torch.tensor([True, False]))
    assert c.mastery[ids].tolist() == [4, 3]
    assert c.history[0] == c.turn[0] == 0


def test_fixed_level_and_checkpoint_round_trip():
    for stage in ("balance", "walk", "v4_stand", "v4_march", "v4_walk"):
        assert StageCurriculum(2, "cpu", stage).fixed
        with pytest.raises(ValueError):
            StageCurriculum(2, "cpu", stage, 1)
    c = StageCurriculum(2, "cpu", "full")
    c.update(torch.arange(2), torch.tensor([True, False]))
    state = c.snapshot()
    c.update(torch.arange(2), torch.tensor([True, False]))
    assert state["history"].tolist() == [1, -1]
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    larger = StageCurriculum(4, "cpu", "full")
    larger.restore(saved)
    for name in ("history", "mastery", "level", "turn"):
        assert getattr(larger, name).tolist() == saved[name].repeat_interleave(2).tolist()
    fixed = StageCurriculum(4, "cpu", "full", level=2)
    fixed.restore(saved)
    for _ in range(6):
        fixed.update(torch.arange(4), torch.ones(4, dtype=torch.bool))
    assert (fixed.level == 2).all()
    with pytest.raises(ValueError):
        StageCurriculum(1, "cpu", "stairs").restore(saved)


def test_residual_keeps_three_practice_lanes_and_adapts_only_the_fourth():
    c = StageCurriculum(1024, "cpu", "residual")
    ids = torch.arange(1024)
    wins = torch.ones_like(ids, dtype=torch.bool)
    assert c.level.bincount().tolist() == [256, 256, 512]
    for _ in range(6):
        c.update(ids, wins)
    assert c.level.bincount().tolist() == [256, 256, 256, 0, 0, 256]
    c.update(ids[:4], ~wins[:4])
    assert c.history[:8].tolist() == [0, 0, 0, -1, 0, 0, 0, 0]
    for _ in range(12):
        c.update(ids, ~wins)
    assert c.level.bincount().tolist() == [256, 256, 512]


@pytest.mark.parametrize("count", [1, 2, 3])
def test_tiny_residual_batches_rotate_practice_without_losing_streak(count):
    c = StageCurriculum(count, "cpu", "residual")
    ids = torch.arange(count)
    assert c.level.tolist() == [2, 0, 1][:count]
    observed = []
    for _ in range(8):
        observed.append(c.level.clone())
        c.update(ids, c.turn == 3)
    assert all(set(values) == {0, 1, 2} for values in torch.stack(observed).T.tolist())
    assert (c.mastery == 3).all()


@pytest.mark.parametrize("count", [1, 3, 4, 13])
def test_residual_restore_same_size_preserves_roles_and_streak(count):
    c = StageCurriculum(count, "cpu", "residual")
    c.update(torch.arange(count), torch.ones(count, dtype=torch.bool))
    saved = c.snapshot()
    resumed = StageCurriculum(count, "cpu", "residual")
    resumed.restore(saved)
    for name in ("level", "mastery", "turn", "history"):
        assert torch.equal(getattr(resumed, name), saved[name])


@pytest.mark.parametrize("old_n,new_n", [(16, 4), (4, 16), (1, 12), (8, 3), (13, 7)])
def test_residual_resize_preserves_mix_and_adaptive_history(old_n, new_n):
    c = StageCurriculum(old_n, "cpu", "residual")
    # Give every adaptive record one completed promotion and one more win.
    for _ in range(12 if old_n < 4 else 3):
        c.update(torch.arange(old_n), torch.ones(old_n, dtype=torch.bool))
    resumed = StageCurriculum(new_n, "cpu", "residual")
    resumed.restore(c.snapshot())
    adaptive = resumed.turn == 3
    assert adaptive.any() and (resumed.level[adaptive] == 3).all()
    assert (resumed.history[adaptive] == 1).all()
    assert torch.equal(resumed.level[~adaptive], resumed.turn[~adaptive])
    if new_n >= 4:
        assert resumed.level[:4].tolist() == [0, 1, 2, 3]
        assert not resumed.history[~adaptive].any()


def test_residual_fixed_level_can_be_restored_or_overridden():
    fixed = StageCurriculum(8, "cpu", "residual", level=5)
    resumed = StageCurriculum(3, "cpu", "residual")
    resumed.restore(fixed.snapshot())
    resumed.update(torch.arange(3), torch.zeros(3, dtype=torch.bool))
    assert resumed.fixed and (resumed.level == 5).all()
    override = StageCurriculum(8, "cpu", "residual", level=1)
    override.restore(fixed.snapshot())
    assert override.fixed and (override.level == 1).all()


@pytest.mark.parametrize("stage", ["v4_step", "v4_climb"])
def test_v4_mixes_flat_and_all_heights_while_learners_adapt(stage):
    c = StageCurriculum(1024, "cpu", stage)
    ids = torch.arange(1024)
    wins = torch.ones_like(ids, dtype=torch.bool)
    assert c.level[:8].tolist() == [0, 1, 3, 2, 2, 4, 5, 2]
    assert c.level.bincount().tolist() == [128, 128, 384, 128, 128, 128]
    for _ in range(6):
        c.update(ids, wins)
    assert c.level.bincount().tolist() == [128, 128, 128, 128, 128, 384]
    for _ in range(15):
        c.update(ids, ~wins)
    assert c.level.bincount().tolist() == [128, 384, 128, 128, 128, 128]
    fixed = StageCurriculum(1024, "cpu", stage, level=3)
    fixed.restore(c.snapshot())
    assert fixed.fixed and (fixed.level == 3).all()


@pytest.mark.parametrize("count", [1, 2, 3])
def test_v4_tiny_batches_cycle_levels_and_keep_streak(count):
    c = StageCurriculum(count, "cpu", "v4_climb")
    ids = torch.arange(count)
    observed = []
    for _ in range(8):
        observed.append(c.level.clone())
        c.update(ids, (c.turn == 3) | (c.turn == 7))
    assert all(set(values) == set(range(6)) for values in torch.stack(observed).T.tolist())
    assert (c.mastery == 3).all()


@pytest.mark.parametrize("stage", ["v4_step", "v4_climb"])
def test_v4_independent_learners_resume_partial_episodes(stage):
    # Lane 4 is fixed at 2 cm, while lanes 3 and 7 start adaptive at 2 cm.
    c = StageCurriculum(8, "cpu", stage)
    ids = torch.tensor([3, 4, 7])
    result = torch.tensor([True, False, False])
    c.update(ids, result)
    c.update(ids, result)
    assert c.level[ids].tolist() == [3, 2, 2]
    assert c.history[ids].tolist() == [0, 0, -2]
    resumed = StageCurriculum(8, "cpu", stage)
    resumed.restore(c.snapshot())
    resumed.update(ids[1:], result[1:])
    assert resumed.level.tolist() == [0, 1, 3, 3, 2, 4, 5, 1]
    assert not resumed.history.any()


@pytest.mark.parametrize("old_n,new_n", [(16, 4), (4, 16), (1, 8), (8, 1), (10, 10)])
def test_v4_restore_preserves_practice_and_learner_streak(old_n, new_n):
    c = StageCurriculum(old_n, "cpu", "v4_step")
    for _ in range(9 if old_n == 1 else 3):
        c.update(torch.arange(old_n), torch.ones(old_n, dtype=torch.bool))
    resumed = StageCurriculum(new_n, "cpu", "v4_step")
    resumed.restore(c.snapshot())
    learners = (resumed.turn == 3) | (resumed.turn == 7)
    assert learners.any() and (resumed.level[learners] == 3).all()
    assert (resumed.history[learners] == 1).all()
    if new_n >= 4:
        assert resumed.level[:4].tolist() == [0, 1, 3, 3]
        assert not resumed.history[~learners].any()
    resumed.update(torch.arange(new_n), torch.ones(new_n, dtype=torch.bool))
    assert (resumed.mastery[learners] == 4).all()
