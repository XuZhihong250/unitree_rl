from types import SimpleNamespace

import numpy as np
import pytest

from stairs.terrain import MAX_STEPS, SPAWN_EDGE, TILE_SIZE, CourseGenerator, layouts


def test_variants_are_deterministic_and_independent_of_batch_size():
    rows = layouts(27, 3)
    assert layouts(27, 3) == rows
    assert [row[0] for row in rows] == [row[0] for row in layouts(27, 1)]
    assert rows[5][0] != rows[5][1] != layouts(28, 3)[5][1]
    with pytest.raises(ValueError):
        layouts(27, 0)


def test_residual_uses_the_same_single_step_courses_as_terrain():
    for seed in (123, 321):
        assert layouts(seed, 12, "residual") == layouts(seed, 12, "terrain")


def test_v4_flat_and_stair_stages_reuse_original_layouts():
    for stage in ("v4_stand", "v4_march", "v4_walk"):
        assert layouts(17, 4, stage) == layouts(17, 4, "walk")
    for stage in ("v4_stairs", "v4_full"):
        assert layouts(17, 4, stage) == layouts(17, 4)


@pytest.mark.parametrize("stage,near,far", [("v4_step", 0.55, 0.75), ("v4_climb", 0.85, 1.25)])
def test_single_riser_variants_cover_each_height_band(stage, near, far):
    rows = layouts(88, 64, stage)
    assert [row[:4] for row in rows] == layouts(88, 4, stage)
    assert rows != layouts(89, 64, stage)
    for level, courses in enumerate(rows):
        for c in courses:
            assert near <= c.top_x <= far
            assert not c.rough and not c.blocks
            if level:
                assert c.steps == ((c.top_x, c.top_z),)
                assert level - 0.5 <= 100 * c.top_z <= level + 0.5
            else:
                assert not c.steps and c.top_z == 0.
        if level:
            heights = np.array([c.top_z for c in courses])
            assert heights.min() < (level - 0.25) / 100
            assert heights.max() > (level + 0.25) / 100
            assert np.unique(heights).size == len(courses)


def test_safe_spawns_landings_and_climbable_steps():
    for level, courses in enumerate(layouts(124, 100)):
        for c in courses:
            assert c.end_x - SPAWN_EDGE < 14 < TILE_SIZE[0]
            assert 2 * c.half_width < TILE_SIZE[1]
            assert c.end_x - c.top_x >= 2
            assert len(c.steps) <= MAX_STEPS
            assert bool(c.steps) == (level >= 2)
            assert bool(c.rough) == (level in (1, 5))
            assert bool(c.blocks) == (level >= 4)
            if c.steps:
                assert c.steps[-1] == (c.top_x, c.top_z)
                x0, z0 = 0.7, 0
                for x, z in c.steps:
                    assert x - x0 >= 0.30
                    assert 0.03 <= z - z0 <= (0.08 if level == 2 else 0.18)
                    x0, z0 = x, z
            if c.blocks:
                assert (c.mid_x, c.mid_z) in c.steps
                assert c.mid_end_x in [x for x, _ in c.steps]
                for block in c.blocks:
                    assert c.mid_x + 0.3 < block.x - block.length / 2
                    assert c.mid_end_x - 0.3 > block.x + block.length / 2
                    assert abs(block.y) + block.width / 2 < c.half_width


def _vertical_ray(triangles, x, y):
    """Highest hit on upward-facing triangles, without a dependency on rtree."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    dx, dy = x - a[:, 0], y - a[:, 1]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    i = (dx * v[:, 1] - dy * v[:, 0]) / det
    j = (dy * u[:, 0] - dx * u[:, 1]) / det
    mask = (i >= -1e-8) & (j >= -1e-8) & (i + j <= 1 + 1e-8)
    return (a[:, 2] + i * u[:, 2] + j * v[:, 2])[mask].max()


def test_collision_mesh_matches_reward_metadata():
    pytest.importorskip("trimesh")
    gen = CourseGenerator(SimpleNamespace(seed=87, num_rows=6, num_cols=2))
    assert gen.terrain_origins.shape == (6, 2, 3)
    assert gen.terrain_origins.dtype == np.float32
    mesh = gen.terrain_mesh
    assert mesh.area_faces.min() > 0
    assert len(np.unique(mesh.visual.vertex_colors, axis=0)) >= 6
    tops = mesh.triangles[mesh.face_normals[:, 2] > 0.1]
    for row, courses in enumerate(layouts(87, 2)):
        for col, course in enumerate(courses):
            local = tops - gen.terrain_origins[row, col]
            for y in (-1.65, 0, 1.65):
                assert _vertical_ray(local, -1, y) == _vertical_ray(local, 0.69, y) == 0
                assert _vertical_ray(local, course.top_x + 0.3, y) == pytest.approx(course.top_z)
                for x, z in course.steps:
                    assert _vertical_ray(local, x + 0.10, y) == pytest.approx(z)
                for x in np.linspace(0, course.end_x, 40):
                    assert np.isfinite(_vertical_ray(local, x, y))
            for block in course.blocks:
                assert _vertical_ray(local, block.x, block.y) == pytest.approx(course.mid_z + block.height)


@pytest.mark.parametrize("stage", ["v4_step", "v4_climb"])
def test_single_riser_physics_matches_full_width_of_course(stage):
    pytest.importorskip("trimesh")
    gen = CourseGenerator(SimpleNamespace(seed=42, num_rows=6, num_cols=2, stage=stage))
    mesh = gen.terrain_mesh
    # A start strip extending past a short approach creates reversed faces.
    assert mesh.area_faces.min() > 0
    assert mesh.face_normals[:, 2].min() >= 0
    tops = mesh.triangles[mesh.face_normals[:, 2] > 0.1]
    for row, courses in enumerate(layouts(42, 2, stage)):
        for col, course in enumerate(courses):
            local = tops - gen.terrain_origins[row, col]
            for y in (-1.65, 0, 1.65):
                assert _vertical_ray(local, course.top_x - 0.01, y) == 0.
                for offset in (0.01, 0.25, 2.4):
                    assert _vertical_ray(local, course.top_x + offset, y) == pytest.approx(course.top_z)


def test_side_by_side_repeats_one_course_at_separate_origins():
    pytest.importorskip("trimesh")
    cfg = SimpleNamespace(seed=5, num_rows=6, num_cols=4, only_level=5, repeat_lane=True)
    gen = CourseGenerator(cfg)
    origins = gen.terrain_origins[5]
    assert len(np.unique(origins[:, 1])) == 4
    local = gen.terrain_mesh.vertices.reshape(4, -1, 3) - origins[:, None, :]
    for lane in local[1:]:
        np.testing.assert_allclose(lane, local[0], atol=1e-5)
    assert local[:, :, 2].max() == pytest.approx(layouts(5, 1)[5][0].top_z)
