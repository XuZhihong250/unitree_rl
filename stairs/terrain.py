"""Reproducible +X courses. Physics, the ray scanner and rewards use the same layout."""

from dataclasses import dataclass
from functools import partial

import numpy as np


MAX_STEPS = 12
SPAWN_EDGE = -1.5
TILE_SIZE = (16.0, 5.0)


@dataclass(frozen=True)
class Block:
    x: float
    y: float
    length: float
    width: float
    height: float


@dataclass(frozen=True)
class Course:
    top_x: float
    top_z: float
    steps: tuple[tuple[float, float], ...] = ()
    mid_x: float = -1.0
    mid_end_x: float = -1.0
    mid_z: float = 0.0
    # (x, left edge height, right edge height), including flat entry and exit.
    rough: tuple[tuple[float, float, float], ...] = ()
    blocks: tuple[Block, ...] = ()
    half_width: float = 1.75

    @property
    def end_x(self) -> float:
        return self.top_x + 2.5


def _course(level: int, rng: np.random.Generator) -> Course:
    uniform = rng.uniform
    if level == 0:
        return Course(uniform(1.8, 2.4), 0.0)

    rough = []
    if level in (1, 5):
        amplitude = 0.035 if level == 1 else 0.075
        for i, x in enumerate(np.linspace(0.8, 2.8, 9)):
            # An undulating incline, returning to a level surface before the stairs.
            dz = amplitude * np.sin(i * np.pi / 4) if 0 < i < 8 else 0.0
            rough.append((x, dz * uniform(0.65, 1.3), dz * uniform(0.65, 1.3)))
        if level == 1:
            return Course(uniform(3.0, 3.6), 0.0, rough=tuple(rough))

    x = uniform(3.1, 3.35) if rough else uniform(1.1, 1.65)
    z = 0.0
    steps = []
    mid_x = mid_end_x = -1.0
    mid_z = 0.0
    blocks = []
    for flight in range(2 if level >= 4 else 1):
        if flight == 1:
            mid_x, mid_z = x, z
            x += uniform(2.2, 2.5)
            mid_end_x = x
            # Stagger the blocks, keeping a clear passage beside each.
            side = rng.choice([-1, 1])
            for offset in (0.65, 1.45):
                blocks.append(Block(mid_x + offset + uniform(-0.1, 0.1),
                                    side * uniform(0.45, 0.92), uniform(0.20, 0.38),
                                    uniform(0.55, 1.0), uniform(0.06, 0.15)))
                side *= -1
        count = rng.integers(3, 6) if level == 2 else rng.integers(4, 7)
        rise = uniform(0.03, 0.08) if level == 2 else uniform(0.10, 0.18)
        tread = uniform(0.34, 0.40)
        for step in range(count):
            if step:
                x += tread if level <= 3 else uniform(0.31, 0.39)
            z += rise if level <= 3 else uniform(0.08, 0.15 + 0.03 * flight)
            steps.append((x, z))
    return Course(x, z, tuple(steps), mid_x, mid_end_x, mid_z, tuple(rough), tuple(blocks))


def _practice(level: int, rng: np.random.Generator) -> Course:
    """Isolate the approach and a single riser before asking for a flight."""
    uniform = rng.uniform
    if level == 0:
        return _course(0, rng)
    if level == 1:
        # A mild ramp and descent, flat again before the stop zone.
        peak = uniform(0.012, 0.024)
        rough = ((0.8, 0., 0.), (1.45, peak, peak), (2.1, 0., 0.))
        return Course(uniform(2.4, 2.8), 0., rough=rough)
    if level <= 4:
        x = uniform(1.1, 1.65)
        rise = (0.02, 0.05, 0.08)[level - 2]
        return Course(x, rise, steps=((x, rise),))

    # A short undulation followed by a flat bypass and the last training riser.
    rough = ((0.80, 0., 0.), (1.25, uniform(0.01, 0.025), uniform(0.01, 0.025)),
             (1.70, 0., 0.))
    block = Block(2.05, rng.choice([-1, 1]) * uniform(0.5, 0.8), 0.25, 0.6, 0.06)
    x, rise = uniform(2.75, 3.0), uniform(0.10, 0.14)
    return Course(x, rise, steps=((x, rise),), rough=rough, blocks=(block,))


def _single_step(level: int, rng: np.random.Generator, *, near: bool) -> Course:
    """V4 single-step drills, including flat controls with the same approach."""
    x = rng.uniform(0.55, 0.75) if near else rng.uniform(0.85, 1.25)
    if level == 0:
        return Course(x, 0.)
    # Adjacent levels meet, giving continuous coverage from 5 to 55 mm.
    rise = rng.uniform(level - 0.5, level + 0.5) * 0.01
    return Course(x, rise, steps=((x, rise),))


def layouts(seed: int, cols: int, stage: str | None = None) -> list[list[Course]]:
    """Independent variant seeds keep a lane unchanged when the batch width changes."""
    if cols < 1:
        raise ValueError("At least one terrain variant is required.")
    if stage in ("balance", "walk", "v4_stand", "v4_march", "v4_walk"):
        # Keep the six-row importer shape, but allow plenty of flat braking space.
        return [[Course(6., 0.) for _ in range(cols)] for _ in range(6)]
    if stage in ("v4_step", "v4_climb"):
        generate = partial(_single_step, near=stage == "v4_step")
    elif stage in ("terrain", "residual"):
        generate = _practice
    elif stage in (None, "stairs", "full", "v4_stairs", "v4_full"):
        generate = _course
    else:
        raise ValueError(f"Unknown terrain stage: {stage}")
    return [[generate(row, np.random.default_rng([seed, row, col])) for col in range(cols)]
            for row in range(6)]


# USD displayColor is linear. Keep separate vertices at color boundaries.
START, ROAD, WALL = (33, 91, 132), (95, 116, 137), (22, 35, 52)
LIP, GOAL, HAZARD = (222, 170, 65), (20, 145, 83), (218, 69, 20)


def _surfaces(course: Course):
    """Yield consistently wound quads, without superimposing colored decals."""
    w = course.half_width
    bottom = -0.3

    def strip(x, a, b=None):
        return (x, -w, a), (x, w, a if b is None else b)

    left, right = strip(SPAWN_EDGE, 0)
    lo, hi = strip(SPAWN_EDGE, bottom)
    yield WALL, (lo, left, right, hi)

    def advance(x, a, color, b=None):
        nonlocal left, right, lo, hi
        nl, nr = strip(x, a, b)
        yield color, (left, nl, nr, right)
        if x > left[0]:
            low, high = strip(x, bottom)
            yield WALL, (lo, low, nl, left)
            yield WALL, (hi, right, nr, high)
            lo, hi = low, high
        left, right = nl, nr

    # Near-step drills may end the approach before the usual colour boundary.
    yield from advance(min(0.7, course.top_x - 0.08), 0.0, START)
    for x, a, b in course.rough:
        yield from advance(x, a, ROAD, b)
    for x, z in course.steps:
        yield from advance(x, left[2], ROAD)
        yield from advance(x, z, WALL)
        yield from advance(x + 0.04, z, LIP)
    if not course.steps:
        yield from advance(course.top_x, course.top_z, ROAD)
    yield from advance(course.end_x, course.top_z, GOAL)
    yield WALL, (lo, hi, right, left)

    for block in course.blocks:
        # Open base meets the uninterrupted landing. No duplicate bottom faces.
        x0, x1 = block.x - block.length / 2, block.x + block.length / 2
        y0, y1 = block.y - block.width / 2, block.y + block.width / 2
        base = [(x, y, course.mid_z) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        cap = [(x, y, z + block.height) for x, y, z in base]
        yield HAZARD, cap
        for i in range(4):
            yield HAZARD, (base[i - 1], base[i], cap[i], cap[i - 1])


class CourseGenerator:
    """TerrainImporter adapter. A single static collision mesh serves all robots."""

    def __init__(self, cfg, device="cpu"):
        import trimesh

        if cfg.num_rows != 6:
            raise ValueError("The H1 curriculum uses exactly six rows.")
        self.flat_patches = {}
        self.terrain_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3), dtype=np.float32)
        vertices, colors = [], []
        for row, courses in enumerate(layouts(cfg.seed, cfg.num_cols, getattr(cfg, "stage", None))):
            for col, course in enumerate(courses):
                if getattr(cfg, "repeat_lane", False):
                    course = courses[0]
                origin = self.terrain_origins[row, col]
                origin[:2] = ((row - 2.5) * TILE_SIZE[0], (col - (cfg.num_cols - 1) / 2) * TILE_SIZE[1])
                if getattr(cfg, "only_level", None) not in (None, row):
                    continue
                for color, quad in _surfaces(course):
                    vertices.append(np.asarray(quad) + origin)
                    colors.append((*color, 255))
        faces = np.arange(len(vertices))[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])
        self.terrain_mesh = trimesh.Trimesh(
            vertices=np.vstack(vertices), faces=faces.reshape(-1, 3),
            vertex_colors=np.repeat(np.uint8(colors), 4, axis=0), process=False,
        )
