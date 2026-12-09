"""Clip coloring, HUD text, and the generation schedule. No video encode."""

import numpy as np

from symbion.life.clip import (
    conway_packed,
    generation_schedule,
    genome_colors,
    hud_line,
    render_grid,
    rule_stats,
)
from symbion.life.rules import Rule


def test_schedule_covers_the_run_and_is_monotone() -> None:
    schedule = generation_schedule(450, 360)
    assert schedule.shape == (450,)
    assert int(schedule[0]) == 0
    assert int(schedule[-1]) == 359
    assert np.all(np.diff(schedule.astype(np.int32)) >= 0)


def test_opening_lingers_then_reaches_the_last_generation() -> None:
    schedule = generation_schedule(450, 360, opening_frames=60, opening_generations=20)
    assert int(schedule[0]) == 0
    assert int(schedule[59]) == 20
    assert int(schedule[60]) == 20
    assert int(schedule[-1]) == 359
    assert np.all(np.diff(schedule.astype(np.int32)) >= 0)


def test_hud_line_matches_the_social_format() -> None:
    assert hud_line(123, 1211, 0.042, 0) == "gen=123  rules=1,211  conway=4.2%  seed=0"


def test_conway_is_cyan_and_other_genomes_are_stable_neon() -> None:
    conway = conway_packed()
    other = conway ^ 0x1
    packed = np.array([[conway, other], [other, conway]], dtype=np.uint32)
    first = genome_colors(packed, conway)
    second = genome_colors(packed, conway)
    assert np.array_equal(first, second)
    assert np.array_equal(first[0, 0], np.array([0, 255, 255], dtype=np.uint8))
    assert not np.array_equal(first[0, 1], np.array([0, 255, 255], dtype=np.uint8))
    assert int(first[0, 1].max()) == 255
    assert int(first[0, 1].min()) == 0


def test_dead_cells_are_black_and_live_conway_is_cyan() -> None:
    rule = Rule.life()
    grid = np.zeros((4, 4), dtype=np.uint8)
    grid[1, 1] = 1
    grid[2, 2] = 1
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)
    birth[2, 2] = np.uint16(rule.birth ^ 0x1)
    frame = render_grid(grid, birth, survival, generation=3, seed=0, scale=2)
    assert frame.shape == (8, 8, 3)
    assert np.array_equal(frame[0, 0], np.zeros(3, dtype=np.uint8))
    assert np.array_equal(frame[2, 2], np.array([0, 255, 255], dtype=np.uint8))
    n_rules, fraction = rule_stats(grid, birth, survival, conway_packed())
    assert n_rules == 2
    assert fraction == 0.5
