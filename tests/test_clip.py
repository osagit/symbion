"""Clip coloring, HUD text, and the generation schedule. No video encode."""

import numpy as np

from symbion.life.clip import (
    conway_packed,
    generation_schedule,
    genome_colors,
    genome_hues,
    hud_line,
    render_grid,
    rule_stats,
    waypoint_schedule,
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


def test_conway_is_cyan_and_a_one_bit_child_stays_nearby() -> None:
    conway = conway_packed()
    other = conway ^ 0x1
    far = conway ^ (0x1 | 0x4 | 0x10)
    packed = np.array([conway, other, far], dtype=np.uint32)
    hues = genome_hues(packed, conway)
    colors = genome_colors(packed, conway)
    assert np.array_equal(colors, genome_colors(packed, conway))
    assert np.array_equal(colors[0], np.array([0, 255, 255], dtype=np.uint8))
    assert abs(float(hues[1] - hues[0])) < abs(float(hues[2] - hues[0]))
    assert not np.array_equal(colors[1], colors[0])
    assert int(colors[1].max()) == 255
    assert int(colors[1, 0]) < 40
    assert int(colors[1, 1]) > 160
    assert int(colors[1, 2]) > 160


def test_waypoint_schedule_lingers_then_accelerates() -> None:
    schedule = waypoint_schedule(450, [(0, 0), (29, 36), (239, 160), (449, 279)])
    assert int(schedule[0]) == 0
    assert int(schedule[29]) == 36
    assert int(schedule[239]) == 160
    assert int(schedule[-1]) == 279
    assert np.all(np.diff(schedule.astype(np.int32)) >= 0)


def test_survival_palette_tracks_the_bit_count() -> None:
    from symbion.life.clip import SURVIVAL_PALETTE, survival_colors, survival_counts

    rule = Rule.life()
    survival = np.array(
        [
            [rule.survival, rule.survival | 0x10, rule.survival | 0x10 | 0x01],
            [0x1, 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20, rule.survival],
        ],
        dtype=np.uint16,
    )
    counts = survival_counts(survival)
    assert int(counts[0, 0]) == 2
    assert int(counts[0, 1]) == 3
    assert int(counts[0, 2]) == 4
    assert int(counts[1, 0]) == 1
    assert int(counts[1, 1]) == 6
    colors = survival_colors(survival)
    assert np.array_equal(colors[0, 0], SURVIVAL_PALETTE[2])
    assert np.array_equal(colors[0, 1], SURVIVAL_PALETTE[3])
    assert np.array_equal(colors[0, 2], SURVIVAL_PALETTE[4])
    assert np.array_equal(colors[1, 0], SURVIVAL_PALETTE[1])
    assert np.array_equal(colors[1, 1], SURVIVAL_PALETTE[6])
    assert np.array_equal(colors[0, 0], np.array([0, 255, 255], dtype=np.uint8))


def test_lineage_jump_is_large_and_copies_match_the_parent() -> None:
    from symbion.life.clip import shift_lineage_hues

    rule = Rule.life()
    hue = np.full((2, 2), 0.5)
    born = np.zeros((2, 2), dtype=bool)
    born[0, 0] = True
    born[0, 1] = True
    mutated = born.copy()
    mutated[0, 1] = False
    parent_y = np.array([[1, 1], [0, 0]], dtype=np.int32)
    parent_x = np.array([[1, 1], [0, 0]], dtype=np.int32)
    birth = np.full((2, 2), np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full((2, 2), np.uint16(rule.survival), dtype=np.uint16)
    birth[0, 0] = np.uint16(rule.birth ^ 0x1)
    updated = shift_lineage_hues(
        hue,
        born,
        mutated,
        parent_y,
        parent_x,
        birth,
        survival,
        np.random.default_rng(0),
        40.0,
        90.0,
        conway_packed(),
    )
    assert updated[0, 1] == 0.5
    delta = abs(float(updated[0, 0]) - 0.5)
    delta = min(delta, 1.0 - delta)
    assert 40.0 / 360.0 - 1e-9 <= delta <= 90.0 / 360.0 + 1e-9


def test_gap_knocks_out_the_cell_edge() -> None:
    rule = Rule.life()
    grid = np.ones((2, 2), dtype=np.uint8)
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)
    frame = render_grid(grid, birth, survival, generation=0, seed=0, scale=4, gap=1)
    assert frame.shape == (8, 8, 3)
    assert np.array_equal(frame[0, 0], np.array([0, 255, 255], dtype=np.uint8))
    assert np.array_equal(frame[3, 0], np.zeros(3, dtype=np.uint8))
    assert np.array_equal(frame[0, 3], np.zeros(3, dtype=np.uint8))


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
