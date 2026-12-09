"""Global Life simulator: known patterns, torus, fitness penalties."""

import numpy as np

from symbion.life.metrics import score_history
from symbion.life.rules import Rule
from symbion.life.simulator import neighbor_count, simulate, step


def test_neighbor_count_of_one_cell() -> None:
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[2, 2] = 1
    counts = neighbor_count(grid)
    assert int(counts[2, 2]) == 0
    assert int(counts.sum()) == 8
    assert int(counts[1, 1]) == 1
    assert int(counts[1, 2]) == 1
    assert int(counts[3, 3]) == 1


def test_neighbor_count_wraps() -> None:
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[0, 0] = 1
    counts = neighbor_count(grid)
    assert int(counts[0, 0]) == 0
    assert int(counts[0, 1]) == 1
    assert int(counts[1, 0]) == 1
    assert int(counts[4, 4]) == 1
    assert int(counts[4, 0]) == 1
    assert int(counts[0, 4]) == 1


def test_step_does_not_mutate_input() -> None:
    grid = np.zeros((7, 7), dtype=np.uint8)
    grid[3, 2:5] = 1
    before = grid.copy()
    step(grid, Rule.life())
    assert np.array_equal(grid, before)


def test_blinker_period_two() -> None:
    rule = Rule.parse("B3/S23")
    grid = np.zeros((7, 7), dtype=np.uint8)
    grid[3, 2:5] = 1
    vertical = np.zeros_like(grid)
    vertical[2:5, 3] = 1
    once = step(grid, rule)
    assert np.array_equal(once, vertical)
    assert np.array_equal(step(once, rule), grid)


def test_blinker_wraps_on_the_torus() -> None:
    rule = Rule.life()
    grid = np.zeros((6, 6), dtype=np.uint8)
    grid[0, 0] = 1
    grid[0, 1] = 1
    grid[0, 5] = 1
    once = step(grid, rule)
    expected = np.zeros_like(grid)
    expected[0, 0] = 1
    expected[1, 0] = 1
    expected[5, 0] = 1
    assert np.array_equal(once, expected)
    assert np.array_equal(step(once, rule), grid)


def test_glider_translates_after_four_steps() -> None:
    rule = Rule.parse("B3/S23")
    pattern = np.array(
        [
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
        ],
        dtype=np.uint8,
    )
    grid = np.zeros((12, 12), dtype=np.uint8)
    grid[2:5, 2:5] = pattern
    history = simulate(grid, rule, 4)
    expected = np.zeros_like(grid)
    expected[3:6, 3:6] = pattern
    assert np.array_equal(history[4], expected)
    assert np.array_equal(history[0], grid)


def test_empty_and_saturated_score_below_a_glider() -> None:
    rule = Rule.life()
    grid = np.zeros((16, 16), dtype=np.uint8)
    grid[1:4, 1:4] = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8)
    glider = simulate(grid, rule, 24)
    glider_score, parts = score_history(glider)
    empty_score, empty_parts = score_history(np.zeros_like(glider))
    full_score, full_parts = score_history(np.ones_like(glider))
    assert parts["died"] == 0.0
    assert parts["saturated"] == 0.0
    assert empty_parts["died"] == 1.0
    assert full_parts["saturated"] == 1.0
    assert empty_score < glider_score
    assert full_score < glider_score


def test_dead_rule_and_saturating_rule_score_below_life() -> None:
    rng = np.random.default_rng(0)
    grid = (rng.random((24, 24)) < 0.3).astype(np.uint8)
    life = simulate(grid, Rule.life(), 40)
    dead = simulate(grid, Rule.parse("B/S"), 40)
    full = simulate(grid, Rule.parse("B012345678/S012345678"), 40)
    life_score, life_parts = score_history(life)
    dead_score, _dead_parts = score_history(dead)
    full_score, _full_parts = score_history(full)
    assert life_parts["died"] == 0.0
    assert dead_score < life_score
    assert full_score < life_score
