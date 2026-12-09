"""Per-cell inheritance reduces to Life when every genome is Life and mutation is 0."""

import numpy as np
import pytest

from symbion.life.percell import PerCellConfig, run_percell, step_percell
from symbion.life.rules import Rule
from symbion.life.simulator import step


def _patterns() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    random_grid = (rng.random((15, 17)) < 0.35).astype(np.uint8)
    blinker = np.zeros((7, 7), dtype=np.uint8)
    blinker[3, 2:5] = 1
    glider = np.zeros((20, 20), dtype=np.uint8)
    glider[2:5, 2:5] = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8)
    return {"random": random_grid, "blinker": blinker, "glider": glider}


@pytest.mark.parametrize("inheritance", ["random", "majority", "neutral"])
@pytest.mark.parametrize("name", ["random", "blinker", "glider"])
def test_uniform_life_without_mutation_matches_global_life(inheritance: str, name: str) -> None:
    rule = Rule.parse("B3/S23")
    grid = _patterns()[name]
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)
    rng = np.random.default_rng(123)
    current = grid.copy()
    for _ in range(12):
        current = step(current, rule)
        grid, birth, survival = step_percell(
            grid, birth, survival, rng, mutation_rate=0.0, inheritance=inheritance
        )
        assert np.array_equal(grid, current)
        assert np.all(birth == rule.birth)
        assert np.all(survival == rule.survival)


def test_mutation_flips_every_bit_of_a_newborn() -> None:
    rule = Rule.life()
    grid = np.zeros((6, 6), dtype=np.uint8)
    grid[2, 1:4] = 1
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)
    new_grid, new_birth, new_survival = step_percell(
        grid,
        birth,
        survival,
        np.random.default_rng(0),
        mutation_rate=1.0,
        inheritance="majority",
    )
    born = (grid == 0) & (new_grid == 1)
    stayed = (grid == 1) & (new_grid == 1)
    assert born.any()
    assert stayed.any()
    assert np.all(new_birth[born] == np.uint16(rule.birth ^ 0x1FF))
    assert np.all(new_survival[born] == np.uint16(rule.survival ^ 0x1FF))
    assert np.all(new_birth[stayed] == rule.birth)
    assert np.all(new_survival[stayed] == rule.survival)


def test_neutral_can_copy_a_cell_that_is_not_a_live_neighbor() -> None:
    rule = Rule.life()
    grid = np.zeros((6, 6), dtype=np.uint8)
    grid[2, 2:5] = 1
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)
    marker = np.uint16(rule.birth ^ 0x1FF)
    birth[0, 0] = marker
    found = False
    for seed in range(300):
        new_grid, new_birth, _new_survival = step_percell(
            grid,
            birth,
            survival,
            np.random.default_rng(seed),
            mutation_rate=0.0,
            inheritance="neutral",
        )
        born = (grid == 0) & (new_grid == 1)
        born[0, 0] = False
        if np.any((new_birth == marker) & born):
            found = True
            break
    assert found
    for seed in range(40):
        new_grid, new_birth, _new_survival = step_percell(
            grid,
            birth,
            survival,
            np.random.default_rng(seed),
            mutation_rate=0.0,
            inheritance="random",
        )
        born = (grid == 0) & (new_grid == 1)
        born[0, 0] = False
        assert not np.any((new_birth == marker) & born)


def test_percell_run_is_deterministic() -> None:
    config = PerCellConfig(width=12, height=11, steps=15, seed=7, mutation_rate=0.05)
    first = run_percell(config)
    second = run_percell(config)
    assert np.array_equal(first["frames"], second["frames"])
    assert first["timeseries"] == second["timeseries"]
    assert (
        first["summary"]["final_dominant_notation"] == second["summary"]["final_dominant_notation"]
    )
