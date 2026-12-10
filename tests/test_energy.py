"""Energy field, fair harvest, starvation, and the zero-cost control."""

import numpy as np

from symbion.life.energy import EnergyConfig, EnergyWorld, _harvest
from symbion.life.percell import step_percell
from symbion.life.rules import Rule


def test_e2_defaults_are_the_fixed_oasis_setting() -> None:
    config = EnergyConfig()
    assert config.n_sources == 4
    assert config.sigma == 7.0
    assert config.regen_rate == 0.2
    assert config.metabolic_cost == 0.04
    assert config.birth_endowment == 0.12
    assert config.initial_reserve == 0.6
    assert config.cost_mode == "flat"
    assert config.side == 108
    assert config.generations == 180


def test_two_claimants_split_a_tile() -> None:
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[2, 2] = 1
    grid[2, 3] = 1
    energy = np.zeros((5, 5), dtype=np.float64)
    energy[2, 2] = 4.0
    reserve = np.zeros((5, 5), dtype=np.float64)
    energy, reserve = _harvest(grid, energy, reserve)
    assert energy[2, 2] == 0.0
    assert reserve[2, 2] == 2.0
    assert reserve[2, 3] == 2.0


def test_starvation_overrides_survival() -> None:
    config = EnergyConfig(
        side=5,
        generations=1,
        seed=0,
        density=1.0,
        mutation_rate=0.0,
        metabolic_cost=1.0,
        birth_endowment=0.0,
        initial_reserve=0.1,
        n_sources=1,
        sigma=0.4,
        capacity_peak=1e-6,
        regen_rate=0.0,
        cost_mode="flat",
    )
    world = EnergyWorld(config)
    world.grid[:] = 0
    world.grid[2, 2] = 1
    world.reserve[:] = 0.0
    world.reserve[2, 2] = 0.1
    world.energy[:] = 0.0
    world.capacity[:] = 0.0
    rule = Rule.parse("B/S012345678")
    world.birth[:] = np.uint16(rule.birth)
    world.survival[:] = np.uint16(rule.survival)
    world.step()
    assert world.grid[2, 2] == 0
    assert world.reserve[2, 2] == 0.0


def test_birth_fails_when_the_parent_cannot_pay() -> None:
    config = EnergyConfig(
        side=7,
        generations=1,
        seed=1,
        mutation_rate=0.0,
        metabolic_cost=0.0,
        birth_endowment=1.0,
        initial_reserve=0.2,
        regen_rate=0.0,
        capacity_peak=1e-9,
        sigma=0.3,
        cost_mode="flat",
    )
    world = EnergyWorld(config)
    world.grid[:] = 0
    world.grid[3, 2:5] = 1
    world.reserve[:] = 0.0
    world.reserve[3, 2:5] = 0.2
    world.energy[:] = 0.0
    world.step()
    # The blinker would have born two cells. They stay dead because 0.2 < 1.
    # The two ends also die under B3/S23, so only the center remains.
    assert world.grid[2, 3] == 0
    assert world.grid[4, 3] == 0
    assert int(world.grid.sum()) == 1


def test_birth_transfers_reserve_from_the_parent() -> None:
    config = EnergyConfig(
        side=7,
        generations=1,
        seed=2,
        mutation_rate=0.0,
        metabolic_cost=0.0,
        birth_endowment=0.4,
        initial_reserve=2.0,
        regen_rate=0.0,
        capacity_peak=1e-9,
        sigma=0.3,
        cost_mode="flat",
    )
    world = EnergyWorld(config)
    world.grid[:] = 0
    world.grid[3, 2:5] = 1
    world.reserve[:] = 0.0
    world.reserve[3, 2:5] = 2.0
    world.energy[:] = 0.0
    before = float(world.reserve[world.grid != 0].sum())
    world.step()
    assert world.grid[2, 3] == 1
    assert world.grid[4, 3] == 1
    assert world.reserve[2, 3] == 0.4
    assert world.reserve[4, 3] == 0.4
    # Dead cells forfeit leftover reserve, so the sum falls, but the gifts remain.
    assert float(world.reserve.sum()) < before
    assert float(world.reserve.sum()) >= 0.8 - 1e-9


def test_zero_cost_matches_plain_per_cell() -> None:
    config = EnergyConfig(
        side=12,
        generations=8,
        seed=4,
        density=0.35,
        mutation_rate=0.01,
        cost_mode="off",
    )
    world = EnergyWorld(config)
    grid = world.grid.copy()
    birth = world.birth.copy()
    survival = world.survival.copy()
    rng = np.random.default_rng()
    rng.bit_generator.state = world.rng.bit_generator.state
    for _ in range(8):
        grid, birth, survival = step_percell(grid, birth, survival, rng, 0.01, "random")
        world.step()
        assert np.array_equal(world.grid, grid)
        assert np.array_equal(world.birth, birth)
        assert np.array_equal(world.survival, survival)


def test_per_s_cost_is_higher_for_more_survival_bits() -> None:
    config = EnergyConfig(
        side=5,
        generations=1,
        seed=0,
        metabolic_cost=0.2,
        birth_endowment=0.0,
        initial_reserve=1.0,
        regen_rate=0.0,
        capacity_peak=1e-12,
        sigma=0.2,
        cost_mode="per_s",
        mutation_rate=0.0,
    )
    world = EnergyWorld(config)
    world.grid[:] = 0
    world.grid[1, 1] = 1
    world.grid[3, 3] = 1
    world.reserve[:] = 0.0
    world.reserve[1, 1] = 1.0
    world.reserve[3, 3] = 1.0
    world.energy[:] = 0.0
    world.birth[:] = np.uint16(0)
    # Bit 0 keeps an isolated cell alive. Counts are 2 and 4.
    world.survival[:] = np.uint16(0)
    world.survival[1, 1] = np.uint16(0b0011)
    world.survival[3, 3] = np.uint16(0b1111)
    world.step()
    # Count 2 pays 0.2. Count 4 pays 0.4. No harvest.
    assert world.grid[1, 1] == 1
    assert world.grid[3, 3] == 1
    assert abs(world.reserve[1, 1] - 0.8) < 1e-9
    assert abs(world.reserve[3, 3] - 0.6) < 1e-9


def test_same_seed_is_deterministic() -> None:
    config = EnergyConfig(side=16, generations=5, seed=9, mutation_rate=0.002)
    first = EnergyWorld(config)
    second = EnergyWorld(config)
    for _ in range(5):
        first.step()
        second.step()
    assert np.array_equal(first.grid, second.grid)
    assert np.array_equal(first.birth, second.birth)
    assert np.allclose(first.reserve, second.reserve)
