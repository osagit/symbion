"""Per-cell Life with an energy cost of staying alive and of being born.

The field is four fixed Gaussian oases on the torus. Each tile regenerates
toward its local capacity. Live cells harvest their own tile and the Moore
neighborhood, sharing a tile equally, then pay a metabolic cost. Reserve at
zero kills the cell even if its B/S rule would keep it. A birth copies a live
neighbor, as in the per-cell model, and moves a starting reserve from that
parent. If the parent cannot pay, the birth is cancelled.

``cost_mode="off"`` ignores energy, so the grid matches plain per-cell
inheritance. ``cost_mode="per_s"`` scales the metabolic cost by the number of
survival bits divided by two, so Conway pays the flat cost. The oases do not
move.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from symbion.life.percell import _OFFSETS, pack_rules, step_percell, step_percell_events
from symbion.life.rules import Rule
from symbion.life.simulator import neighbor_count


@dataclass(frozen=True, slots=True)
class EnergyConfig:
    """Numeric defaults are the E2 fixed-oasis setting."""

    side: int = 108
    generations: int = 180
    seed: int = 0
    density: float = 0.3
    mutation_rate: float = 0.002
    inheritance: str = "random"
    init_rule: str = "B3/S23"
    n_sources: int = 4
    sigma: float = 7.0
    capacity_peak: float = 1.0
    regen_rate: float = 0.2
    metabolic_cost: float = 0.04
    birth_endowment: float = 0.12
    initial_reserve: float = 0.6
    cost_mode: str = "flat"  # flat, per_s, or off

    def validate(self) -> None:
        if self.side < 3:
            raise ValueError("side must be >= 3")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not 0.0 < self.density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.inheritance not in {"random", "majority", "neutral"}:
            raise ValueError("inheritance must be 'random', 'majority', or 'neutral'")
        if self.n_sources < 1:
            raise ValueError("n_sources must be >= 1")
        if self.sigma <= 0 or self.capacity_peak <= 0 or self.regen_rate < 0:
            raise ValueError("sigma, capacity_peak must be positive and regen_rate >= 0")
        if self.regen_rate > 1:
            raise ValueError("regen_rate must be <= 1")
        if self.metabolic_cost < 0 or self.birth_endowment < 0 or self.initial_reserve < 0:
            raise ValueError("costs and the initial reserve must be >= 0")
        if self.cost_mode not in {"flat", "per_s", "off"}:
            raise ValueError("cost_mode must be 'flat', 'per_s', or 'off'")
        Rule.parse(self.init_rule)

    @property
    def costs_enabled(self) -> bool:
        return self.cost_mode != "off"


def make_capacity(
    side: int,
    rng: np.random.Generator,
    n_sources: int,
    sigma: float,
    peak: float,
) -> np.ndarray:
    """Sum of toroidal Gaussians. Far from every source the capacity is near 0."""
    yy, xx = np.indices((side, side))
    capacity = np.zeros((side, side), dtype=np.float64)
    for _ in range(n_sources):
        cy = int(rng.integers(0, side))
        cx = int(rng.integers(0, side))
        dy = np.abs(yy - cy)
        dx = np.abs(xx - cx)
        dy = np.minimum(dy, side - dy)
        dx = np.minimum(dx, side - dx)
        capacity += peak * np.exp(-(dy * dy + dx * dx) / (2.0 * sigma * sigma))
    return capacity


def _survival_bit_count(survival: np.ndarray) -> np.ndarray:
    counts = np.zeros(survival.shape, dtype=np.float64)
    value = survival.astype(np.uint16)
    for bit in range(9):
        counts += ((value >> np.uint16(bit)) & np.uint16(1)).astype(np.float64)
    return counts


def _live_bit_means(
    grid: np.ndarray, birth: np.ndarray, survival: np.ndarray
) -> tuple[float, float]:
    """Mean survival-bit and birth-bit counts among live cells. Empty is 0."""
    live = grid != 0
    if not np.any(live):
        return 0.0, 0.0
    return (
        float(_survival_bit_count(survival)[live].mean()),
        float(_survival_bit_count(birth)[live].mean()),
    )


def _harvest(
    grid: np.ndarray, energy: np.ndarray, reserve: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Split each tile equally among live cells that claim it, then empty the tile."""
    live = grid != 0
    claimants = neighbor_count(live).astype(np.float64) + live.astype(np.float64)
    share = np.zeros_like(energy)
    np.divide(energy, claimants, out=share, where=claimants > 0)
    gathered = share * live
    for dy, dx in _OFFSETS:
        gathered = gathered + np.roll(np.roll(share, -dy, axis=0), -dx, axis=1) * live
    reserve = reserve + gathered
    energy = np.where(claimants > 0, 0.0, energy)
    return energy, reserve


def _restore_cancelled_births(
    birth: np.ndarray,
    survival: np.ndarray,
    old_birth: np.ndarray,
    old_survival: np.ndarray,
    cancelled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    birth = np.where(cancelled, old_birth, birth).astype(np.uint16, copy=False)
    survival = np.where(cancelled, old_survival, survival).astype(np.uint16, copy=False)
    return birth, survival


class EnergyWorld:
    """One seeded world. The Life rng is separate from the oasis rng."""

    def __init__(self, config: EnergyConfig) -> None:
        config.validate()
        self.config = config
        life_rng, oasis_rng = _split_rngs(config.seed)
        self.rng = life_rng
        rule = Rule.parse(config.init_rule)
        self.grid = (life_rng.random((config.side, config.side)) < config.density).astype(np.uint8)
        self.birth = np.full(self.grid.shape, np.uint16(rule.birth), dtype=np.uint16)
        self.survival = np.full(self.grid.shape, np.uint16(rule.survival), dtype=np.uint16)
        self.capacity = make_capacity(
            config.side, oasis_rng, config.n_sources, config.sigma, config.capacity_peak
        )
        self.energy = self.capacity.copy()
        self.reserve = np.where(self.grid != 0, config.initial_reserve, 0.0).astype(np.float64)

    def step(self) -> float:
        """Advance one generation. Return the fraction of cells that flipped."""
        config = self.config
        previous = self.grid
        if not config.costs_enabled:
            self.grid, self.birth, self.survival = step_percell(
                self.grid,
                self.birth,
                self.survival,
                self.rng,
                config.mutation_rate,
                config.inheritance,
            )
            self.reserve = np.where(self.grid != 0, self.reserve, 0.0)
            return float(np.mean(self.grid != previous))

        self.energy = self.energy + config.regen_rate * (self.capacity - self.energy)
        np.clip(self.energy, 0.0, self.capacity, out=self.energy)
        self.energy, self.reserve = _harvest(self.grid, self.energy, self.reserve)
        self._pay_metabolism()
        starved = (previous != 0) & (self.reserve <= 0.0)

        old_birth = self.birth
        old_survival = self.survival
        (
            nxt,
            new_birth,
            new_survival,
            born,
            parent_y,
            parent_x,
            _mutated,
        ) = step_percell_events(
            previous,
            old_birth,
            old_survival,
            self.rng,
            config.mutation_rate,
            config.inheritance,
        )
        nxt = nxt.copy()
        nxt[starved] = 0
        self.reserve = np.where(starved, 0.0, self.reserve)

        if config.birth_endowment > 0 and np.any(born):
            cancelled = self._charge_births(nxt, born, parent_y, parent_x)
            new_birth, new_survival = _restore_cancelled_births(
                new_birth, new_survival, old_birth, old_survival, cancelled
            )
            nxt[cancelled] = 0
        elif np.any(born):
            self.reserve[born & (nxt != 0)] = 0.0

        self.reserve = np.where(nxt != 0, self.reserve, 0.0)
        self.grid = nxt.astype(np.uint8, copy=False)
        self.birth = new_birth
        self.survival = new_survival
        return float(np.mean(self.grid != previous))

    def _pay_metabolism(self) -> None:
        config = self.config
        live = self.grid != 0
        if config.cost_mode == "per_s":
            bits = _survival_bit_count(self.survival)
            cost = config.metabolic_cost * (bits / 2.0)
        else:
            cost = config.metabolic_cost
        self.reserve = np.where(live, self.reserve - cost, self.reserve)
        np.maximum(self.reserve, 0.0, out=self.reserve)

    def _charge_births(
        self,
        nxt: np.ndarray,
        born: np.ndarray,
        parent_y: np.ndarray,
        parent_x: np.ndarray,
    ) -> np.ndarray:
        """Return the mask of births that were refused. Row-major, deterministic."""
        endowment = self.config.birth_endowment
        cancelled = np.zeros(nxt.shape, dtype=bool)
        ys, xs = np.nonzero(born & (nxt != 0))
        for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
            py = int(parent_y[y, x])
            px = int(parent_x[y, x])
            if py < 0 or px < 0 or self.reserve[py, px] < endowment:
                cancelled[y, x] = True
                continue
            self.reserve[py, px] -= endowment
            self.reserve[y, x] = endowment
        return cancelled


def _split_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    sequence = np.random.SeedSequence(int(seed))
    life_seed, oasis_seed = sequence.spawn(2)
    return np.random.default_rng(life_seed), np.random.default_rng(oasis_seed)


def spatial_link(grid: np.ndarray, capacity: np.ndarray) -> tuple[float, float]:
    """Return ``(pearson(live, capacity), enrichment)``.

    Enrichment is the mean capacity under live cells divided by the mean
    capacity of the grid. Empty populations report 0.
    """
    live = grid.astype(np.float64)
    flat_live = live.ravel()
    flat_capacity = capacity.ravel()
    if float(flat_live.std()) < 1e-12 or float(flat_capacity.std()) < 1e-12:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(flat_live, flat_capacity)[0, 1])
    if not np.any(grid):
        return correlation, 0.0
    mean_live = float(capacity[grid != 0].mean())
    mean_all = float(capacity.mean())
    enrichment = mean_live / mean_all if mean_all > 0 else 0.0
    return correlation, enrichment


def rule_diversity(grid: np.ndarray, birth: np.ndarray, survival: np.ndarray) -> int:
    live = grid != 0
    if not np.any(live):
        return 0
    packed = pack_rules(birth, survival)[live]
    return int(np.unique(packed).size)


def simulate_metrics(config: EnergyConfig) -> dict[str, np.ndarray | float | list]:
    """Track S/B bits, activity, diversity, population, and the spatial link."""
    world = EnergyWorld(config)
    steps = config.generations
    mean_s = np.zeros(steps + 1)
    mean_b = np.zeros(steps + 1)
    activity = np.zeros(steps + 1)
    diversity = np.zeros(steps + 1)
    population = np.zeros(steps + 1)
    correlation = np.zeros(steps + 1)
    enrichment = np.zeros(steps + 1)

    def store(index: int, flip: float) -> None:
        mean_s[index], mean_b[index] = _live_bit_means(world.grid, world.birth, world.survival)
        activity[index] = flip
        diversity[index] = rule_diversity(world.grid, world.birth, world.survival)
        population[index] = float(world.grid.mean())
        correlation[index], enrichment[index] = spatial_link(world.grid, world.capacity)

    store(0, 0.0)
    for index in range(1, steps + 1):
        flip = world.step()
        store(index, flip)
    return {
        "mean_s": mean_s,
        "mean_b": mean_b,
        "activity": activity,
        "diversity": diversity,
        "population": population,
        "correlation": correlation,
        "enrichment": enrichment,
        "capacity_mean": float(world.capacity.mean()),
        "config": asdict(config),
    }
