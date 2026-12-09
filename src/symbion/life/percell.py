"""Per-cell rules inherited from a live neighbor at birth.

Every cell carries a birth mask and a survival mask. A newborn copies a parent
among the live Moore neighbors (random, or a strict bit-wise majority) and then
flips each of the 18 bits with probability ``mutation_rate``. Survivors keep
their genome. A birth with no live neighbor, which only happens if birth-on-zero
is allowed, keeps the cell's previous genome and is not mutated.

With ``mutation_rate == 0`` and every cell holding the same rule, the grid
matches the global simulator for that rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from symbion.life.rules import Rule
from symbion.life.simulator import neighbor_count

_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass(frozen=True, slots=True)
class PerCellConfig:
    width: int = 64
    height: int = 64
    steps: int = 200
    seed: int = 0
    density: float = 0.3
    mutation_rate: float = 0.02
    inheritance: str = "random"
    init_rule: str = "B3/S23"

    def validate(self) -> None:
        if self.width < 3 or self.height < 3:
            raise ValueError("grid width and height must be >= 3")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if not 0.0 < self.density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.inheritance not in {"random", "majority"}:
            raise ValueError("inheritance must be 'random' or 'majority'")
        Rule.parse(self.init_rule)


def pack_rules(birth: np.ndarray, survival: np.ndarray) -> np.ndarray:
    return birth.astype(np.uint32) | (survival.astype(np.uint32) << np.uint32(9))


def notation_of_packed(packed: int) -> str:
    return Rule(int(packed) & 0x1FF, (int(packed) >> 9) & 0x1FF).notation()


def _stack(values: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.roll(np.roll(values, dy, axis=0), dx, axis=1) for dy, dx in _OFFSETS],
        axis=0,
    )


def apply_masks(grid: np.ndarray, birth: np.ndarray, survival: np.ndarray) -> np.ndarray:
    """One outer-totalistic step with a distinct rule on every cell."""
    neighbors = neighbor_count(grid).astype(np.uint16, copy=False)
    birth_bit = ((birth >> neighbors) & np.uint16(1)).astype(np.uint8)
    survival_bit = ((survival >> neighbors) & np.uint16(1)).astype(np.uint8)
    nxt = np.where(grid != 0, survival_bit, birth_bit)
    return nxt.astype(np.uint8, copy=False)


def _mutate_born(
    birth: np.ndarray,
    survival: np.ndarray,
    born: np.ndarray,
    rng: np.random.Generator,
    rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    if rate <= 0 or not np.any(born):
        return birth, survival
    birth = birth.copy()
    survival = survival.copy()
    for bit in range(9):
        flag = np.uint16(1 << bit)
        flip_birth = born & (rng.random(born.shape) < rate)
        flip_survival = born & (rng.random(born.shape) < rate)
        birth[flip_birth] = birth[flip_birth] ^ flag
        survival[flip_survival] = survival[flip_survival] ^ flag
    return birth, survival


def inherit(
    old_grid: np.ndarray,
    new_grid: np.ndarray,
    birth: np.ndarray,
    survival: np.ndarray,
    rng: np.random.Generator,
    mutation_rate: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Copy a parent genome onto cells that just became alive, then mutate."""
    alive = _stack(old_grid)
    has_parent = alive.sum(axis=0) > 0
    born = (old_grid == 0) & (new_grid == 1) & has_parent
    if not np.any(born):
        return birth, survival

    birth_stack = _stack(birth)
    survival_stack = _stack(survival)
    if mode == "random":
        scores = np.where(alive > 0, rng.random(alive.shape), -1.0)
        parent = scores.argmax(axis=0)
        ys, xs = np.indices(old_grid.shape)
        chosen_birth = birth_stack[parent, ys, xs]
        chosen_survival = survival_stack[parent, ys, xs]
    elif mode == "majority":
        weights = alive.astype(np.uint16)
        counts = weights.sum(axis=0)
        chosen_birth = np.zeros(old_grid.shape, dtype=np.uint16)
        chosen_survival = np.zeros(old_grid.shape, dtype=np.uint16)
        for bit in range(9):
            birth_votes = (((birth_stack >> bit) & np.uint16(1)) * weights).sum(axis=0)
            survival_votes = (((survival_stack >> bit) & np.uint16(1)) * weights).sum(axis=0)
            # Strict majority. A tie leaves the bit unset. Uniform parents never tie.
            chosen_birth |= (birth_votes * 2 > counts).astype(np.uint16) << np.uint16(bit)
            chosen_survival |= (survival_votes * 2 > counts).astype(np.uint16) << np.uint16(bit)
    else:
        raise ValueError("inheritance must be 'random' or 'majority'")

    birth = np.where(born, chosen_birth, birth).astype(np.uint16, copy=False)
    survival = np.where(born, chosen_survival, survival).astype(np.uint16, copy=False)
    return _mutate_born(birth, survival, born, rng, mutation_rate)


def step_percell(
    grid: np.ndarray,
    birth: np.ndarray,
    survival: np.ndarray,
    rng: np.random.Generator,
    mutation_rate: float,
    inheritance: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(next_grid, next_birth, next_survival)``."""
    nxt = apply_masks(grid, birth, survival)
    next_birth, next_survival = inherit(grid, nxt, birth, survival, rng, mutation_rate, inheritance)
    return nxt, next_birth, next_survival


def _entropy(packed: np.ndarray) -> float:
    if packed.size == 0:
        return 0.0
    _values, counts = np.unique(packed, return_counts=True)
    probs = counts.astype(np.float64) / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


def _snapshot(grid: np.ndarray, birth: np.ndarray, survival: np.ndarray) -> dict:
    packed = pack_rules(birth, survival)
    live = grid != 0
    live_packed = packed[live]
    unique_rules = int(np.unique(packed).size)
    unique_live = int(np.unique(live_packed).size) if live_packed.size else 0
    if live_packed.size == 0:
        dominant = ""
        fraction = 0.0
    else:
        values, counts = np.unique(live_packed, return_counts=True)
        winner = int(np.argmax(counts))
        dominant = notation_of_packed(int(values[winner]))
        fraction = float(counts[winner] / live_packed.size)
    return {
        "density": float(grid.mean()),
        "unique_rules": unique_rules,
        "unique_live_rules": unique_live,
        "dominant_notation": dominant,
        "dominant_fraction": fraction,
        "rule_entropy": _entropy(packed),
    }


def _top_rules(
    grid: np.ndarray, birth: np.ndarray, survival: np.ndarray, limit: int = 5
) -> list[dict]:
    packed = pack_rules(birth, survival)
    live = packed[grid != 0]
    if live.size == 0:
        return []
    values, counts = np.unique(live, return_counts=True)
    order = np.argsort(-counts)
    total = int(live.size)
    rows = []
    for index in order[:limit]:
        rows.append(
            {
                "notation": notation_of_packed(int(values[index])),
                "count": int(counts[index]),
                "fraction": float(counts[index] / total),
            }
        )
    return rows


def run_percell(config: PerCellConfig | None = None) -> dict:
    """Simulate inherited per-cell rules. The summary is JSON-ready.

    The returned dict also holds numpy arrays under ``_arrays`` for figures.
    Callers that write JSON should drop that key.
    """
    if config is None:
        config = PerCellConfig()
    config.validate()
    rng = np.random.default_rng(config.seed)
    grid = (rng.random((config.height, config.width)) < config.density).astype(np.uint8)
    rule = Rule.parse(config.init_rule)
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)

    frames = np.empty((config.steps + 1, *grid.shape), dtype=np.uint8)
    frames[0] = grid
    rows = [_snapshot(grid, birth, survival)]
    for index in range(1, config.steps + 1):
        grid, birth, survival = step_percell(
            grid, birth, survival, rng, config.mutation_rate, config.inheritance
        )
        frames[index] = grid
        rows.append(_snapshot(grid, birth, survival))

    summary = {
        "config": asdict(config),
        "initial_density": rows[0]["density"],
        "final_density": rows[-1]["density"],
        "initial_unique_rules": rows[0]["unique_rules"],
        "final_unique_rules": rows[-1]["unique_rules"],
        "max_unique_rules": int(max(row["unique_rules"] for row in rows)),
        "final_unique_live_rules": rows[-1]["unique_live_rules"],
        "final_dominant_notation": rows[-1]["dominant_notation"],
        "final_dominant_fraction": rows[-1]["dominant_fraction"],
        "final_rule_entropy": rows[-1]["rule_entropy"],
        "top_live_rules": _top_rules(grid, birth, survival),
    }
    return {
        "summary": summary,
        "timeseries": rows,
        "frames": frames,
        "final_grid": grid,
        "final_birth": birth,
        "final_survival": survival,
    }
