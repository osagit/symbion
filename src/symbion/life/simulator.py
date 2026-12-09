"""Toroidal outer-totalistic Life simulator."""

from __future__ import annotations

import numpy as np

from symbion.life.rules import Rule


def neighbor_count(grid: np.ndarray) -> np.ndarray:
    """Moore neighborhood counts on a torus. The center cell is excluded."""
    values = np.asarray(grid, dtype=np.uint8)
    padded = np.pad(values, 1, mode="wrap")
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )


def step(grid: np.ndarray, rule: Rule) -> np.ndarray:
    """Advance one generation. ``grid`` is not modified."""
    current = np.asarray(grid, dtype=np.uint8)
    birth_lut, survival_lut = rule.tables()
    neighbors = neighbor_count(current)
    nxt = np.where(current != 0, survival_lut[neighbors], birth_lut[neighbors])
    return nxt.astype(np.uint8, copy=True)


def simulate(grid: np.ndarray, rule: Rule, steps: int) -> np.ndarray:
    """Return an array of shape ``(steps + 1, height, width)`` including ``grid``."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    current = np.array(grid, dtype=np.uint8, copy=True)
    history = np.empty((steps + 1, *current.shape), dtype=np.uint8)
    history[0] = current
    birth_lut, survival_lut = rule.tables()
    for index in range(steps):
        neighbors = neighbor_count(current)
        current = np.where(current != 0, survival_lut[neighbors], birth_lut[neighbors]).astype(
            np.uint8, copy=False
        )
        history[index + 1] = current
    return history
