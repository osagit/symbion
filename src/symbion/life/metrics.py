"""Fitness of a Life-like trajectory.

The score rewards sustained, structured activity. Three failure modes are
penalized: death, saturation, and pure periodic stasis (the whole late
trajectory is a short cycle).

Three components, each in ``[0, 1]``, have equal weight:

- activity: late density away from empty and full
- change: late Hamming rate, high inside a band of ongoing but non-chaotic change
- complexity: average of a neighborhood-entropy peak and a zlib-ratio peak

When the late window repeats with a short global period, change and complexity
are multiplied by ``STASIS_FACTOR``. Death and saturation bypass the weighted
sum and return a small score proportional to how long the grid stayed alive.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

DENSITY_LO = 0.005
DENSITY_HI = 0.90
ACTIVITY_LO = 0.03
ACTIVITY_HI = 0.45
ACTIVITY_ZERO_AT = 0.80
CHANGE_LO = 0.01
CHANGE_HI = 0.22
CHANGE_ZERO_AT = 0.45
STASIS_MAX_PERIOD = 12
STASIS_FACTOR = 0.25
ENTROPY_CENTER = 0.40
ENTROPY_SIGMA = 0.18
ZLIB_CENTER = 0.45
ZLIB_SIGMA = 0.20
ZLIB_LEVEL = 1
WEIGHT_ACTIVITY = 1.0 / 3.0
WEIGHT_CHANGE = 1.0 / 3.0
WEIGHT_COMPLEXITY = 1.0 / 3.0

COMPONENT_KEYS = (
    "fitness",
    "activity",
    "change",
    "complexity",
    "entropy",
    "compression_ratio",
    "final_density",
    "late_change",
    "survival",
    "period",
    "periodic_stasis",
    "died",
    "saturated",
    "unique_late_states",
)


def band_score(value: float, low: float, high: float, right_zero: float) -> float:
    """1 inside ``[low, high]``, linear down to 0 at 0 and at ``right_zero``."""
    if value < low:
        if low <= 0:
            return 0.0
        return max(0.0, value / low)
    if value <= high:
        return 1.0
    if value >= right_zero or right_zero <= high:
        return 0.0
    return (right_zero - value) / (right_zero - high)


def gaussian_score(value: float, center: float, sigma: float) -> float:
    z = (value - center) / sigma
    return math.exp(-0.5 * z * z)


def neighborhood_entropy(frame: np.ndarray) -> float:
    """Shannon entropy of the 3x3 patterns, divided by ``log2(512)``."""
    acc = np.zeros(frame.shape, dtype=np.uint16)
    bit = 0
    for dy in (-1, 0, 1):
        rolled = np.roll(frame, dy, axis=0)
        for dx in (-1, 0, 1):
            acc |= np.roll(rolled, dx, axis=1).astype(np.uint16) << np.uint16(bit)
            bit += 1
    counts = np.bincount(acc.ravel(), minlength=512)
    total = int(counts.sum())
    if total == 0:
        return 0.0
    positive = counts[counts > 0].astype(np.float64)
    probs = positive / total
    entropy = float(-(probs * np.log2(probs)).sum())
    return entropy / 9.0


def compression_ratio(sample: np.ndarray) -> float:
    """``len(zlib(packed bits)) / len(packed bits)``. Higher is less compressible."""
    flat = np.ascontiguousarray(sample, dtype=np.uint8).reshape(-1)
    raw = np.packbits(flat).tobytes()
    if not raw:
        return 0.0
    return len(zlib.compress(raw, level=ZLIB_LEVEL)) / len(raw)


def shortest_period(frames: np.ndarray, max_period: int) -> int | None:
    """Smallest ``p`` such that the whole series has period ``p``, or ``None``."""
    length = int(frames.shape[0])
    limit = min(max_period, length - 1)
    for period in range(1, limit + 1):
        if np.array_equal(frames[period:], frames[:-period]):
            return period
    return None


def score_history(history: np.ndarray) -> tuple[float, dict[str, float]]:
    """Score a binary history of shape ``(time, height, width)``."""
    if history.ndim != 3:
        raise ValueError("history must have shape (time, height, width)")
    length = int(history.shape[0])
    densities = history.mean(axis=(1, 2))
    tail = max(1, length // 10)
    final_density = float(densities[-tail:].mean()) if length else 0.0
    alive = (densities > DENSITY_LO) & (densities < DENSITY_HI)
    survival = float(alive.mean()) if length else 0.0
    parts = {key: 0.0 for key in COMPONENT_KEYS}
    parts["final_density"] = final_density
    parts["survival"] = survival

    if final_density < DENSITY_LO or final_density > DENSITY_HI:
        parts["died"] = 1.0 if final_density < DENSITY_LO else 0.0
        parts["saturated"] = 1.0 if final_density > DENSITY_HI else 0.0
        fitness = 0.05 * survival
        parts["fitness"] = fitness
        return fitness, parts

    diffs = (history[1:] != history[:-1]).mean(axis=(1, 2)) if length > 1 else np.zeros(0)
    split = length // 2
    late = history[split:]
    if diffs.size == 0:
        late_change = 0.0
    elif split == 0:
        late_change = float(diffs.mean())
    else:
        late_change = float(diffs[split - 1 :].mean())

    activity = band_score(final_density, ACTIVITY_LO, ACTIVITY_HI, ACTIVITY_ZERO_AT)
    change = band_score(late_change, CHANGE_LO, CHANGE_HI, CHANGE_ZERO_AT)

    sample_n = min(6, int(late.shape[0]))
    sample_idx = np.linspace(0, late.shape[0] - 1, num=sample_n, dtype=int)
    sample = late[np.unique(sample_idx)]
    entropy = float(np.mean([neighborhood_entropy(frame) for frame in sample]))
    ratio = compression_ratio(sample)
    complexity = 0.5 * (
        gaussian_score(entropy, ENTROPY_CENTER, ENTROPY_SIGMA)
        + gaussian_score(ratio, ZLIB_CENTER, ZLIB_SIGMA)
    )

    period = shortest_period(late, STASIS_MAX_PERIOD)
    periodic = period is not None
    if periodic:
        change *= STASIS_FACTOR
        complexity *= STASIS_FACTOR

    fitness = WEIGHT_ACTIVITY * activity + WEIGHT_CHANGE * change + WEIGHT_COMPLEXITY * complexity
    unique_late = float(len({frame.tobytes() for frame in late}))
    parts.update(
        {
            "fitness": float(fitness),
            "activity": float(activity),
            "change": float(change),
            "complexity": float(complexity),
            "entropy": entropy,
            "compression_ratio": float(ratio),
            "late_change": float(late_change),
            "period": float(period or 0),
            "periodic_stasis": 1.0 if periodic else 0.0,
            "unique_late_states": unique_late,
        }
    )
    return float(fitness), parts
