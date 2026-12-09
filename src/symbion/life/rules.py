"""Outer-totalistic Life-like rules in B/S notation.

A rule is two 9-bit masks. Bit k of ``birth`` is set when a dead cell with k
live Moore neighbors becomes alive. Bit k of ``survival`` is set when a live
cell with k live neighbors stays alive. ``B3/S23`` is Conway's Life.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

GENOME_LENGTH = 18
_NOTATION = re.compile(r"^B([0-8]*)/S([0-8]*)$", re.IGNORECASE)

# Names are labels for well-known rules used as genetic material and controls.
# They are not a claim that the search should rediscover them.
KNOWN_RULES: dict[str, str] = {
    "life": "B3/S23",
    "highlife": "B36/S23",
    "morley": "B368/S245",
    "2x2": "B36/S125",
    "daynight": "B3678/S34678",
    "maze": "B3/S12345",
    "seeds": "B2/S",
    "diamoeba": "B35678/S5678",
}

CONTROL_RULES: dict[str, str] = {
    "empty": "B/S",
    "saturate": "B012345678/S012345678",
}


def _mask_from_digits(digits: str) -> int:
    mask = 0
    for char in digits:
        mask |= 1 << int(char)
    return mask


def _digits_from_mask(mask: int) -> str:
    return "".join(str(index) for index in range(9) if mask & (1 << index))


@dataclass(frozen=True, slots=True)
class Rule:
    """Birth and survival bitmasks, each in ``0..511``."""

    birth: int
    survival: int

    def __post_init__(self) -> None:
        birth = int(self.birth)
        survival = int(self.survival)
        if birth != self.birth:
            object.__setattr__(self, "birth", birth)
        if survival != self.survival:
            object.__setattr__(self, "survival", survival)
        if not 0 <= birth <= 0x1FF or not 0 <= survival <= 0x1FF:
            raise ValueError("birth and survival bitmasks must be in 0..511")

    @classmethod
    def parse(cls, text: str) -> Rule:
        """Parse ``B3/S23`` notation.

        Case is ignored, digits are deduplicated, and the canonical form sorts
        neighbor counts in ascending order. Surrounding whitespace is ignored.
        """
        match = _NOTATION.match(text.strip())
        if match is None:
            raise ValueError(f"invalid Life-like rule notation: {text!r}")
        return cls(_mask_from_digits(match.group(1)), _mask_from_digits(match.group(2)))

    @classmethod
    def life(cls) -> Rule:
        return cls.parse("B3/S23")

    @classmethod
    def from_genome(cls, genome: np.ndarray) -> Rule:
        bits = np.asarray(genome, dtype=np.uint8).reshape(-1)
        if bits.shape != (GENOME_LENGTH,):
            raise ValueError(f"genome must have length {GENOME_LENGTH}")
        if np.any(bits > 1):
            raise ValueError("genome bits must be 0 or 1")
        weights = np.uint16(1) << np.arange(9, dtype=np.uint16)
        birth = int(bits[:9].astype(np.uint16) @ weights)
        survival = int(bits[9:].astype(np.uint16) @ weights)
        return cls(birth, survival)

    def notation(self) -> str:
        return f"B{_digits_from_mask(self.birth)}/S{_digits_from_mask(self.survival)}"

    def __str__(self) -> str:
        return self.notation()

    def genome(self) -> np.ndarray:
        """18 bits: birth counts 0..8, then survival counts 0..8."""
        bits = np.zeros(GENOME_LENGTH, dtype=np.uint8)
        for index in range(9):
            bits[index] = (self.birth >> index) & 1
            bits[9 + index] = (self.survival >> index) & 1
        return bits

    def tables(self) -> tuple[np.ndarray, np.ndarray]:
        """Lookup tables of shape (9,) for birth and survival."""
        shift = np.arange(9, dtype=np.uint16)
        birth = ((np.uint16(self.birth) >> shift) & np.uint16(1)).astype(np.uint8)
        survival = ((np.uint16(self.survival) >> shift) & np.uint16(1)).astype(np.uint8)
        return birth, survival

    def birth_counts(self) -> frozenset[int]:
        return frozenset(index for index in range(9) if self.birth & (1 << index))

    def survival_counts(self) -> frozenset[int]:
        return frozenset(index for index in range(9) if self.survival & (1 << index))


def mutate_genome(genome: np.ndarray, rng: np.random.Generator, rate: float) -> np.ndarray:
    """Return a copy with each bit flipped independently with probability ``rate``."""
    out = np.array(genome, dtype=np.uint8, copy=True)
    if rate <= 0:
        return out
    flips = rng.random(out.shape[0]) < rate
    out[flips] = np.uint8(1) - out[flips]
    return out


def crossover_genomes(
    first: np.ndarray,
    second: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniform crossover. Each locus is taken from ``first`` with probability 1/2."""
    left = np.asarray(first, dtype=np.uint8)
    right = np.asarray(second, dtype=np.uint8)
    if left.shape != right.shape:
        raise ValueError("genomes must share a shape")
    mask = rng.random(left.shape[0]) < 0.5
    return np.where(mask, left, right).astype(np.uint8, copy=False)
