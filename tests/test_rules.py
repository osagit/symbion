"""Rule notation, genomes, and genetic operators."""

import numpy as np
import pytest

from symbion.life.rules import Rule, crossover_genomes, mutate_genome


@pytest.mark.parametrize(
    "text",
    [
        "B3/S23",
        "B/S",
        "B3/S",
        "B2/S",
        "B36/S23",
        "B368/S245",
        "B012345678/S012345678",
    ],
)
def test_notation_round_trip(text: str) -> None:
    rule = Rule.parse(text)
    assert rule.notation() == text
    assert Rule.parse(rule.notation()) == rule
    assert str(rule) == text


def test_notation_canonicalizes_case_order_and_duplicates() -> None:
    assert Rule.parse("  b32/s32 ").notation() == "B23/S23"
    assert Rule.parse("B33/S23").notation() == "B3/S23"
    assert Rule.parse("B3/S23").birth_counts() == frozenset({3})
    assert Rule.parse("B3/S23").survival_counts() == frozenset({2, 3})


@pytest.mark.parametrize("text", ["", "Life", "B9/S23", "B3/S29", "3/23", "B3-S23"])
def test_notation_rejects_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        Rule.parse(text)


def test_genome_round_trip() -> None:
    rule = Rule.parse("B36/S125")
    assert Rule.from_genome(rule.genome()) == rule


def test_genome_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        Rule.from_genome(np.zeros(10, dtype=np.uint8))
    with pytest.raises(ValueError):
        Rule.from_genome(np.full(18, 2, dtype=np.uint8))


def test_bitmasks_must_fit_in_nine_bits() -> None:
    with pytest.raises(ValueError):
        Rule(512, 0)


def test_mutation_and_crossover_stay_binary_and_are_deterministic() -> None:
    rng_a = np.random.default_rng(4)
    rng_b = np.random.default_rng(4)
    parent = Rule.parse("B3/S23").genome()
    other = Rule.parse("B36/S125").genome()
    child_a = mutate_genome(crossover_genomes(parent, other, rng_a), rng_a, 0.3)
    child_b = mutate_genome(crossover_genomes(parent, other, rng_b), rng_b, 0.3)
    assert np.array_equal(child_a, child_b)
    assert set(np.unique(child_a)).issubset({0, 1})
    assert child_a.shape == (18,)
    unchanged = mutate_genome(parent, np.random.default_rng(0), 0.0)
    assert np.array_equal(unchanged, parent)
