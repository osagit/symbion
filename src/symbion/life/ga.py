"""Genetic search over a single global B/S rule."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from symbion.life.metrics import score_history
from symbion.life.rules import (
    CONTROL_RULES,
    GENOME_LENGTH,
    KNOWN_RULES,
    Rule,
    crossover_genomes,
    mutate_genome,
)
from symbion.life.simulator import simulate

SEEDED_RULES = ("life", "highlife", "morley", "2x2", "daynight", "maze", "seeds", "diamoeba")


@dataclass(frozen=True, slots=True)
class EvolveConfig:
    """Search settings. Initial grids and genetic operators use separate streams of ``seed``."""

    generations: int = 30
    population: int = 32
    width: int = 64
    height: int = 64
    steps: int = 80
    trials: int = 2
    holdout: int = 4
    seed: int = 0
    density: float = 0.3
    mutation_rate: float = 0.08
    crossover_rate: float = 0.7
    tournament_size: int = 3
    elite: int = 2

    def validate(self) -> None:
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if self.population < 1:
            raise ValueError("population must be >= 1")
        if self.width < 3 or self.height < 3:
            raise ValueError("grid width and height must be >= 3")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.trials < 1:
            raise ValueError("trials must be >= 1")
        if self.holdout < 0:
            raise ValueError("holdout must be >= 0")
        if not 0.0 < self.density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")
        if self.tournament_size < 1:
            raise ValueError("tournament_size must be >= 1")
        if self.elite < 0:
            raise ValueError("elite must be >= 0")


def _rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    sequence = np.random.SeedSequence(int(seed))
    grid_seed, ga_seed = sequence.spawn(2)
    return np.random.default_rng(grid_seed), np.random.default_rng(ga_seed)


def initial_conditions(config: EvolveConfig) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return ``(search_grids, holdout_grids)`` for ``config``.

    Search grids are the objective. Holdout grids are never used to choose a parent.
    """
    config.validate()
    grid_rng, _ga_rng = _rngs(config.seed)
    total = config.trials + config.holdout
    grids = [
        (grid_rng.random((config.height, config.width)) < config.density).astype(np.uint8)
        for _ in range(total)
    ]
    return grids[: config.trials], grids[config.trials :]


def evaluate_rule(rule: Rule, grids: list[np.ndarray], steps: int) -> dict[str, float]:
    """Mean of per-grid component scores. Grids must be non-empty."""
    if not grids:
        raise ValueError("at least one grid is required")
    rows = [score_history(simulate(grid, rule, steps))[1] for grid in grids]
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _tournament(
    population: list[np.ndarray],
    fitnesses: list[float],
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    size = min(size, len(population))
    picked = rng.choice(len(population), size=size, replace=False)
    best = int(picked[0])
    for raw in picked[1:]:
        index = int(raw)
        better = fitnesses[index] > fitnesses[best]
        tie = fitnesses[index] == fitnesses[best] and index < best
        if better or tie:
            best = index
    return population[best]


def _rule_row(
    name: str | None, rule: Rule, search: dict[str, float] | None, holdout: dict[str, float] | None
) -> dict:
    return {
        "name": name,
        "notation": rule.notation(),
        "search_fitness": None if search is None else search["fitness"],
        "search_components": search,
        "holdout_fitness": None if holdout is None else holdout["fitness"],
        "holdout_components": holdout,
    }


def evolve(config: EvolveConfig | None = None) -> dict:
    """Run the genetic algorithm and return a JSON-ready summary.

    The winner is the rule with the highest mean fitness on the search grids.
    Ties keep the earlier population index, then the earlier generation.
    """
    if config is None:
        config = EvolveConfig()
    search_grids, holdout_grids = initial_conditions(config)
    _grid_rng, ga_rng = _rngs(config.seed)

    population: list[np.ndarray] = []
    for name in SEEDED_RULES:
        if len(population) >= config.population:
            break
        population.append(Rule.parse(KNOWN_RULES[name]).genome())
    while len(population) < config.population:
        population.append(ga_rng.integers(0, 2, size=GENOME_LENGTH, dtype=np.uint8))

    cache: dict[tuple[int, int], dict[str, float]] = {}

    def fitness_of(rule: Rule) -> dict[str, float]:
        key = (rule.birth, rule.survival)
        cached = cache.get(key)
        if cached is None:
            cached = evaluate_rule(rule, search_grids, config.steps)
            cache[key] = cached
        return cached

    generations: list[dict] = []
    best_ever = -1.0
    found_at = 0
    best_rule = Rule.life()
    elite_count = min(config.elite, config.population)

    for generation in range(config.generations):
        scored = [fitness_of(Rule.from_genome(genome)) for genome in population]
        fitnesses = [row["fitness"] for row in scored]
        order = sorted(range(len(population)), key=lambda index: (-fitnesses[index], index))
        best_index = order[0]
        best_notation = Rule.from_genome(population[best_index]).notation()
        best_fitness = fitnesses[best_index]
        mean_fitness = float(np.mean(fitnesses))
        identities = set()
        for genome in population:
            rule = Rule.from_genome(genome)
            identities.add((rule.birth, rule.survival))
        unique_rules = len(identities)
        generations.append(
            {
                "generation": generation,
                "best_fitness": best_fitness,
                "mean_fitness": mean_fitness,
                "best_notation": best_notation,
                "unique_rules": unique_rules,
            }
        )
        if best_fitness > best_ever:
            best_ever = best_fitness
            found_at = generation
            best_rule = Rule.from_genome(population[best_index])

        if generation == config.generations - 1:
            break

        elites = [population[index].copy() for index in order[:elite_count]]
        nxt = elites
        while len(nxt) < config.population:
            first = _tournament(population, fitnesses, ga_rng, config.tournament_size)
            second = _tournament(population, fitnesses, ga_rng, config.tournament_size)
            if ga_rng.random() < config.crossover_rate:
                child = crossover_genomes(first, second, ga_rng)
            else:
                child = first.copy()
            nxt.append(mutate_genome(child, ga_rng, config.mutation_rate))
        population = nxt

    # Rebuild the final population scores. The loop above already scored it,
    # but the last generation did not rebuild ``order`` after a possible
    # replacement. ``population`` is still the last evaluated generation.
    final_scores = [fitness_of(Rule.from_genome(genome)) for genome in population]
    final_fitnesses = [row["fitness"] for row in final_scores]
    final_order = sorted(range(len(population)), key=lambda index: (-final_fitnesses[index], index))

    leaderboard: list[dict] = []
    seen: set[str] = set()
    for index in final_order:
        rule = Rule.from_genome(population[index])
        notation = rule.notation()
        if notation in seen:
            continue
        seen.add(notation)
        holdout = evaluate_rule(rule, holdout_grids, config.steps) if holdout_grids else None
        leaderboard.append(_rule_row(None, rule, final_scores[index], holdout))
        if len(leaderboard) == 8:
            break

    reference_rows: list[dict] = []
    catalog = {**KNOWN_RULES, **CONTROL_RULES}
    for name, notation in catalog.items():
        rule = Rule.parse(notation)
        search = fitness_of(rule)
        holdout = evaluate_rule(rule, holdout_grids, config.steps) if holdout_grids else None
        reference_rows.append(_rule_row(name, rule, search, holdout))
    reference_rows.sort(
        key=lambda row: (
            -1.0 if row["holdout_fitness"] is None else -row["holdout_fitness"],
            row["notation"],
        )
    )

    life = Rule.life()
    life_search = fitness_of(life)
    life_holdout = evaluate_rule(life, holdout_grids, config.steps) if holdout_grids else None
    best_search = fitness_of(best_rule)
    best_holdout = evaluate_rule(best_rule, holdout_grids, config.steps) if holdout_grids else None
    baseline = _rule_row("life", life, life_search, life_holdout)
    winner = _rule_row(None, best_rule, best_search, best_holdout)
    winner["found_at_generation"] = found_at

    delta = None
    if best_holdout is not None and life_holdout is not None:
        delta = best_holdout["fitness"] - life_holdout["fitness"]

    return {
        "config": asdict(config),
        "evaluations": len(cache),
        "baseline": baseline,
        "best_on_search": winner,
        "holdout_delta_best_minus_life": delta,
        "leaderboard": leaderboard,
        "reference_rules": reference_rows,
        "generations": generations,
    }
