"""Life-like cellular automata whose rules can evolve."""

from symbion.life.energy import EnergyConfig, EnergyWorld
from symbion.life.ga import EvolveConfig, evolve
from symbion.life.percell import PerCellConfig, run_percell
from symbion.life.rules import Rule
from symbion.life.simulator import neighbor_count, simulate, step

__all__ = [
    "EnergyConfig",
    "EnergyWorld",
    "EvolveConfig",
    "PerCellConfig",
    "Rule",
    "evolve",
    "neighbor_count",
    "run_percell",
    "simulate",
    "step",
]
