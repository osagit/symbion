"""Genetic search determinism and the command-line entry points."""

import json
import subprocess
import sys
from pathlib import Path

from symbion.life.ga import EvolveConfig, evolve


def test_evolve_is_deterministic_and_reports_life_baseline() -> None:
    config = EvolveConfig(
        generations=3,
        population=6,
        width=12,
        height=12,
        steps=8,
        trials=1,
        holdout=1,
        seed=123,
        elite=1,
    )
    first = evolve(config)
    second = evolve(config)
    assert first == second
    assert first["baseline"]["notation"] == "B3/S23"
    assert len(first["generations"]) == 3
    assert first["best_on_search"]["notation"]
    assert first["holdout_delta_best_minus_life"] is not None


def test_cli_writes_expected_artifacts(tmp_path: Path) -> None:
    evolve_out = tmp_path / "evolve"
    percell_out = tmp_path / "percell"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "symbion.life",
            "evolve",
            "--generations",
            "2",
            "--population",
            "4",
            "--width",
            "12",
            "--height",
            "12",
            "--steps",
            "5",
            "--trials",
            "1",
            "--holdout",
            "1",
            "--seed",
            "1",
            "--output",
            str(evolve_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "symbion.life",
            "percell",
            "--steps",
            "6",
            "--width",
            "12",
            "--height",
            "12",
            "--seed",
            "2",
            "--mutation-rate",
            "0.05",
            "--output",
            str(percell_out),
        ],
        check=True,
    )
    for name in (
        "summary.json",
        "generations.csv",
        "fitness_curve.png",
        "best_vs_life.png",
        "best_evolution.gif",
        "life_evolution.gif",
    ):
        assert (evolve_out / name).is_file()
    for name in (
        "summary.json",
        "timeseries.csv",
        "diversity.png",
        "rule_map.png",
        "evolution.gif",
    ):
        assert (percell_out / name).is_file()
    summary = json.loads((evolve_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["baseline"]["notation"] == "B3/S23"
    assert summary["runtime"]["symbion"] == "0.1.0"
