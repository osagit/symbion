"""Command line for ``python -m symbion.life``."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from symbion import __version__
from symbion.life.ga import EvolveConfig, evolve, initial_conditions
from symbion.life.percell import PerCellConfig, run_percell
from symbion.life.rules import Rule
from symbion.life.simulator import simulate
from symbion.life.visualize import (
    save_comparison_grid,
    save_diversity_plot,
    save_fitness_curve,
    save_gif,
    save_rule_map,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m symbion.life",
        description="Evolve and simulate Life-like cellular automata.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    evolve_parser = sub.add_parser("evolve", help="Evolve one global B/S rule.")
    evolve_parser.add_argument("--generations", type=int, default=30)
    evolve_parser.add_argument("--population", type=int, default=32)
    evolve_parser.add_argument("--width", type=int, default=64)
    evolve_parser.add_argument("--height", type=int, default=64)
    evolve_parser.add_argument("--steps", type=int, default=80)
    evolve_parser.add_argument("--trials", type=int, default=2)
    evolve_parser.add_argument("--holdout", type=int, default=4)
    evolve_parser.add_argument("--seed", type=int, default=0)
    evolve_parser.add_argument("--density", type=float, default=0.3)
    evolve_parser.add_argument("--mutation-rate", type=float, default=0.08)
    evolve_parser.add_argument("--crossover-rate", type=float, default=0.7)
    evolve_parser.add_argument("--tournament-size", type=int, default=3)
    evolve_parser.add_argument("--elite", type=int, default=2)
    evolve_parser.add_argument("--output", default="outputs/evolve")

    percell_parser = sub.add_parser("percell", help="Run per-cell inherited rules.")
    percell_parser.add_argument("--steps", type=int, default=200)
    percell_parser.add_argument("--width", type=int, default=64)
    percell_parser.add_argument("--height", type=int, default=64)
    percell_parser.add_argument("--seed", type=int, default=0)
    percell_parser.add_argument("--density", type=float, default=0.3)
    percell_parser.add_argument("--mutation-rate", type=float, default=0.02)
    percell_parser.add_argument(
        "--inheritance",
        choices=("random", "majority", "neutral"),
        default="random",
    )
    percell_parser.add_argument("--init-rule", default="B3/S23")
    percell_parser.add_argument("--output", default="outputs/percell")

    clip_parser = sub.add_parser(
        "clip", help="Write a silent 1080x1080 H.264 clip of per-cell Life."
    )
    clip_parser.add_argument("--side", type=int, default=108)
    clip_parser.add_argument("--generations", type=int, default=181)
    clip_parser.add_argument("--seconds", type=float, default=15)
    clip_parser.add_argument("--fps", type=int, default=30)
    clip_parser.add_argument("--gap", type=int, default=1)
    clip_parser.add_argument("--start-generation", type=int, default=16)
    clip_parser.add_argument("--opening-seconds", type=float, default=1)
    clip_parser.add_argument("--opening-generations", type=int, default=32)
    clip_parser.add_argument("--invasion-seconds", type=float, default=7)
    clip_parser.add_argument("--invasion-generations", type=int, default=72)
    clip_parser.add_argument("--seed", type=int, default=0)
    clip_parser.add_argument("--density", type=float, default=0.3)
    clip_parser.add_argument("--mutation-rate", type=float, default=0.002)
    clip_parser.add_argument(
        "--inheritance", choices=("random", "majority", "neutral"), default="random"
    )
    clip_parser.add_argument(
        "--palette", choices=("genome", "lineage", "survival"), default="genome"
    )
    clip_parser.add_argument("--hue-jump-min", type=float, default=40.0)
    clip_parser.add_argument("--hue-jump-max", type=float, default=90.0)
    clip_parser.add_argument(
        "--energy",
        action="store_true",
        help="Run the E2 flat energy cost and draw a faint green oasis overlay.",
    )
    clip_parser.add_argument("--init-rule", default="B3/S23")
    clip_parser.add_argument(
        "--bitrate",
        default="",
        help="Target H.264 bitrate, for example 6M. Empty uses CRF.",
    )
    clip_parser.add_argument("--crf", type=int, default=18)
    clip_parser.add_argument("--output", default="outputs/percell_clip.mp4")
    clip_parser.add_argument("--still", default="")

    e2_parser = sub.add_parser("e2", help="Run the E2 fixed-oasis energy study.")
    e2_parser.add_argument("--seeds", type=int, default=10)
    e2_parser.add_argument("--generations", type=int, default=180)
    e2_parser.add_argument("--side", type=int, default=108)
    e2_parser.add_argument("--figures", default="outputs/e2/figures")
    e2_parser.add_argument("--summary", default="outputs/e2/summary.json")
    return parser


def _runtime() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "symbion": __version__,
        "platform": platform.platform(),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _demo_grid(config: EvolveConfig) -> np.ndarray:
    search, holdout = initial_conditions(config)
    if holdout:
        return holdout[0]
    return search[0]


def _print_rule(label: str, row: dict) -> None:
    holdout = row["holdout_fitness"]
    holdout_text = "n/a" if holdout is None else f"{holdout:.4f}"
    parts = row["holdout_components"] or row["search_components"]
    print(
        f"{label:18} {row['notation']:22} "
        f"search {row['search_fitness']:.4f}  holdout {holdout_text}  "
        f"density {parts['final_density']:.3f}  "
        f"change {parts['late_change']:.3f}  "
        f"entropy {parts['entropy']:.3f}  "
        f"zlib {parts['compression_ratio']:.3f}  "
        f"period {int(parts['period'])}",
        flush=True,
    )


def cmd_evolve(args: argparse.Namespace) -> int:
    config = EvolveConfig(
        generations=args.generations,
        population=args.population,
        width=args.width,
        height=args.height,
        steps=args.steps,
        trials=args.trials,
        holdout=args.holdout,
        seed=args.seed,
        density=args.density,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        tournament_size=args.tournament_size,
        elite=args.elite,
    )
    try:
        config.validate()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    started = time.perf_counter()
    summary = evolve(config)
    for row in summary["generations"]:
        print(
            f"generation {row['generation']:02d}  "
            f"best {row['best_fitness']:.4f} ({row['best_notation']})  "
            f"mean {row['mean_fitness']:.4f}  "
            f"unique {row['unique_rules']}",
            flush=True,
        )
    elapsed = time.perf_counter() - started
    summary["elapsed_s"] = elapsed
    summary["runtime"] = _runtime()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "summary.json", summary)
    with (output / "generations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "generation",
                "best_fitness",
                "mean_fitness",
                "best_notation",
                "unique_rules",
            ),
        )
        writer.writeheader()
        writer.writerows(summary["generations"])

    demo = _demo_grid(config)
    life_rule = Rule.life()
    best_rule = Rule.parse(summary["best_on_search"]["notation"])
    life_history = simulate(demo, life_rule, config.steps)
    best_history = simulate(demo, best_rule, config.steps)
    life_holdout = summary["baseline"]["holdout_fitness"]
    best_holdout = summary["best_on_search"]["holdout_fitness"]
    if life_holdout is None or best_holdout is None:
        life_label = "B3/S23"
        best_label = best_rule.notation()
    else:
        life_label = f"B3/S23 ({life_holdout:.3f})"
        best_label = f"{best_rule.notation()} ({best_holdout:.3f})"
    save_fitness_curve(
        summary["generations"],
        output / "fitness_curve.png",
        baseline=summary["baseline"]["search_fitness"],
    )
    save_comparison_grid(
        life_history,
        best_history,
        life_label,
        best_label,
        output / "best_vs_life.png",
    )
    save_gif(life_history, output / "life_evolution.gif")
    save_gif(best_history, output / "best_evolution.gif")

    print(f"elapsed_s {elapsed:.2f}  evaluations {summary['evaluations']}", flush=True)
    _print_rule("baseline", summary["baseline"])
    _print_rule("best_on_search", summary["best_on_search"])
    delta = summary["holdout_delta_best_minus_life"]
    if delta is not None:
        print(f"holdout_delta_best_minus_life {delta:+.4f}", flush=True)
    print("reference_rules (holdout)", flush=True)
    for row in summary["reference_rules"]:
        name = row["name"] or ""
        fitness = row["holdout_fitness"]
        text = "n/a" if fitness is None else f"{fitness:.4f}"
        print(f"  {name:10} {row['notation']:22} {text}", flush=True)
    print(f"wrote {output}", flush=True)
    return 0


def cmd_percell(args: argparse.Namespace) -> int:
    config = PerCellConfig(
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=args.seed,
        density=args.density,
        mutation_rate=args.mutation_rate,
        inheritance=args.inheritance,
        init_rule=args.init_rule,
    )
    try:
        config.validate()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    started = time.perf_counter()
    result = run_percell(config)
    elapsed = time.perf_counter() - started
    summary = result["summary"]
    summary["elapsed_s"] = elapsed
    summary["runtime"] = _runtime()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "summary.json", summary)
    with (output / "timeseries.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = (
            "step",
            "density",
            "unique_rules",
            "unique_live_rules",
            "dominant_notation",
            "dominant_fraction",
            "rule_entropy",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for step, row in enumerate(result["timeseries"]):
            writer.writerow({"step": step, **row})

    save_diversity_plot(result["timeseries"], output / "diversity.png")
    dominant = summary["final_dominant_notation"] or "(none)"
    save_rule_map(
        result["final_grid"],
        result["final_birth"],
        result["final_survival"],
        output / "rule_map.png",
        title=(
            f"Live cells by rule at t={config.steps} "
            f"({summary['final_unique_live_rules']} live rules, dominant {dominant})"
        ),
    )
    save_gif(result["frames"], output / "evolution.gif")

    print(
        f"elapsed_s {elapsed:.2f}  "
        f"final_density {summary['final_density']:.3f}  "
        f"unique_rules {summary['final_unique_rules']}  "
        f"max_unique {summary['max_unique_rules']}  "
        f"dominant {dominant} ({summary['final_dominant_fraction']:.3f})",
        flush=True,
    )
    for row in summary["top_live_rules"]:
        print(
            f"  {row['notation']:22} {row['fraction']:.3f} ({row['count']})",
            flush=True,
        )
    print(f"wrote {output}", flush=True)
    return 0


def cmd_clip(args: argparse.Namespace) -> int:
    from symbion.life.clip import render_clip

    output = Path(args.output)
    still = Path(args.still) if args.still else output.with_suffix(".png")
    try:
        stats = render_clip(
            output,
            still,
            side=args.side,
            generations=args.generations,
            seconds=args.seconds,
            fps=args.fps,
            start_generation=args.start_generation,
            opening_seconds=args.opening_seconds,
            opening_generations=args.opening_generations,
            invasion_seconds=args.invasion_seconds,
            invasion_generations=args.invasion_generations,
            seed=args.seed,
            density=args.density,
            mutation_rate=args.mutation_rate,
            inheritance=args.inheritance,
            init_rule=args.init_rule,
            palette=args.palette,
            hue_jump_min=args.hue_jump_min,
            hue_jump_max=args.hue_jump_max,
            energy=args.energy,
            gap=args.gap,
            crf=args.crf,
            bitrate=args.bitrate or None,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(stats["hud"], flush=True)
    print(f"wrote {output}", flush=True)
    if "still" in stats:
        print(f"wrote {stats['still']}", flush=True)
    return 0


def cmd_e2(args: argparse.Namespace) -> int:
    from symbion.life.e2 import run_e2_study

    summary = run_e2_study(
        Path(args.figures),
        Path(args.summary),
        seeds=list(range(args.seeds)),
        generations=args.generations,
        side=args.side,
    )
    means = summary["means"]
    tests = summary["tests"]
    print(
        "final S  "
        f"E2 {means['final_s']['flat']:.3f}  "
        f"off {means['final_s']['off']:.3f}  "
        f"E2b {means['final_s']['per_s']:.3f}  "
        f"E2-off {tests['e2_minus_off_final_s']['mean_diff']:+.3f} "
        f"p {tests['e2_minus_off_final_s']['p_value']:.4f}",
        flush=True,
    )
    print(
        "activity 40-180  "
        f"E2 {means['activity_40_180']['flat']:.4f}  "
        f"off {means['activity_40_180']['off']:.4f}  "
        f"E2b {means['activity_40_180']['per_s']:.4f}  "
        f"E2-off {tests['e2_minus_off_activity_40_180']['mean_diff']:+.4f} "
        f"p {tests['e2_minus_off_activity_40_180']['p_value']:.4f}",
        flush=True,
    )
    print(f"wrote {args.summary}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "evolve":
        return cmd_evolve(args)
    if args.command == "percell":
        return cmd_percell(args)
    if args.command == "clip":
        return cmd_clip(args)
    if args.command == "e2":
        return cmd_e2(args)
    parser.error(f"unknown command {args.command}")
    return 2
