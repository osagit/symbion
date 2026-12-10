"""E2 cost-of-living study: flat cost, zero-cost control, and per-S-bit cost.

Ten seeds, paired sign-flip tests. The oasis map and the initial soup depend
on the seed and are shared by the three arms. Oases stay fixed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from symbion.life.energy import EnergyConfig, simulate_metrics

ARMS = ("flat", "off", "per_s")
SERIES = ("mean_s", "mean_b", "activity", "diversity", "population", "correlation", "enrichment")


def paired_sign_test(
    treatment: np.ndarray, control: np.ndarray
) -> dict[str, float | int | list[float]]:
    """Two-sided exact test that the mean paired difference is zero.

    Every assignment of signs to the paired differences is equally likely.
    """
    diff = np.asarray(treatment, dtype=np.float64) - np.asarray(control, dtype=np.float64)
    if diff.ndim != 1 or diff.size < 1:
        raise ValueError("paired test needs a 1-d sample")
    observed = float(diff.mean())
    n = int(diff.size)
    if n > 16:
        raise ValueError("exact sign flip is limited to 16 pairs")
    signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
    signs = signs * 2.0 - 1.0
    means = (signs * diff).mean(axis=1)
    p_value = float(np.mean(np.abs(means) >= abs(observed) - 1e-12))
    return {
        "n": n,
        "mean_treatment": float(np.mean(treatment)),
        "mean_control": float(np.mean(control)),
        "mean_diff": observed,
        "n_treatment_higher": int(np.sum(diff > 0)),
        "n_control_higher": int(np.sum(diff < 0)),
        "n_tie": int(np.sum(diff == 0)),
        "p_value": p_value,
        "diffs": [float(value) for value in diff],
    }


def _window_mean(stack: np.ndarray, start: int, end: int | None = None) -> np.ndarray:
    """Mean over generations ``start`` through ``end`` inclusive, per run."""
    stop = stack.shape[1] if end is None else end + 1
    return stack[:, start:stop].mean(axis=1)


def _run_arm(mode: str, seeds: list[int], generations: int, side: int) -> list[dict]:
    rows = []
    for seed in seeds:
        print(f"e2 {mode} seed {seed}", flush=True)
        config = EnergyConfig(
            side=side,
            generations=generations,
            seed=seed,
            cost_mode=mode,
        )
        rows.append(simulate_metrics(config))
    return rows


def _stack(rows: list[dict]) -> dict[str, np.ndarray]:
    return {key: np.stack([row[key] for row in rows]) for key in SERIES}


def run_e2_study(
    figure_dir: Path,
    summary_path: Path,
    *,
    seeds: list[int] | None = None,
    generations: int = 180,
    side: int = 108,
) -> dict:
    if seeds is None:
        seeds = list(range(10))
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    arms = {mode: _stack(_run_arm(mode, seeds, generations, side)) for mode in ARMS}
    final_s = {mode: arms[mode]["mean_s"][:, -1] for mode in ARMS}
    final_b = {mode: arms[mode]["mean_b"][:, -1] for mode in ARMS}
    act_mid = {mode: _window_mean(arms[mode]["activity"], 40, generations) for mode in ARMS}
    act_late = {mode: _window_mean(arms[mode]["activity"], 150, generations) for mode in ARMS}
    pop_mid = {mode: _window_mean(arms[mode]["population"], 40, generations) for mode in ARMS}
    corr_mid = {mode: _window_mean(arms[mode]["correlation"], 40, generations) for mode in ARMS}
    enr_mid = {mode: _window_mean(arms[mode]["enrichment"], 40, generations) for mode in ARMS}
    div_final = {mode: arms[mode]["diversity"][:, -1] for mode in ARMS}

    comparisons = {
        "e2_minus_off_final_s": paired_sign_test(final_s["flat"], final_s["off"]),
        "e2b_minus_off_final_s": paired_sign_test(final_s["per_s"], final_s["off"]),
        "e2b_minus_e2_final_s": paired_sign_test(final_s["per_s"], final_s["flat"]),
        "e2_minus_off_activity_40_180": paired_sign_test(act_mid["flat"], act_mid["off"]),
        "e2b_minus_off_activity_40_180": paired_sign_test(act_mid["per_s"], act_mid["off"]),
        "e2b_minus_e2_activity_40_180": paired_sign_test(act_mid["per_s"], act_mid["flat"]),
        "e2_minus_off_activity_150_180": paired_sign_test(act_late["flat"], act_late["off"]),
        "e2_minus_off_population_40_180": paired_sign_test(pop_mid["flat"], pop_mid["off"]),
        "e2_minus_off_correlation_40_180": paired_sign_test(corr_mid["flat"], corr_mid["off"]),
    }
    _plot_series(arms, figure_dir / "e2_bits.png", ("mean_s", "mean_b"), "S bits", "B bits")
    _plot_series(
        arms,
        figure_dir / "e2_activity.png",
        ("activity", "diversity"),
        "Activity",
        "Live rule diversity",
    )
    _plot_series(
        arms,
        figure_dir / "e2_space.png",
        ("population", "correlation"),
        "Population fraction",
        "Correlation with oases",
    )
    _plot_paired(final_s, act_mid, figure_dir / "e2_paired.png")

    def _mean_pack(values: dict[str, np.ndarray]) -> dict[str, float]:
        return {mode: float(values[mode].mean()) for mode in ARMS}

    summary = {
        "settings": _settings(side, generations, seeds),
        "means": {
            "final_s": _mean_pack(final_s),
            "final_b": _mean_pack(final_b),
            "activity_40_180": _mean_pack(act_mid),
            "activity_150_180": _mean_pack(act_late),
            "population_40_180": _mean_pack(pop_mid),
            "correlation_40_180": _mean_pack(corr_mid),
            "enrichment_40_180": _mean_pack(enr_mid),
            "final_diversity": _mean_pack(div_final),
        },
        "tests": comparisons,
        "per_seed": {
            mode: {
                "final_s": final_s[mode].tolist(),
                "final_b": final_b[mode].tolist(),
                "activity_40_180": act_mid[mode].tolist(),
                "activity_150_180": act_late[mode].tolist(),
                "population_40_180": pop_mid[mode].tolist(),
                "correlation_40_180": corr_mid[mode].tolist(),
            }
            for mode in ARMS
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _settings(side: int, generations: int, seeds: list[int]) -> dict:
    base = EnergyConfig(side=side, generations=generations)
    return {
        "side": side,
        "generations": generations,
        "seeds": seeds,
        "density": base.density,
        "mutation_rate": base.mutation_rate,
        "n_sources": base.n_sources,
        "sigma": base.sigma,
        "capacity_peak": base.capacity_peak,
        "regen_rate": base.regen_rate,
        "metabolic_cost": base.metabolic_cost,
        "birth_endowment": base.birth_endowment,
        "initial_reserve": base.initial_reserve,
        "arms": {
            "flat": "E2, same metabolic cost for every genome",
            "off": "zero metabolic and birth cost, energy ignored",
            "per_s": "E2b, metabolic cost times (survival bits / 2)",
        },
        "activity_primary_window": [40, generations],
        "activity_late_window": [150, generations],
    }


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


_COLORS = {"flat": "#1b4f72", "off": "#7f8c8d", "per_s": "#b03a2e"}
_LABELS = {"flat": "E2 flat cost", "off": "Zero cost", "per_s": "E2b per S bit"}


def _band(ax, values: np.ndarray, color: str, label: str) -> None:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    xs = np.arange(values.shape[1])
    ax.plot(xs, mean, color=color, label=label, linewidth=1.8)
    ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def _plot_series(arms: dict, path: Path, keys: tuple[str, str], left: str, right: str) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharex=True)
    for mode in ARMS:
        _band(axes[0], arms[mode][keys[0]], _COLORS[mode], _LABELS[mode])
        _band(axes[1], arms[mode][keys[1]], _COLORS[mode], _LABELS[mode])
    axes[0].set_title(left)
    axes[1].set_title(right)
    axes[0].set_xlabel("Generation")
    axes[1].set_xlabel("Generation")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_paired(
    final_s: dict[str, np.ndarray],
    activity: dict[str, np.ndarray],
    path: Path,
) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0))
    _pairs(axes[0], final_s["off"], final_s["flat"], final_s["per_s"], "Final mean S bits")
    _pairs(
        axes[1],
        activity["off"],
        activity["flat"],
        activity["per_s"],
        "Mean activity, gens 40 to 180",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _pairs(ax, off: np.ndarray, flat: np.ndarray, per_s: np.ndarray, title: str) -> None:
    xs = np.array([0, 1, 2])
    for index in range(off.size):
        ax.plot(xs, [off[index], flat[index], per_s[index]], color="#b0b6bb", linewidth=0.9)
    ax.scatter(np.zeros(off.size), off, color=_COLORS["off"], zorder=3, label=_LABELS["off"])
    ax.scatter(np.ones(flat.size), flat, color=_COLORS["flat"], zorder=3, label=_LABELS["flat"])
    ax.scatter(
        np.full(per_s.size, 2), per_s, color=_COLORS["per_s"], zorder=3, label=_LABELS["per_s"]
    )
    ax.set_xticks([0, 1, 2], ["Zero", "E2", "E2b"])
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
