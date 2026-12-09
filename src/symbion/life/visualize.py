"""PNG and GIF writers. Matplotlib uses the Agg backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from symbion.life.percell import pack_rules


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors

    return plt, colors


def save_fitness_curve(
    generations: list[dict],
    path: Path,
    baseline: float | None = None,
) -> None:
    """Best and mean search fitness against generation index.

    ``baseline`` draws the search fitness of B3/S23. The y-axis is fixed to
    the score range so a near-ceiling curve is not stretched.
    """
    plt, _colors = _pyplot()
    xs = [row["generation"] for row in generations]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(xs, [row["best_fitness"] for row in generations], label="Best", color="#1b4f72")
    ax.plot(xs, [row["mean_fitness"] for row in generations], label="Mean", color="#b9770e")
    if baseline is not None:
        ax.axhline(baseline, color="#7f8c8d", linestyle="--", label="B3/S23")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Search fitness")
    ax.set_title("Global B/S rule search")
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.72))
    ax.set_xlim(xs[0], xs[-1] if len(xs) > 1 else 1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_comparison_grid(
    life: np.ndarray,
    best: np.ndarray,
    life_label: str,
    best_label: str,
    path: Path,
    count: int = 5,
) -> None:
    """Side-by-side frames of Life and the search winner on the same initial grid."""
    plt, _colors = _pyplot()
    frames = min(life.shape[0], best.shape[0])
    if frames <= count:
        indices = list(range(frames))
    else:
        indices = [int(round(value)) for value in np.linspace(0, frames - 1, count)]
    fig, axes = plt.subplots(2, len(indices), figsize=(2.1 * len(indices), 4.6))
    if len(indices) == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for column, index in enumerate(indices):
        for row, (history, label) in enumerate(((life, life_label), (best, best_label))):
            ax = axes[row, column]
            ax.imshow(history[index], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"t={index}", fontsize=9)
            if column == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.suptitle("Same initial grid", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_gif(history: np.ndarray, path: Path, scale: int = 3, max_frames: int = 36) -> None:
    """Write a black-and-white GIF. ``history`` is ``(time, height, width)``."""
    from PIL import Image

    length = int(history.shape[0])
    if length > max_frames:
        indices = np.unique(np.round(np.linspace(0, length - 1, max_frames)).astype(int))
    else:
        indices = np.arange(length)
    frames: list[Image.Image] = []
    for index in indices:
        frame = history[int(index)]
        image = Image.fromarray(frame * np.uint8(255), mode="L")
        image = image.resize(
            (frame.shape[1] * scale, frame.shape[0] * scale),
            Image.Resampling.NEAREST,
        )
        frames.append(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
        optimize=True,
    )


def save_diversity_plot(timeseries: list[dict], path: Path) -> None:
    """Carried-rule diversity, dominant-rule share, and density."""
    plt, _colors = _pyplot()
    steps = np.arange(len(timeseries))
    unique_all = [row["unique_rules"] for row in timeseries]
    unique_live = [row["unique_live_rules"] for row in timeseries]
    dominant = [row["dominant_fraction"] for row in timeseries]
    density = [row["density"] for row in timeseries]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(steps, unique_all, label="All cells", color="#1b4f72")
    axes[0].plot(steps, unique_live, label="Live cells", color="#117a65")
    axes[0].set_ylabel("Unique rules")
    axes[0].legend(frameon=False)
    axes[0].set_title("Per-cell rule diversity")
    axes[1].plot(steps, dominant, label="Dominant fraction", color="#6c3483")
    axes[1].plot(steps, density, label="Density", color="#b9770e")
    axes[1].set_ylabel("Fraction")
    axes[1].set_xlabel("Step")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_rule_map(
    grid: np.ndarray,
    birth: np.ndarray,
    survival: np.ndarray,
    path: Path,
    title: str,
) -> None:
    """Color live cells by genome. Dead cells stay dark."""
    plt, colors = _pyplot()
    packed = pack_rules(birth, survival)
    image = np.full((*grid.shape, 3), 18, dtype=np.uint8)
    live = grid != 0
    if np.any(live):
        uniq = np.unique(packed[live])
        hues = (np.arange(uniq.size) * 0.61803398875) % 1.0
        hsv = np.column_stack([hues, np.full(uniq.size, 0.65), np.full(uniq.size, 0.95)])
        rgb = (colors.hsv_to_rgb(hsv.reshape(-1, 1, 3)).reshape(-1, 3) * 255).astype(np.uint8)
        index = np.searchsorted(uniq, packed)
        image[live] = rgb[index[live]]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.imshow(image, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
