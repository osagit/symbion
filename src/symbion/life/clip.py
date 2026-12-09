"""Square silent clip of the per-cell rule inheritance run.

Live cells are neon colors of their 18-bit genome. Conway's B3/S23 is cyan so
a viewer can see that rule get replaced. Dead cells stay black. The writer
streams H.264 and does not keep every frame in memory.

Video encoding imports ``imageio`` only when a file is written, so the core
install and CI do not need ffmpeg.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from symbion.life.percell import pack_rules, step_percell
from symbion.life.rules import Rule

OUTPUT_SIDE = 1080
FPS = 30
SECONDS = 15
N_FRAMES = FPS * SECONDS
DEFAULT_SIDE = 270
DEFAULT_GENERATIONS = 360
DEFAULT_SEED = 0
DEFAULT_DENSITY = 0.3
DEFAULT_MUTATION = 0.02
CONWAY_RGB = np.array([0, 255, 255], dtype=np.uint8)
_HASH = np.uint32(2654435761)
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
)


def conway_packed() -> int:
    rule = Rule.life()
    return int(rule.birth) | (int(rule.survival) << 9)


def generation_schedule(
    n_frames: int,
    n_generations: int,
    opening_frames: int = 0,
    opening_generations: int = 0,
) -> np.ndarray:
    """Monotone map from frame index to generation, covering ``0 .. n_generations-1``.

    When ``opening_frames`` and ``opening_generations`` are set, the first
    frames linger on the early generations (the Conway invasion) and the
    remaining frames carry the run out to the last generation.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if n_generations < 1:
        raise ValueError("n_generations must be >= 1")
    linear = (
        opening_frames <= 0
        or opening_generations <= 0
        or opening_frames >= n_frames
        or opening_generations >= n_generations
    )
    if linear:
        if n_frames == 1:
            return np.array([n_generations - 1], dtype=np.int32)
        frames = np.arange(n_frames, dtype=np.float64)
        return np.rint(frames * (n_generations - 1) / (n_frames - 1)).astype(np.int32)

    gens = np.empty(n_frames, dtype=np.int32)
    if opening_frames == 1:
        gens[0] = 0
    else:
        early = np.arange(opening_frames, dtype=np.float64)
        gens[:opening_frames] = np.rint(early * opening_generations / (opening_frames - 1)).astype(
            np.int32
        )
    late = np.arange(opening_frames, n_frames, dtype=np.float64)
    span_frames = (n_frames - 1) - opening_frames
    span_gens = (n_generations - 1) - opening_generations
    if span_frames <= 0:
        gens[opening_frames:] = n_generations - 1
    else:
        gens[opening_frames:] = opening_generations + np.rint(
            (late - opening_frames) * span_gens / span_frames
        ).astype(np.int32)
    return gens


def hud_line(generation: int, n_rules: int, conway_live_fraction: float, seed: int) -> str:
    """One monospace status line. ``conway_live_fraction`` is in ``[0, 1]``."""
    percent = 100.0 * float(conway_live_fraction)
    return f"gen={generation}  rules={n_rules:,}  conway={percent:.1f}%  seed={seed}"


def genome_colors(packed: np.ndarray, conway: int) -> np.ndarray:
    """RGB colors for every cell. Conway is cyan. Other genomes are neon and stable."""
    hashed = packed.astype(np.uint32) * _HASH
    # 32 hues keep the palette neon and stable, and give the encoder flat blocks.
    hue = (hashed % np.uint32(32)).astype(np.float64) / 32.0
    # Keep a gap around cyan (hue 0.5) so only the forced Conway color is cyan.
    hue = np.where(np.abs(hue - 0.5) < 0.04, np.mod(hue + 0.12, 1.0), hue)
    rgb = _hsv_to_rgb(hue)
    cyan = (rgb[..., 0] == 0) & (rgb[..., 1] == 255) & (rgb[..., 2] == 255)
    rgb[cyan] = np.array([255, 0, 255], dtype=np.uint8)
    rgb[packed == np.uint32(conway)] = CONWAY_RGB
    return rgb


def _hsv_to_rgb(hue: np.ndarray) -> np.ndarray:
    """Full saturation and value. ``hue`` is in ``[0, 1)``."""
    sector_pos = np.mod(hue, 1.0) * 6.0
    sector = np.floor(sector_pos).astype(np.int32) % 6
    frac = sector_pos - np.floor(sector_pos)
    red = np.empty(hue.shape, dtype=np.float64)
    green = np.empty(hue.shape, dtype=np.float64)
    blue = np.empty(hue.shape, dtype=np.float64)
    channels = (
        (1.0, frac, 0.0),
        (1.0 - frac, 1.0, 0.0),
        (0.0, 1.0, frac),
        (0.0, 1.0 - frac, 1.0),
        (frac, 0.0, 1.0),
        (1.0, 0.0, 1.0 - frac),
    )
    for index, (red_value, green_value, blue_value) in enumerate(channels):
        mask = sector == index
        red[mask] = red_value if np.isscalar(red_value) else red_value[mask]
        green[mask] = green_value if np.isscalar(green_value) else green_value[mask]
        blue[mask] = blue_value if np.isscalar(blue_value) else blue_value[mask]
    stacked = np.stack((red, green, blue), axis=-1)
    return np.clip(np.rint(stacked * 255.0), 0, 255).astype(np.uint8)


def rule_stats(
    grid: np.ndarray, birth: np.ndarray, survival: np.ndarray, conway: int
) -> tuple[int, float]:
    """Return ``(unique genomes on the grid, fraction of live cells that are Conway)``."""
    packed = pack_rules(birth, survival)
    n_rules = int(np.unique(packed).size)
    live = grid != 0
    n_live = int(live.sum())
    if n_live == 0:
        return n_rules, 0.0
    n_conway = int(np.count_nonzero((packed == np.uint32(conway)) & live))
    return n_rules, n_conway / n_live


def render_grid(
    grid: np.ndarray,
    birth: np.ndarray,
    survival: np.ndarray,
    *,
    generation: int,
    seed: int,
    scale: int,
    conway: int | None = None,
) -> np.ndarray:
    """Return one ``(scale*H, scale*W, 3)`` uint8 frame, HUD included."""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if conway is None:
        conway = conway_packed()
    packed = pack_rules(birth, survival)
    rgb = genome_colors(packed, conway)
    rgb[grid == 0] = 0
    if scale != 1:
        rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    n_rules, conway_fraction = rule_stats(grid, birth, survival, conway)
    image = Image.fromarray(rgb, mode="RGB")
    _draw_hud(image, hud_line(generation, n_rules, conway_fraction, seed))
    return np.asarray(image)


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _draw_hud(image: Image.Image, text: str) -> None:
    draw = ImageDraw.Draw(image)
    size = max(22, image.size[0] // 40)
    font = _font(size)
    origin = (18, 14)
    pad = 8
    box = draw.textbbox(origin, text, font=font)
    draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=(0, 0, 0))
    draw.text(origin, text, font=font, fill=(255, 255, 255))


def initial_world(
    height: int,
    width: int,
    seed: int,
    density: float,
    init_rule: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.random.Generator]:
    """Same draw order as ``run_percell``: grid first, then later mutation draws."""
    rng = np.random.default_rng(seed)
    grid = (rng.random((height, width)) < density).astype(np.uint8)
    rule = Rule.parse(init_rule)
    birth = np.full(grid.shape, np.uint16(rule.birth), dtype=np.uint16)
    survival = np.full(grid.shape, np.uint16(rule.survival), dtype=np.uint16)
    return grid, birth, survival, rng


def _open_writer(path: Path, fps: int, crf: int = 28, bitrate: str | None = None):
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise SystemExit(
            "clip encoding needs the optional extra: pip install -e '.[clip]'"
        ) from exc
    rate_args = (
        ["-b:v", bitrate, "-maxrate", bitrate, "-bufsize", bitrate]
        if bitrate
        else ["-crf", str(crf)]
    )
    return imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=[
            *rate_args,
            "-preset",
            "medium",
            "-tune",
            "animation",
            "-movflags",
            "+faststart",
            "-an",
        ],
    )


def render_clip(
    path: Path,
    still_path: Path | None = None,
    *,
    side: int = DEFAULT_SIDE,
    generations: int = DEFAULT_GENERATIONS,
    seconds: float = SECONDS,
    fps: int = FPS,
    opening_seconds: float = 2.0,
    opening_generations: int = 20,
    seed: int = DEFAULT_SEED,
    density: float = DEFAULT_DENSITY,
    mutation_rate: float = DEFAULT_MUTATION,
    inheritance: str = "random",
    init_rule: str = "B3/S23",
    output_side: int = OUTPUT_SIDE,
    crf: int = 28,
    bitrate: str | None = None,
) -> dict:
    """Simulate, encode, and return the last HUD values."""
    if side < 3:
        raise ValueError("side must be >= 3")
    if output_side % side != 0:
        raise ValueError(
            f"side must divide {output_side} so nearest-neighbor scaling is an integer"
        )
    if generations < 1 or fps < 1 or seconds <= 0:
        raise ValueError("generations, fps, and seconds must be positive")
    n_frames = int(round(seconds * fps))
    if n_frames < 1 or abs(n_frames / fps - seconds) > 1e-9:
        raise ValueError("seconds * fps must be a positive integer number of frames")
    opening_frames = int(round(opening_seconds * fps))
    scale = output_side // side
    schedule = generation_schedule(n_frames, generations, opening_frames, opening_generations)
    conway = conway_packed()
    grid, birth, survival, rng = initial_world(side, side, seed, density, init_rule)
    path.parent.mkdir(parents=True, exist_ok=True)
    if still_path is not None:
        still_path.parent.mkdir(parents=True, exist_ok=True)

    generation = 0
    last_frame: np.ndarray | None = None
    last_stats: dict | None = None
    writer = _open_writer(path, fps, crf, bitrate)
    try:
        for frame_index, target in enumerate(schedule):
            while generation < int(target):
                grid, birth, survival = step_percell(
                    grid, birth, survival, rng, mutation_rate, inheritance
                )
                generation += 1
            frame = render_grid(
                grid,
                birth,
                survival,
                generation=generation,
                seed=seed,
                scale=scale,
                conway=conway,
            )
            writer.append_data(frame)
            last_frame = frame
            if frame_index % fps == 0:
                n_rules, fraction = rule_stats(grid, birth, survival, conway)
                print(hud_line(generation, n_rules, fraction, seed), flush=True)
        if last_frame is None:
            raise RuntimeError("clip produced no frames")
        n_rules, fraction = rule_stats(grid, birth, survival, conway)
        last_stats = {
            "generation": generation,
            "rules": n_rules,
            "conway_live_fraction": fraction,
            "conway_percent": 100.0 * fraction,
            "seed": seed,
            "side": side,
            "scale": scale,
            "frames": n_frames,
            "fps": fps,
            "seconds": n_frames / fps,
            "generations": generations,
            "hud": hud_line(generation, n_rules, fraction, seed),
            "path": str(path),
        }
    finally:
        writer.close()
    if still_path is not None and last_frame is not None:
        Image.fromarray(last_frame, mode="RGB").save(still_path)
        last_stats["still"] = str(still_path)
    return last_stats or {}
