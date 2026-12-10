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

from symbion.life.percell import pack_rules, step_percell, step_percell_events
from symbion.life.rules import Rule

OUTPUT_SIDE = 1080
FPS = 30
SECONDS = 15
N_FRAMES = FPS * SECONDS
DEFAULT_SIDE = 108
DEFAULT_GENERATIONS = 181
DEFAULT_SEED = 0
DEFAULT_DENSITY = 0.3
DEFAULT_MUTATION = 0.002
DEFAULT_GAP = 1
CONWAY_RGB = np.array([0, 255, 255], dtype=np.uint8)
# Discrete neon scale keyed by the number of survival bits. 0 and 1 share dim blue.
# Index 6 stands for 6 or more.
SURVIVAL_PALETTE = np.array(
    [
        [48, 72, 170],
        [48, 72, 170],
        [0, 255, 255],
        [255, 230, 0],
        [255, 120, 0],
        [255, 0, 190],
        [255, 255, 255],
    ],
    dtype=np.uint8,
)
SURVIVAL_LEGEND = (
    (2, "2"),
    (3, "3"),
    (4, "4"),
    (5, "5"),
    (6, "6+"),
)
# Signed hue steps for the 18 genome bits. One flipped bit stays near Conway's
# cyan (hue 0.5). Several flips drift the family into a neighboring neon hue.
_BIT_HUE = np.array(
    [
        0.045,
        -0.038,
        0.052,
        -0.041,
        0.033,
        -0.048,
        0.056,
        -0.036,
        0.044,
        -0.050,
        0.031,
        -0.055,
        0.047,
        -0.034,
        0.053,
        -0.042,
        0.037,
        -0.049,
    ],
    dtype=np.float64,
)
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


def waypoint_schedule(n_frames: int, waypoints: list[tuple[int, int]]) -> np.ndarray:
    """Piecewise-linear monotone map. Waypoints are ``(frame, generation)``."""
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if len(waypoints) < 2:
        raise ValueError("at least two waypoints are required")
    if waypoints[0][0] != 0 or waypoints[-1][0] != n_frames - 1:
        raise ValueError("waypoints must start at frame 0 and end at the last frame")
    gens = np.empty(n_frames, dtype=np.int32)
    for (frame_a, gen_a), (frame_b, gen_b) in zip(waypoints, waypoints[1:], strict=False):
        if frame_b <= frame_a or gen_b < gen_a:
            raise ValueError("waypoints must increase in frame and not go backwards in generation")
        span = np.arange(frame_a, frame_b + 1, dtype=np.float64)
        gens[frame_a : frame_b + 1] = np.rint(
            gen_a + (span - frame_a) * (gen_b - gen_a) / (frame_b - frame_a)
        ).astype(np.int32)
    return gens


def hud_line(generation: int, n_rules: int, conway_live_fraction: float, seed: int) -> str:
    """One monospace status line. ``conway_live_fraction`` is in ``[0, 1]``."""
    percent = 100.0 * float(conway_live_fraction)
    return f"gen={generation}  rules={n_rules:,}  conway={percent:.1f}%  seed={seed}"


def genome_hues(packed: np.ndarray, conway: int) -> np.ndarray:
    """Hue in ``[0, 1)``. Hamming-nearby genomes land on nearby hues."""
    delta = np.bitwise_xor(packed.astype(np.uint32), np.uint32(conway))
    shifts = np.arange(18, dtype=np.uint32)
    bits = ((delta[..., None] >> shifts) & np.uint32(1)).astype(np.float64)
    return np.mod(0.5 + bits @ _BIT_HUE, 1.0)


def colors_from_hues(hue: np.ndarray, packed: np.ndarray, conway: int) -> np.ndarray:
    """Paint lineage hues. Exact Conway stays pure cyan."""
    rgb = _hsv_to_rgb(np.asarray(hue, dtype=np.float64))
    rgb[packed == np.uint32(conway)] = CONWAY_RGB
    return rgb


def shift_lineage_hues(
    hue: np.ndarray,
    born: np.ndarray,
    mutated: np.ndarray,
    parent_y: np.ndarray,
    parent_x: np.ndarray,
    birth: np.ndarray,
    survival: np.ndarray,
    color_rng: np.random.Generator,
    jump_min: float,
    jump_max: float,
    conway: int,
) -> np.ndarray:
    """Copy the parent hue. A mutation jumps by ``jump_min`` to ``jump_max`` degrees."""
    updated = hue.copy()
    if np.any(born):
        updated[born] = hue[parent_y[born], parent_x[born]]
    n_mutated = int(np.count_nonzero(mutated))
    if n_mutated:
        magnitude = color_rng.uniform(jump_min, jump_max, size=n_mutated) / 360.0
        sign = np.where(color_rng.random(n_mutated) < 0.5, -1.0, 1.0)
        parent_hue = hue[parent_y[mutated], parent_x[mutated]]
        updated[mutated] = np.mod(parent_hue + sign * magnitude, 1.0)
    packed = pack_rules(birth, survival)
    updated[packed == np.uint32(conway)] = 0.5
    return updated


def survival_counts(survival: np.ndarray) -> np.ndarray:
    """How many of bits 0..8 are set in each cell's survival mask."""
    counts = np.zeros(survival.shape, dtype=np.int16)
    value = survival.astype(np.uint16)
    for bit in range(9):
        counts += (value >> bit) & 1
    return counts


def survival_colors(survival: np.ndarray) -> np.ndarray:
    """Neon color from the survival-bit count. Conway's two bits are cyan."""
    index = np.minimum(survival_counts(survival), 6)
    return SURVIVAL_PALETTE[index]


def live_s_count_shares(grid: np.ndarray, survival: np.ndarray) -> dict[str, float]:
    """Share of live cells with each survival-bit count. Counts 6..9 are grouped."""
    keys = ("0", "1", "2", "3", "4", "5", "6+")
    live = grid != 0
    if not np.any(live):
        return {key: 0.0 for key in keys}
    counts = survival_counts(survival)[live]
    total = float(counts.size)
    shares = {str(count): float(np.count_nonzero(counts == count) / total) for count in range(6)}
    shares["6+"] = float(np.count_nonzero(counts >= 6) / total)
    return shares


def mean_live_s_bits(grid: np.ndarray, survival: np.ndarray) -> float:
    live = survival[grid != 0]
    if live.size == 0:
        return 0.0
    count = np.zeros(live.shape, dtype=np.float64)
    for bit in range(9):
        count += (live >> bit) & 1
    return float(count.mean())


def metrics_hud(mean_s: float, activity: float) -> str:
    return f"avg S bits={mean_s:.2f}  activity={activity:.3f}"


def genome_colors(packed: np.ndarray, conway: int) -> np.ndarray:
    """RGB colors. Conway is pure cyan. A one-bit child stays in the cyan family."""
    rgb = _hsv_to_rgb(genome_hues(packed, conway))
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


def paint_cells(rgb: np.ndarray, pitch: int, gap: int = 0) -> np.ndarray:
    """Nearest-neighbor scale. ``pitch`` is pixels per cell, including an optional dark gap."""
    if pitch < 1:
        raise ValueError("pitch must be >= 1")
    if gap < 0 or gap >= pitch:
        raise ValueError("gap must be in 0 .. pitch-1")
    scaled = np.repeat(np.repeat(rgb, pitch, axis=0), pitch, axis=1)
    if gap:
        cell = pitch - gap
        index = np.arange(scaled.shape[0])
        gutter = (index % pitch) >= cell
        scaled[gutter, :, :] = 0
        scaled[:, gutter, :] = 0
    return scaled


def render_grid(
    grid: np.ndarray,
    birth: np.ndarray,
    survival: np.ndarray,
    *,
    generation: int,
    seed: int,
    scale: int,
    gap: int = 0,
    conway: int | None = None,
    trail: np.ndarray | None = None,
    extra_hud: str = "",
    color: np.ndarray | None = None,
    legend: bool = False,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """Return one ``(scale*H, scale*W, 3)`` uint8 frame, HUD included.

    ``trail`` is an optional HxWx3 residual of recently dead cells, already in 0..255.
    ``background`` is an optional HxWx3 uint8 field drawn under the live cells.
    """
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if conway is None:
        conway = conway_packed()
    packed = pack_rules(birth, survival)
    cell_color = (
        genome_colors(packed, conway)
        if color is None
        else np.array(color, dtype=np.uint8, copy=True)
    )
    if background is None:
        rgb = cell_color
        if trail is None:
            rgb[grid == 0] = 0
        else:
            dead = grid == 0
            rgb[dead] = np.clip(np.rint(trail[dead]), 0, 255).astype(np.uint8)
    else:
        rgb = np.array(background, dtype=np.uint8, copy=True)
        if trail is not None:
            fade = np.clip(np.rint(trail), 0, 255).astype(np.uint8)
            brighter = fade.max(axis=-1) > rgb.max(axis=-1)
            rgb[brighter] = fade[brighter]
        rgb[grid != 0] = cell_color[grid != 0]
    rgb = paint_cells(rgb, scale, gap)
    n_rules, conway_fraction = rule_stats(grid, birth, survival, conway)
    image = Image.fromarray(rgb, mode="RGB")
    text = hud_line(generation, n_rules, conway_fraction, seed)
    if extra_hud:
        text = text + "\n" + extra_hud
    _draw_hud(image, text)
    if legend:
        _draw_survival_legend(image)
    return np.asarray(image)


def _draw_survival_legend(image: Image.Image) -> None:
    """Bottom-left key: survival rules 2, 3, 4, 5, 6+."""
    draw = ImageDraw.Draw(image)
    font = _font(max(18, image.size[0] // 48))
    square = max(16, image.size[0] // 54)
    gap = 8
    label = "survival rules:"
    label_box = draw.textbbox((0, 0), label, font=font)
    label_w = label_box[2] - label_box[0]
    label_h = label_box[3] - label_box[1]
    row_h = max(square, label_h)
    width = label_w + gap
    for _index, text in SURVIVAL_LEGEND:
        text_box = draw.textbbox((0, 0), text, font=font)
        width += square + 4 + (text_box[2] - text_box[0]) + gap
    margin = 16
    left = margin
    top = image.size[1] - margin - row_h - 12
    draw.rectangle((left - 8, top - 8, left + width, top + row_h + 8), fill=(0, 0, 0))
    draw.text(
        (left, top + (row_h - label_h) / 2 - label_box[1]), label, font=font, fill=(255, 255, 255)
    )
    cursor = left + label_w + gap
    for index, text in SURVIVAL_LEGEND:
        color = tuple(int(channel) for channel in SURVIVAL_PALETTE[index])
        draw.rectangle((cursor, top, cursor + square, top + square), fill=color)
        text_box = draw.textbbox((0, 0), text, font=font)
        text_h = text_box[3] - text_box[1]
        draw.text(
            (cursor + square + 4, top + (square - text_h) / 2 - text_box[1]),
            text,
            font=font,
            fill=(255, 255, 255),
        )
        cursor += square + 4 + (text_box[2] - text_box[0]) + gap


class FadeTrail:
    """Keep a short afterimage of cells that just died, across video frames."""

    def __init__(self, shape: tuple[int, int], decay: float = 0.5) -> None:
        self.residual = np.zeros(shape + (3,), dtype=np.float32)
        self.prev_live = np.zeros(shape, dtype=np.uint8)
        self.prev_color = np.zeros(shape + (3,), dtype=np.float32)
        self.decay = decay

    def push(self, grid: np.ndarray, color: np.ndarray, advanced: bool) -> np.ndarray:
        """Return HxWx3 float residual for dead cells. ``color`` is uint8 RGB."""
        color_f = color.astype(np.float32)
        if advanced:
            died = (self.prev_live != 0) & (grid == 0)
            self.residual[died] = self.prev_color[died]
            self.residual[grid != 0] = 0
            self.prev_live = grid.copy()
            self.prev_color = np.where(grid[..., None] != 0, color_f, self.prev_color)
        shown = self.residual.copy()
        self.residual *= self.decay
        return shown


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def energy_background(capacity: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Faint green oasis map. Peak green stays dim so the cells stay readable."""
    peak = float(max(capacity.max(), 1e-9))
    level = 0.8 * (capacity / peak) + 0.2 * (np.clip(energy, 0.0, None) / peak)
    green = np.clip(level * 52.0, 0, 64).astype(np.uint8)
    image = np.zeros(capacity.shape + (3,), dtype=np.uint8)
    image[..., 1] = green
    return image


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
    start_generation: int = 16,
    opening_seconds: float = 1.0,
    opening_generations: int = 32,
    invasion_seconds: float = 7.0,
    invasion_generations: int = 72,
    seed: int = DEFAULT_SEED,
    density: float = DEFAULT_DENSITY,
    mutation_rate: float = DEFAULT_MUTATION,
    inheritance: str = "random",
    init_rule: str = "B3/S23",
    output_side: int = OUTPUT_SIDE,
    gap: int = DEFAULT_GAP,
    crf: int = 18,
    bitrate: str | None = None,
    fade: float = 0.5,
    palette: str = "genome",
    hue_jump_min: float = 40.0,
    hue_jump_max: float = 90.0,
    energy: bool = False,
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
    invasion_frames = int(round(invasion_seconds * fps))
    if opening_frames < 1 or invasion_frames < 1:
        raise ValueError("opening and invasion must cover at least one frame each")
    if opening_frames + invasion_frames >= n_frames:
        raise ValueError("opening plus invasion must leave frames for the final acceleration")
    invasion_frame = opening_frames + invasion_frames - 1
    if not (0 <= start_generation < opening_generations <= invasion_generations <= generations - 1):
        raise ValueError("generation waypoints must increase and stay inside the run")
    scale = output_side // side
    schedule = waypoint_schedule(
        n_frames,
        [
            (0, start_generation),
            (opening_frames - 1, opening_generations),
            (invasion_frame, invasion_generations),
            (n_frames - 1, generations - 1),
        ],
    )
    if palette not in {"genome", "lineage", "survival"}:
        raise ValueError("palette must be 'genome', 'lineage', or 'survival'")
    if palette == "lineage" and inheritance != "random":
        raise ValueError("lineage colors follow a random live parent")
    if energy and palette == "lineage":
        raise ValueError("energy clips use the survival or genome palette")
    if hue_jump_min <= 0 or hue_jump_max < hue_jump_min or hue_jump_max >= 180:
        raise ValueError("hue jump must be inside (0, 180) degrees")
    conway = conway_packed()
    energy_world = None
    if energy:
        from symbion.life.energy import EnergyConfig, EnergyWorld

        energy_world = EnergyWorld(
            EnergyConfig(
                side=side,
                generations=generations,
                seed=seed,
                density=density,
                mutation_rate=mutation_rate,
                inheritance=inheritance,
                init_rule=init_rule,
                cost_mode="flat",
            )
        )
        grid = energy_world.grid
        birth = energy_world.birth
        survival = energy_world.survival
        rng = energy_world.rng
    else:
        grid, birth, survival, rng = initial_world(side, side, seed, density, init_rule)
    hue = np.full(grid.shape, 0.5, dtype=np.float64)
    color_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7919]))
    trail = FadeTrail(grid.shape, decay=fade)
    last_activity = 0.0
    first_shares: dict[str, float] | None = None
    path.parent.mkdir(parents=True, exist_ok=True)
    if still_path is not None:
        still_path.parent.mkdir(parents=True, exist_ok=True)

    generation = 0
    last_frame: np.ndarray | None = None
    last_stats: dict | None = None
    writer = _open_writer(path, fps, crf, bitrate)
    try:
        for frame_index, target in enumerate(schedule):
            advanced = generation < int(target)
            while generation < int(target):
                previous = grid
                if energy_world is not None:
                    energy_world.step()
                    grid = energy_world.grid
                    birth = energy_world.birth
                    survival = energy_world.survival
                elif palette == "lineage":
                    grid, birth, survival, born, parent_y, parent_x, mutated = step_percell_events(
                        grid, birth, survival, rng, mutation_rate, inheritance
                    )
                    hue = shift_lineage_hues(
                        hue,
                        born,
                        mutated,
                        parent_y,
                        parent_x,
                        birth,
                        survival,
                        color_rng,
                        hue_jump_min,
                        hue_jump_max,
                        conway,
                    )
                else:
                    grid, birth, survival = step_percell(
                        grid, birth, survival, rng, mutation_rate, inheritance
                    )
                last_activity = float(np.mean(grid != previous))
                generation += 1
            packed = pack_rules(birth, survival)
            if palette == "lineage":
                color = colors_from_hues(hue, packed, conway)
            elif palette == "survival":
                color = survival_colors(survival)
            else:
                color = genome_colors(packed, conway)
            shown = trail.push(grid, color, advanced or frame_index == 0)
            background = None
            if energy_world is not None:
                background = energy_background(energy_world.capacity, energy_world.energy)
            extra = ""
            if palette in {"lineage", "survival"}:
                extra = metrics_hud(mean_live_s_bits(grid, survival), last_activity)
            frame = render_grid(
                grid,
                birth,
                survival,
                generation=generation,
                seed=seed,
                scale=scale,
                gap=gap,
                conway=conway,
                trail=shown,
                extra_hud=extra,
                color=color,
                legend=palette == "survival",
                background=background,
            )
            writer.append_data(frame)
            last_frame = frame
            if frame_index % fps == 0:
                n_rules, fraction = rule_stats(grid, birth, survival, conway)
                line = hud_line(generation, n_rules, fraction, seed)
                if palette in {"lineage", "survival"}:
                    line = (
                        line
                        + "  |  "
                        + metrics_hud(mean_live_s_bits(grid, survival), last_activity)
                    )
                if palette == "survival" and frame_index in {0, n_frames // 2, n_frames - 1}:
                    shares = live_s_count_shares(grid, survival)
                    if frame_index == 0:
                        first_shares = shares
                    listed = " ".join(f"S{key}={value:.1%}" for key, value in shares.items())
                    line = line + "  |  " + listed
                print(line, flush=True)
        if last_frame is None:
            raise RuntimeError("clip produced no frames")
        n_rules, fraction = rule_stats(grid, birth, survival, conway)
        hud = hud_line(generation, n_rules, fraction, seed)
        if palette in {"lineage", "survival"}:
            hud = hud + "\n" + metrics_hud(mean_live_s_bits(grid, survival), last_activity)
        last_stats_shares = live_s_count_shares(grid, survival) if palette == "survival" else None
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
            "hud": hud,
            "activity": last_activity,
            "mean_s_bits": mean_live_s_bits(grid, survival),
            "s_count_shares": last_stats_shares,
            "first_s_count_shares": first_shares,
            "path": str(path),
        }
    finally:
        writer.close()
    if still_path is not None and last_frame is not None:
        Image.fromarray(last_frame, mode="RGB").save(still_path)
        last_stats["still"] = str(still_path)
    return last_stats or {}
