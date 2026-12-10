# Symbion

Life-like cellular automata where the rules evolve. A genetic algorithm searches over birth/survival (B/S) rules. A per-cell variant gives every cell an 18-bit rule genome, inherited from a random live parent and then mutated.

Author: Olivier Sagit ([@osagit](https://github.com/osagit)).

This simulator is part of a personal project called Symbion.

## B/S notation

The grid is a torus. Each cell looks at its eight Moore neighbors. A rule is written `B.../S...`.

- Digits after `B` are the neighbor counts that make a dead cell come alive.
- Digits after `S` are the neighbor counts that let a live cell stay alive.

Conway's Life is `B3/S23`: birth on 3 live neighbors, survival on 2 or 3. `B/S` is the empty rule, and every cell dies. Digits run from `0` through `8`. Parsing ignores case, drops duplicate digits, and sorts the counts.

## The 18-bit genome

Each rule is 18 bits. Bits 0 to 8 are birth for neighbor counts 0 through 8. Bits 9 to 17 are survival for the same counts. There are 2^18 = 262,144 possible rules.

The genetic algorithm flips each bit independently, crosses two parents uniformly, and picks parents by tournament, with elitism. The initial population includes a few well-known Life-like rules (Life, HighLife, and others) and fills the rest with random genomes. Those names are starting material for the search.

In the per-cell variant, every cell carries the same kind of 18-bit genome. A newborn copies one live Moore neighbor chosen at random, then each bit flips with the mutation rate. Cells that stay alive keep their genome. A birth with no live neighbor can happen only when birth on zero neighbors is allowed. That cell keeps its previous genome and is not mutated. `--inheritance majority` copies each bit from a strict majority of the live neighbors. A tie leaves that bit unset. `--inheritance neutral` copies one cell chosen uniformly from the whole grid, live or dead.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Core dependencies are numpy, matplotlib, and pillow. The silent MP4 clip also needs imageio and imageio-ffmpeg:

```bash
pip install -e ".[clip]"
```

## Run

Search for one global rule. Defaults: 30 generations, population 32, 64 by 64 grid, 80 steps, seed 0. Artifacts go to `outputs/evolve/`.

```bash
python -m symbion.life evolve --generations 30 --seed 0
```

Run the per-cell variant. Defaults: 200 steps, 64 by 64 grid, seed 0, mutation rate 0.02, random parent, initial rule `B3/S23`. Artifacts go to `outputs/percell/`.

```bash
python -m symbion.life percell --steps 200 --seed 0
```

Write a silent 1080x1080 H.264 clip of the per-cell run, 15 seconds at 30 frames per second. This needs the `clip` extra. The default file is `outputs/percell_clip.mp4`.

`--palette survival` colors each live cell by its number of survival bits: 2 cyan, 3 yellow, 4 orange, 5 magenta, and 6 or more white. The frame carries the legend `survival rules: 2 3 4 5 6+`. The grid is 108 cells on a side. On the 1080 canvas each cell is 10 pixels: 9 of color and a 1 pixel black gap.

```bash
python -m symbion.life clip --side 108 --seed 0 --mutation-rate 0.002 --palette survival
```

`--palette genome` is the default. It colors cells from the 18-bit genome and keeps `B3/S23` cyan. `--palette lineage` keeps a copied genome the same color as its parent and shifts the hue when a bit mutates.

Checks:

```bash
ruff check .
ruff format --check .
pytest
```

## Seeds

The same seed and the same settings reproduce the same run. Stochastic choices go through NumPy generators.

For the genetic search, the seed is split with `numpy.random.SeedSequence` into two streams. One stream draws the initial grids. The other draws tournament selection, crossover, and mutation. Holdout grids come from the grid stream, after the search grids. The search uses only the search grids when it chooses a parent. Holdout grids are a comparison, scored after the fact.

For the per-cell run, one generator is built from the seed. It draws the initial grid first, then the parent choices and the bit flips. The clip uses that same draw order.

## Sample figures

These files are sample outputs from the default commands with seed 0.

![Search fitness by generation](figures/fitness_curve.png)

Best and mean search fitness by generation. The dashed line is `B3/S23` on the search grids.

![Same initial grid, Life and the search winner](figures/best_vs_life.png)

The same initial grid under `B3/S23` and under the rule the search kept.

![Per-cell rule diversity](figures/diversity.png)

Unique genomes, the share of the most common rule among live cells, and density.

![Live cells colored by genome](figures/rule_map.png)

Live cells colored by genome at the end of the per-cell run. Dead cells stay dark.

Animations from the same seed: [Life](figures/life_evolution.gif), [the search winner](figures/best_evolution.gif), and [the per-cell run](figures/evolution.gif).

## Part 2: energy and fixed oases

A live cell carries a reserve. The field is four fixed Gaussian oases (standard deviation 7, peak 1). Each tile regenerates 20% of the gap to its local capacity every step. A live cell harvests its own tile and the eight Moore neighbors; a tile is split equally among the live cells that claim it. The cell then pays a metabolic cost of 0.04. Reserve at 0 kills it, even if its B/S rule would keep it. A birth copies one live neighbor and transfers 0.12 from that parent. If the parent has less than 0.12, the birth does not happen. Living cells start with reserve 0.6.

The comparison uses a 108 by 108 torus, initial density 0.3, start rule `B3/S23`, mutation rate 0.002, a random live parent, 180 generations, and seeds 0 through 9. Each seed shares its oasis map and its initial soup across three arms. The zero-cost arm ignores energy. E2 charges the flat cost. E2b multiplies that cost by (survival bits / 2), so `B3/S23` still pays 0.04. Arms are compared with a paired sign-flip test. Seed 0 was used while choosing these costs and is also one of the ten seeds.

At generation 180 the mean survival-bit count is 3.858 with the flat cost and 3.920 with zero cost (p=0.46, not significant). Over generations 40 to 180, the correlation of population with the oases is 0.45 with the cost and 0 without it, and mean activity is 0.024 with the cost and 0.084 without it. E2b ends at 3.604 survival bits (p=0.002 against the zero-cost arm). The flat cost does not reverse the survival-bit drift. What it does change is where cells sit, and how full the grid gets.

```bash
python -m symbion.life e2 --seeds 10 --generations 180 --side 108
```

Figures and `summary.json` go to `outputs/e2/`. The silent oases clip uses the same flat cost and draws the field in faint green. It needs the `clip` extra.

```bash
python -m symbion.life clip --energy --side 108 --seed 0 --mutation-rate 0.002 --palette survival
```

## Prior art

Evolving cellular automata with genetic algorithms was studied by Melanie Mitchell, James P. Crutchfield, and colleagues in the 1990s. That work evolved CA rules to perform computations, including the density classification task. See Mitchell, Hraber, and Crutchfield, "Revisiting the edge of chaos: Evolving cellular automata to perform computations" (Complex Systems, 1993), and Crutchfield and Mitchell, "The evolution of emergent computation" (PNAS, 1995). This repository is a small Life-like simulator in that tradition, scored on sustained activity of an outer-totalistic rule.

## Caveat

The per-cell variant has no selection, so diversity may partly reflect mutation drift. A newborn copies a parent and then bits flip. Nothing in that loop prefers a fitter rule. A rise in the number of distinct genomes can be the mutation process spreading rules.

## License

MIT. Copyright 2026 Olivier Sagit. See [LICENSE](LICENSE).
