# optiseed

Space-filling initial designs (seeds) for optimization algorithms such as
Bayesian optimization, CMA-ES, and genetic algorithms.

- Five sampling methods: Sobol, Latin hypercube (optionally `random-cd`
  optimized), greedy farthest point, Best Candidate, and MaxPro.
- Augmentation: add space-filling points to any existing point set (`gfp`,
  `best-candidate` or `maxpro`), keeping the existing points unchanged.
- Candidate selection: choose space-filling points from a finite set you
  supply (feasible points of a constrained domain, a grid, a pool of
  available experiments), by maximin or MaxPro, optionally around points
  already chosen. Deterministic, no seed.
- Quality metrics: centered discrepancy, minimum pairwise distance, minimum
  distance over 2-D projections, and the MaxPro criterion.
- Reproducible: every design records its method, config, effective seed and
  package versions, and is saved as JSON; point sets are saved as CSV.
- Three interfaces over one API: Python (`optiseed.api`, re-exported from
  `optiseed`), a CLI (`optiseed`), and an optional Streamlit GUI
  (`optiseed-gui`).

## Installation

Python 3.12 or newer. The runtime dependencies are `numpy` and `scipy` only.

optiseed is distributed through GitHub Releases, not PyPI. Install the wheel
attached to a [release](../../releases):

```console
pip install optiseed-0.1.0-py3-none-any.whl
pip install "optiseed-0.1.0-py3-none-any.whl[gui]"   # with the optional Streamlit GUI
```

## Python quick start

```python
import optiseed

space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
design = optiseed.sample(16, space, "lhs", seed=42)
print(design.points.shape)  # (16, 2)

report = optiseed.evaluate(design)
print(report.centered_discrepancy, report.min_distance)

# Configure a method; omitted fields keep their defaults.
config = optiseed.make_config("maxpro", swap_iterations=200)
maxpro = optiseed.sample(8, space, "maxpro", config=config, seed=0)

# Without a seed, a fresh one is drawn and recorded in the design.
fresh = optiseed.sample(16, space, "sobol")
again = optiseed.sample(16, space, "sobol", seed=fresh.seed)
assert again == fresh

# Save the full design as JSON and the points alone as CSV.
optiseed.save_design(design, "design.json")
optiseed.save_points(design.points, "points.csv", space=space)
assert optiseed.load_design("design.json") == design
points = optiseed.load_points("points.csv", space=space)
print(optiseed.evaluate_points(points, space=space).maxpro_criterion)

# Add 8 points to existing ones (here the loaded CSV points).
augmented = optiseed.augment(points, 8, space, "maxpro", seed=1)
print(augmented.n_existing, augmented.n_samples)  # 16 24

# Select 4 of the augmented points, taking the first 2 as already chosen.
selection = optiseed.select(
    augmented.points[2:], 4, space=space, existing=augmented.points[:2]
)
print(selection.indices.shape, selection.points.shape)  # (4,) (4, 2)
```

Regenerating a design from its recorded method, config, seed and number of
points gives the same points with the same optiseed, NumPy and SciPy versions
and environment; for an augmented design, also pass the existing points it
started from, `design.points[:design.n_existing]`, which the saved design
contains. The saved JSON and CSV files restore the coordinates bit for bit
everywhere.

## Command line

The search space is given either inline with `--bounds` (a JSON list of
`[lower, upper]` pairs; names default to `x0`, `x1`, ...) or with
`--space FILE`, a JSON file with the bounds and optional names. The examples
below use this `space.json`:

```json
{"bounds": [[0, 1], [-5, 5]], "names": ["width", "angle"]}
```

```console
$ optiseed methods
sobol
lhs
gfp
best-candidate
maxpro
$ optiseed sample --method lhs --n 20 --bounds '[[0, 1], [-5, 5]]' --seed 42 --out design.json
wrote 20 points (lhs, n_dim=2, seed=42) to design.json
$ optiseed sample --method gfp --n 20 --space space.json --config '{"candidate_ratio": 20}' --out points.csv
$ optiseed evaluate design.json
$ optiseed evaluate points.csv --space space.json
$ optiseed augment --existing points.csv --space space.json --method gfp --n 10 --out augmented.json
$ optiseed select points.csv --space space.json --n 5 --criterion maxpro --out selected.csv --indices-out indices.csv
```

A CSV file is evaluated against the space it was written with, since its
header must match the space names; the same holds for `augment --existing`,
which keeps the CSV points and adds `--n` new ones, and for `select`, which
writes the selected candidates to `--out` and their 0-based row numbers to
`--indices-out` (both CSV files, which must differ). For `sample` and
`augment`, `--out` ending in `.json` writes the full design and `.csv` the
points only. The exit status is 0 on success, 1 for invalid input values or
unreadable files, and 2 for usage errors.

## GUI

```console
optiseed-gui   # needs the gui extra (see Installation)
```

Set the number of points, bounds and seed in the sidebar. The **Generate** tab
samples one method: inspect the points, the quality report and the effective
seed, and download the design JSON or the points CSV. The **Compare methods**
tab samples several methods with the same inputs and one shared seed, and
compares their quality metrics, timings and point plots side by side. The
**Augment** tab adds new points to existing ones (an uploaded points CSV or
design JSON, or points typed into a table), plots existing and new points in
different colours, and downloads the combined design or the new points only.
The **Select** tab chooses space-filling points from candidates generated in
the space or uploaded, optionally inside a region given by constraints such
as `temperature + 10 * pressure <= 100` and around existing points, and
downloads the selected points and their candidate indices.

![The Generate tab: sidebar bounds table and a 30-point MaxPro design with its scatter-plot matrix](docs/_static/gui/generate.png)

<details>
<summary>The Select tab</summary>

![The Select tab: 15 points selected by maximin over 150 faint candidates generated in a constrained region](docs/_static/gui/select.png)

</details>

The manual's [GUI page](docs/gui.rst) shows every tab.

## Methods

| Method | Name | Idea |
|---|---|---|
| Sobol' sequence | `sobol` | Low-discrepancy sequence (optionally scrambled); best balance when `n` is a power of two. |
| Latin hypercube | `lhs` | One point per stratum in every dimension; optional `random-cd` discrepancy optimization. |
| Greedy farthest point | `gfp` | Farthest-first selection from `candidate_ratio * n` uniform candidates. |
| Best candidate | `best-candidate` | Mitchell's algorithm: the best of `candidates_per_point * (k - 1)` fresh candidates for the k-th point. |
| MaxPro | `maxpro` | Minimizes the maximum projection criterion (Joseph, Gul & Ba, 2015) by Latin hypercube annealing and L-BFGS-B. |

## Metrics

All metrics are computed on the points mapped to the unit cube.

| Metric | Better | Notes |
|---|---|---|
| `centered_discrepancy` | lower | SciPy's squared centered L2 discrepancy; depends on the dimension. |
| `min_distance` | higher | Smallest pairwise distance. |
| `covering_radius` | lower | Largest distance from a point of the cube to its nearest design point (fill distance); a deterministic lower-bound estimate that can degrade in high dimensions. |
| `projection_2d_min_distance` | higher | Smallest pairwise distance over all 2-D projections. |
| `maxpro_criterion` | lower | `inf` when two points share a coordinate. |

## Documentation

The Sphinx manual in `docs/` covers usage, every method with references, the
CLI, the GUI, reproducibility, and the API reference:

```console
uv run --group docs sphinx-build -b html docs docs/_build/html
```

## Development

```console
uv sync --all-groups --all-extras --locked
scripts/check.sh
```

See [`DEVELOPMENT.md`](DEVELOPMENT.md) for the full workflow.

## License

MIT
