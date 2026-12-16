# optiseed

日本語: [README.ja.md](README.ja.md)

Space-filling initial designs (seeds) for optimization algorithms such as
Bayesian optimization, CMA-ES, and genetic algorithms.

- Five sampling methods: Sobol', Latin hypercube (optionally `random-cd`
  optimized), greedy farthest point, Best Candidate, and MaxPro.
- Adding points: add space-filling points around any existing points (`gfp`,
  `best-candidate`, or `maxpro`), keeping the existing points unchanged.
- Generating points under constraints: generate feasible candidates inside
  regions defined by constraint expressions or Python functions
  (`feasible_candidates`, `parse_constraint`) and select space-filling points
  from them (`select`).
- Candidate selection: choose space-filling points from any finite pool you
  supply (feasible points of a constrained region, a discrete grid, or a list
  of available experiments) by maximin or MaxPro, optionally around points
  already chosen. Deterministic, no seed required.
- Quality metrics: centered discrepancy, minimum distance, covering radius
  (fill distance), minimum distance over 2-D projections, and the MaxPro
  criterion.
- Reproducible: every design records its method, config, seed used, and
  package versions in JSON; points are saved as CSV.
- Two interfaces over one API: Python (`optiseed.api`, re-exported from
  `optiseed`) and an optional Streamlit GUI (`optiseed-gui`).

## Installation

Python 3.12 or newer. The runtime dependencies are `numpy` and `scipy` only.

optiseed is distributed through GitHub Releases, not PyPI. Install the wheel
attached to a [release](../../releases):

```console
pip install optiseed-0.4.1-py3-none-any.whl
pip install "optiseed-0.4.1-py3-none-any.whl[gui]"   # with the optional Streamlit GUI
```

## Python quick start

```python
import optiseed

space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
design = optiseed.sample(16, space, "lhs", seed=42)
print(design.points.shape)  # (16, 2)

report = optiseed.evaluate(design)
print(report.centered_discrepancy, report.min_distance, report.covering_radius)

# Configure a method; omitted fields keep their defaults.
config = optiseed.make_config("maxpro", swap_iterations=200)
maxpro = optiseed.sample(8, space, "maxpro", config=config, seed=0)

# Without a seed, a fresh one is drawn and recorded in the design.
fresh = optiseed.sample(16, space, "sobol")
again = optiseed.sample(16, space, "sobol", seed=fresh.seed)
assert again == fresh

# Save and load the full design (JSON), points (CSV), and search space (JSON).
optiseed.save_design(design, "design.json")
optiseed.save_points(design.points, "points.csv", space=space)
optiseed.save_space(space, "space.json")
assert optiseed.load_design("design.json") == design
assert optiseed.load_space("space.json") == space
points = optiseed.load_points("points.csv", space=space)
print(optiseed.evaluate_points(points, space=space).maxpro_criterion)

# Add 8 points around existing ones (here the loaded CSV points).
augmented = optiseed.augment(points, 8, space, "maxpro", seed=1)
print(augmented.n_existing, augmented.n_samples)  # 16 24

# Constraints: generate feasible candidates, then select space-filling points.
pool = optiseed.feasible_candidates(space, "width + angle <= 8", 40, seed=0)
selection = optiseed.select(pool.points, 4, space=space)
print(selection.indices.shape, selection.points.shape)  # (4,) (4, 2)

# Select more points around ones already chosen.
more = optiseed.select(pool.points, 4, space=space, existing=selection.points)
print(more.n_existing, more.points.shape)  # 4 (4, 2)
```

Regenerating a design from its recorded method, config, seed used, and number
of points gives the same points with the same optiseed, NumPy, and SciPy
versions and environment. For an augmented design, also pass the existing
points it started from (`design.points[:design.n_existing]`), which the saved
design contains. Saved JSON and CSV files restore coordinates bit for bit
everywhere.

## GUI

```console
optiseed-gui   # needs the gui extra (see Installation)
```

Set the number of points, parameters, and seed in the **Shared settings**
sidebar, then use any of the four tabs:

- **Generate**: generate points with one method, inspect the points, quality
  report, and seed used, and download the result (JSON) or points (CSV).
- **Compare methods**: run several methods with the same inputs and one shared
  seed, and compare their quality metrics, runtimes, and plots side by side.
- **Add points**: add new points around existing ones (from an uploaded points
  CSV or result JSON, or typed into a table), view existing and new points in
  different colors, and download the combined result or only the new points.
- **Constraints & Select**: choose space-filling points from candidates
  generated in the space or uploaded from a file, optionally filtered by
  constraints such as `temperature + 10 * pressure <= 100` and around existing
  points, and download the selected points and their candidate indices.

![The Generate tab: sidebar Parameters table and 30 MaxPro points with their scatter-plot matrix](docs/_static/gui/generate.png)

<details>
<summary>The Constraints & Select tab</summary>

![The Constraints & Select tab: 15 points selected by maximin over 150 light gray candidates generated in a constrained region](docs/_static/gui/select.png)

</details>

The manual's [GUI page](docs/gui.rst) shows every tab.

## Methods

| Method | Name | Idea |
|---|---|---|
| Sobol' sequence | `sobol` | Low-discrepancy sequence (optionally scrambled); best balance when `n` is a power of two. |
| Latin hypercube | `lhs` | One point per equal interval in every dimension; optional `random-cd` discrepancy optimization. |
| Greedy farthest point | `gfp` | Farthest-first selection from `candidate_ratio * n` uniform candidates. |
| Best candidate | `best-candidate` | Mitchell's algorithm: picks the best of `candidates_per_point * (k - 1)` fresh candidates for the `k`-th point. |
| MaxPro | `maxpro` | Minimizes the MaxPro criterion (Joseph, Gul & Ba, 2015) using Latin hypercube annealing and L-BFGS-B refinement. |

## Metrics

For continuous-only spaces, all metrics are computed in 0–1 normalized
coordinates (mixed spaces use per-column normalized differences).

| Metric | Better | Notes |
|---|---|---|
| `centered_discrepancy` | lower | SciPy's squared centered L2 discrepancy; depends on the dimension. |
| `min_distance` | higher | Smallest Euclidean distance between any two points. |
| `covering_radius` | lower | Largest distance from any point in the normalized space to its nearest point (fill distance); deterministic lower-bound estimate that can lose accuracy in high dimensions. |
| `projection_2d_min_distance` | higher | Smallest pairwise distance across all 2-D projections. |
| `maxpro_criterion` | lower | Overall projection quality; `inf` when two points share a continuous coordinate. |

## Documentation

The Sphinx manual in `docs/` covers usage, optimizer recipes, every method with
references, the GUI, reproducibility, and the API reference. Build the English
and Japanese manuals with:

```console
scripts/build-docs.sh
```

## Development

```console
uv sync --all-groups --all-extras --locked
scripts/check.sh
```

See [`DEVELOPMENT.md`](DEVELOPMENT.md) for the full workflow.

## License

MIT
