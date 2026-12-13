# Internal specifications and implementation notes

This document collects implementation details, numerical tolerances,
complexity bounds, benchmark notes, and internal GUI behaviors moved out of
the user-facing manual (`docs/`). The high-level architecture and module layer
rules remain in [`devdocs/plan.md`](plan.md).

## 1. JSON design schema and validation

`Design.to_dict()` / `save_design()` writes schema version 2:

```json
{
  "schema_version": 2,
  "versions": {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
  "method": "lhs",
  "config": {"optimization": "random-cd", "scramble": true},
  "seed": 42,
  "rng": "PCG64",
  "space": {"bounds": [[0.0, 1.0], [-5.0, 5.0]], "names": ["x0", "x1"]},
  "points": [[0.2, -3.1], [0.5, 1.7]],
  "n_existing": 0
}
```

- Schema version 1 files (written before `n_existing` was added) omit
  `n_existing`; `load_design()` still loads them and defaults `n_existing = 0`.
- `load_design()` rejects unknown schema versions, missing or unknown keys,
  any bit generator other than `"PCG64"`, invalid seeds, a config that does
  not match the method, and points outside the bounds, all with `ValueError`.
- When a saved MaxPro design JSON contains `"swap_iterations": null`, loading
  it resolves the swap budget with the same automatic rule used at sampling
  time: `min(max(10 * n_free * n_dim, 1000), 60000)`.

## 2. Covering radius estimation (`metrics/covering.py`)

`covering_radius` estimates the fill distance deterministically with
`scipy.spatial.KDTree` over a fixed probe set in the unit cube:

- Probes are the first $2^{14} = 16384$ points of a scrambled Sobol' sequence,
  plus the $2^d$ corners of the unit cube when $d \le 10$.
- Scrambling uses a PCG64 generator seeded with a fixed 128-bit `SeedSequence`
  entropy ($\ge 2^{64}$), which no public optiseed seed in $[0, 2^{63})$ can
  reproduce. This avoids systematic collapse to zero against optiseed designs
  such as unscrambled Sobol' prefixes (isolated coordinates can still coincide
  by chance without materially affecting the estimate).
- Above SciPy's Sobol' dimension limit ($d > 21201$), the Sobol' points are
  replaced by $2^{14}$ uniform draws from the same fixed generator.
- Probes are generated and queried in batches of at most 1024 rows so memory
  stays bounded in high dimensions.
- The probe set depends only on the dimension and is fixed for given NumPy and
  SciPy versions.

## 3. MaxPro sampling and augmentation (`strategies/maxpro.py`)

### Two-stage optimization details

1. **Stage 1 (Latin hypercube / swap annealing):**
   - Temperature $T$ decreases geometrically from `5e-2` to `5e-4` in units of
     $\log \psi$.
   - Uses $O(n p)$ memory plus bounded blocks and normally takes $O(n p)$ time
     per swap by reusing log coordinate differences for both affected rows and
     exchanging the chosen column's contributions.
   - Initialization, numerical-drift checks, and final comparison each take
     $O(n^2 p)$ time.
2. **Stage 2 (L-BFGS-B continuous refinement):**
   - Computes objective and gradient together in bounded blocks using direct
     products of coordinate differences.
   - If a product is too small for safe division, the evaluation falls back to
     the log domain. The final comparison always uses the log domain.
   - Takes $O(n^2 p)$ time per evaluation for sampling ($O(n_{\text{new}} n p)$
     for augmentation).
   - Rounding differences can change the optimizer's trajectory and the points
     returned for a fixed seed across library versions or platforms.

### Augmentation greedy start and benchmarks

- `augment(..., method="maxpro")` excludes pairs of two existing points from
  the objective so existing points sharing a coordinate do not make the
  objective infinite.
- New points start from a greedy sequential selection over `100 * n_new`
  uniform candidates (fixed multiplier `AUGMENT_CANDIDATE_RATIO = 100`, not a
  config field), mirroring `MaxProAugment` in the R `MaxPro` package.
- Greedy start costs $O(100 \cdot n_{\text{new}} \cdot (n_{\text{existing}} + n_{\text{new}}) \cdot n_{\text{dim}})$
  time and $O(100 \cdot n_{\text{new}} \cdot n_{\text{dim}})$ memory; with many
  new points it can dominate total runtime.
- In benchmarks on random existing sets ($d = 2, 5, 10$), greedy start +
  stage 1 annealing + stage 2 L-BFGS-B achieved a lower mean criterion over
  pairs involving new points than greedy start alone, greedy start + stage 2,
  or stages 1–2 started from a Latin hypercube of new points.
- Swap budget augmentation benchmarks (mean over 5 seeds of $\psi$ over pairs
  including at least one new point, comparing `1000` swaps vs automatic budget
  vs `25 * n_free * n_dim`):
  - 100 existing + 100 new in 6D: identical $\psi$ across all three budgets
    (greedy start was already strong).
  - 10 existing + 20 new in 8D: `23.38` → `23.25` → `22.28` (over all pairs
    as `evaluate` reports: `23.09` → `22.96` → `22.02`).
  - 5 existing + 12 new in 12D: `15.34` → `14.88` → `14.66`.
- Sampling benchmarks with continuous refinement enabled and automatic swap
  budget in 6D on Apple Silicon: ~0.3 s (200 pts), ~1.3 s (500 pts), ~4.7 s
  (1000 pts).
- GFP benchmark in 6D (200 points): `candidate_ratio=30` vs `10` increased
  `min_distance` by 6.6% and `centered_discrepancy` by 58%, while covering
  radius stayed within seed-to-seed variation.

### Duplicate avoidance in `augment`

- When a reused seed generates candidates that duplicate existing or already
  added points (or share a coordinate in `maxpro`), additional batches are
  drawn from the same generator up to ten retries before raising `ValueError`.
- Distinctness is checked in the real coordinates of the space (as returned)
  so unit-cube round-trip rounding cannot collapse a distinct candidate onto
  an existing point.

## 4. Candidate selection and constraints (`strategies/select.py`, `core/constraint.py`, `strategies/feasible.py`)

### Discrete factor inference for MaxPro selection

- `select(..., config=SelectConfig(criterion="maxpro"))` uses the discrete
  numeric factor extension of Joseph, Gul & Ba (2020), eq. (9): a discrete
  dimension $k$ contributes $(|x_{ik} - x_{jk}| + 1 / m_k)^2$ instead of
  $(x_{ik} - x_{jk})^2$, where $m_k$ is its number of distinct levels.
- A dimension is inferred as discrete when its unit-cube values repeat among
  the distinct rows of `candidates` and `existing` combined; `m_k` counts the
  distinct values there (so off-grid `existing` points add levels).
- This heuristic is discontinuous: a single incidental repeated value switches
  the entire dimension from continuous to discrete. An explicit per-dimension
  override may be added in the future.
- Because the shared-level penalty is finite, `select` does not enforce
  distinct levels: on a 5×5 grid 5 selected points happen to cover all 5
  levels per axis, whereas on a 7×7 grid 7 selected points cover 6 levels per
  axis (repeating levels 0 and 6 and omitting level 4), and on a 4×4×4 grid
  the 3rd point already repeats a level.

### Tie-breaking tolerances and complexity

- Scores within `1e-9` count as ties (ties go to the smallest candidate
  index):
  - For initial center selection and `"maximin"`, the tolerance is relative
    and applies to *squared* Euclidean distances.
  - For `"maxpro"`, scores are compared in log space, so the tolerance is
    absolute on the log score (relative on the score).
  - Comparisons right at the tolerance boundary may differ across platforms or
    library versions.
- Complexity for $N$ candidates, $E$ existing points, $n$ selected points, and
  $d$ dimensions:
  - Both criteria update one score per candidate per step: $O(N (E + n) d)$
    time with no pairwise distance matrix.
  - Duplicate removal sorts candidates and existing points once:
    $O((N + E) \log(N + E) \cdot d)$ time and $O((N + E) d)$ memory.
  - `"maximin"` computes distances to existing points in blocks of at most
    4096 candidates × 1024 existing points (~32 MiB).

### Constraint expressions and `feasible_candidates`

- Constraint input is limited to 4,096 characters and 48 levels of nesting.
- A name containing a line break cannot be quoted in backticks (each line is a
  separate condition); select that column with `x[i]`.
- All branches are evaluated with NumPy floating-point arithmetic. Any NaN in
  an input row or intermediate result marks the row infeasible, even under
  `not` or inside an unused branch of `or`. Infinities follow NumPy comparison
  rules.
- `feasible_candidates` evaluates scrambled Sobol' points in power-of-two
  batches up to 1024 rows. `pool.n_evaluated` and `pool.feasible_fraction`
  include all rows of the final batch, even when extra feasible rows in that
  batch were truncated.

## 5. CLI internals (`cli.py`)

- `--space FILE` uses `load_space()`, enforcing UTF-8 JSON without
  `NaN`/`Infinity` literals or duplicate keys; errors name the file
  (`invalid JSON in 'FILE'`, `expected UTF-8 text in 'FILE'`,
  `invalid space in 'FILE'`).
- `optiseed select` verifies that `--out` and `--indices-out` do not refer to
  the same file (resolving symlinks and checking `os.path.samefile` for hard
  links when both exist) before writing anything.
- Programmatic invocation for tests or scripts is available via
  `optiseed.cli.main(argv)`, which returns the integer exit code (`0` or `1`;
  `argparse` usage errors raise `SystemExit(2)`).

## 6. GUI internals (`gui/`)

### Inputs and state management

- **Seed text input:** Entered as text rather than a numeric widget because
  JavaScript numbers lose integer precision above $2^{53} - 1$, whereas
  optiseed seeds span $[0, 2^{63})$.
- **Existing-points table & upload blocking (`app.py`, `augmentation.py`):**
  - Data columns are keyed by position (`d0`, `d1`, ...), so renaming a
    dimension in the sidebar preserves entered coordinates.
  - While an invalid upload or a design with a mismatched space remains
    selected in the uploader, the tab blocks execution and hides previous
    results until the file is removed/replaced, the sidebar space is updated
    to match, or **Keep the current table** is clicked.
- **Comparison session cache (`comparison.py`):**
  - Keyed by `(n_samples, bounds, names, method, config, effective_seed)`.
  - Keeps the 60 most recently used method results (`MAX_CACHE_ENTRIES = 60`,
    enough for 5 methods × 10 repeats plus headroom). Reused entries preserve
    their original timing.

### Charts and display budgets (`charts.py`)

- Diagonal histograms are pre-binned in Python from unit-cube coordinates to
  avoid Vega-Lite bin-edge floating-point drift hiding Latin hypercube
  one-point-per-bin structure.
- Bin count equals `n_samples` while every bin is at least 2 pixels wide
  (`n_samples <= cell_size // 2`); otherwise `cell_size // 2` bins are used
  and the exact strata occupancy table is displayed below.
- Scatter plots cap total rendered marks at roughly `SCATTER_MARK_BUDGET = 30_000`
  across all scatter cells (`30_000 // n_cells` per cell; 2,000 per cell for
  6 dimensions / 15 cells).
- Above the cap, a fixed pseudorandom subset (PCG64 seeded with fixed entropy
  derived from `"optiseed-scatter"`) is drawn instead of evenly spaced indices,
  which would alias with Sobol' structure.
- Priority roles (`new`, `selected`) take capacity first and are drawn in full
  when they fit; remaining roles share leftover capacity proportionally by
  largest remainder, with at least 1 point guaranteed per role (so if
  `selected` fills the entire 2,000-point cell cap in 6D, 1 `existing` point
  is still drawn for 2,001 points total). Unselected `candidate` background
  points use only whatever budget remains.

### Comparison repeats, statistics, and deterministic exports (`comparison.py`)

- **Repeat seeds:** Repeat 1 uses the effective seed `seed`. Repeat $r \ge 2$
  uses word $r - 2$ of
  `numpy.random.SeedSequence(seed).generate_state(repeats - 1, dtype=numpy.uint64)`
  right-shifted by 1 bit so $0 \le \text{seed} < 2^{63}$. Earlier words do not
  depend on `repeats`, so increasing `repeats` preserves earlier repeats and
  cache hits.
- **Summary statistics:** Sample standard deviation uses $n - 1$ in the
  denominator. If a metric is undefined (`None` or NaN) in any repeat of a
  method, the method's mean is `None`. Infinite values of one sign yield that
  infinity with undefined SD; mixing `+inf` and `-inf` yields `None`.
- **Ranking and Pareto dominance:** Per-metric ties are decided once by
  sorting best-to-worst and chaining adjacent values within a relative
  tolerance of `1e-12` (`BEST_RELATIVE_TOLERANCE`). Tied values share their
  average rank. Pareto dominance is evaluated on these transitive ranks so
  dominance has no cycles and at least one method is always on the front.
- **Deterministic downloads:** CSV files write floats with `repr(float)` for
  exact round-tripping (`inf`/`-inf` as text, undefined/NaN as empty cells).
  `comparison.zip` sets fixed modification timestamp `(1980, 1, 1, 0, 0, 0)`,
  Unix permissions `0o644`, and `create_system = 3` (Unix), so the archive
  bytes match across platforms with the same zlib.

### Local documentation server (`launcher.py`, `documentation.py`)

- `optiseed-gui` searches for a directory containing `index.html` in order:
  1. `OPTISEED_DOCS_DIR` environment variable,
  2. `docs/_build/html` in a source checkout (editable installs),
  3. bundled `optiseed/_docs` inside an installed wheel.
- The first match is served on `127.0.0.1` on an ephemeral free port (no
  directory listings, path traversal outside the root returns 404), and its
  base URL is passed to the Streamlit page via `OPTISEED_DOCS_URL`.
- `documentation.py` accepts only well-formed `http` or `https` URLs with a
  hostname and valid port (`1..65535`). Users may also set `OPTISEED_DOCS_URL`
  manually before starting `optiseed-gui` to point links at hosted docs when
  no local manual is found.
