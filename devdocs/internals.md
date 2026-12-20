# Internal specifications and implementation notes

This document collects implementation details, numerical tolerances,
complexity bounds, benchmark notes, and internal GUI behaviors moved out of
the user-facing manual (`docs/`). The high-level architecture and module layer
rules remain in [`devdocs/plan.md`](plan.md).

## 1. JSON and CSV schemas and validation

`Design.to_dict()` / `save_design()` writes schema version 2 for every space:

```json
{
  "schema_version": 2,
  "versions": {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
  "method": "lhs",
  "config": {"optimization": "random-cd", "scramble": true},
  "seed": 42,
  "rng": "PCG64",
  "space": {"parameters": [
    {"kind": "continuous", "name": "x0", "lower": 0.0, "upper": 1.0},
    {"kind": "continuous", "name": "x1", "lower": -5.0, "upper": 5.0}
  ]},
  "points": [[0.2, -3.1], [0.5, 1.7]],
  "n_existing": 0
}
```

- `n_existing` is a required key; `load_design()` rejects a file without it.
- **Seed generation and RNG:** Valid seeds are integers in $[0, 2^{63})$
  (booleans rejected). When `seed=None`, a fresh 63-bit integer is drawn from
  operating-system entropy via `numpy.random.SeedSequence` and recorded on the
  result (`design.seed` or `pool.seed`). All randomness within a single call
  comes from one `numpy.random.Generator(numpy.random.PCG64(seed))`.
- `load_design()` rejects unknown schema versions, missing or unknown keys,
  any bit generator other than `"PCG64"`, invalid seeds, a config that does
  not match the method, and points outside the bounds, all with `ValueError`.
- When a saved MaxPro design JSON contains `"swap_iterations": null`, loading
  it resolves the swap budget with the same automatic rule used at sampling
  time: `min(max(10 * n_free * n_dim, 1000), 60000)`.
- **Continuous-only compatibility:** A space whose columns are all linear `Continuous`
  (even when built via `Space.from_parameters`) uses the same sampling path,
  fixed-seed points, and float CSV format as one built from bounds.
- **Schema version 2 JSON:** `save_space()` writes
  `{"schema_version": 2, "parameters": [...]}` and `save_design()` writes the
  same list under `"space"` with typed JSON values in `"points"`. Log-scale
  columns add `"scale": "log"`; linear columns omit the key.
- **Older formats, read only:** Up to 0.4.1, linear continuous-only spaces were
  saved as schema version 1 design JSON (`"space": {"bounds", "names"}`) and
  unversioned space JSON (`{"bounds", "names"}`, with `names` optional). Both
  still load and are saved back as version 2.
- **Mixed CSV format:** `save_points()` writes a header matching `space.names`,
  decimal integers for `Integer`, exact labels for `Categorical` (quoted per
  standard CSV rules when needed, preserving whitespace), lowercase `true` /
  `false` for `Boolean`, and floats for `Continuous` and `Discrete`.
  `load_points()` validates each cell against the column's parameter type.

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
- **Mixed spaces (`metrics/_mixed.py`):** When every column is non-continuous
  and the total discrete product size is at most `16384`, `covering_radius`
  evaluates every combination exhaustively for an exact value. Otherwise it
  uses 16,384 mapped probe points without corner augmentation (a deterministic
  lower bound). Because categorical gaps depend only on equality, permuting
  category labels never changes pairwise distances (`min_distance`,
  `projection_2d_min_distance`), `maxpro_criterion`, or the exact exhaustive
  `covering_radius`; however, the probe-based estimated `covering_radius` can
  change with declaration order because fixed probe coordinates are mapped
  through equal-width bins in declaration order.

## 2a. Sampler backend and scaling internals (`strategies/sobol.py`, `lhs.py`, `gfp.py`, `best_candidate.py`)

- **`"sobol"`:** Delegates to `scipy.stats.qmc.Sobol` (suppressing SciPy's
  non-power-of-two balance warning), supporting non-power-of-two sizes up to
  SciPy's `2**30` sequence limit (and `MAXDIM = 21201`).
- **`"lhs"`:** Delegates to `scipy.stats.qmc.LatinHypercube` with the call's
  PCG64 generator.
- **`"gfp"`:** Draws `candidate_ratio * n` uniform candidates in $[0, 1]^d$,
  picks the first point uniformly at random, and selects subsequent points by
  farthest-first traversal with ties broken in favor of the earlier candidate
  (smallest index). Each chosen candidate is removed from further
  consideration, so distinct candidates are selected in the unit cube (in
  `sample`, extremely narrow floating-point bounds can still round distinct
  unit-cube points to the same output coordinates).
- **`"best-candidate"`:** Breaks distance ties in favor of the earlier
  candidate (smallest index). In up to five dimensions (`n_dim <= 5`), once
  512 points have been placed (including any existing points), nearest-neighbor
  queries switch to `scipy.spatial.KDTree`, giving roughly $O(n^2 \log n)$
  runtime for large designs. In higher dimensions (`n_dim > 5`), checking every
  candidate against every placed point takes $O(n^3)$ overall.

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
  objective infinite. Each stage (Stage 1 simulated-annealing swaps and
  optional Stage 2 L-BFGS-B refinement) is kept only when it improves the
  objective.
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
  added points (or share a coordinate in `maxpro` on continuous-only spaces),
  additional batches are drawn from the same generator up to ten retries before
  raising `ValueError` (this can happen, for example, when bounds are so narrow
  that very few distinct floating-point coordinates exist).
- Distinctness is checked in the real coordinates of the space (as returned)
  so unit-cube round-trip rounding cannot collapse a distinct candidate onto
  an existing point.

## 4. Candidate selection and constraints (`strategies/select.py`, `core/constraint.py`, `strategies/feasible.py`)

### Discrete factor inference for MaxPro selection

- Standard MaxPro becomes infinite whenever two points share an exact
  coordinate, which happens constantly on discrete grids.
- `select(..., config=SelectConfig(criterion="maxpro"))` uses the discrete
  numeric factor extension of Joseph, Gul & Ba (2020), eq. (9): a discrete
  dimension $k$ contributes $(|x_{ik} - x_{jk}| + 1 / m_k)^2$ instead of
  $(x_{ik} - x_{jk})^2$, where $m_k$ is its number of distinct levels.
- In continuous-only spaces, a dimension is inferred as discrete when its
  unit-cube values repeat among
  the distinct rows of `candidates` and `existing` combined; `m_k` counts the
  distinct values there (so off-grid `existing` points add levels). Dimensions
  without repeated values use the standard continuous MaxPro formula.
- In mixed spaces, `select` uses the mixed greedy of Section 6 instead: the
  discrete factors and their level counts come from the declared parameter
  kinds, and when every candidate's MaxPro score is infinite the step falls
  back to the maximin score.
- This heuristic is discontinuous: a single incidental repeated value switches
  the entire dimension from continuous to discrete. An explicit per-dimension
  override may be added in the future.
- Because the shared-level penalty is finite, `select` does not enforce
  distinct levels: on a 5×5 grid 5 selected points happen to cover all 5
  levels per axis, whereas on a 7×7 grid 7 selected points cover 6 levels per
  axis (repeating levels 0 and 6 and omitting level 4), and on a 4×4×4 grid
  the 3rd point already repeats a level.

### Tie-breaking tolerances and complexity

- When no `existing` points are provided, the first selected point is the
  candidate closest to the center of the unit cube. In mixed spaces the
  distance to the center uses the numeric columns only; with no numeric
  columns, the first distinct candidate is chosen.
- Duplicate candidates and candidates equal to an `existing` point are skipped
  before selection (for duplicate candidates, only the first occurrence is
  kept).
- Scores within `1e-9` count as ties:
  - Ties go to the candidate with the smallest row index. With `"maximin"` in a
    space that has both numeric and categorical/boolean columns, tied scores
    are broken first in favor of the larger mixed distance $D$ (see Section 6),
    then by smallest row index.
  - For initial center selection and `"maximin"`, the tolerance is relative
    and applies to *squared* Euclidean distances.
  - For `"maxpro"`, scores are compared in log space, so the tolerance is
    absolute on the log score (relative on the score).
  - Comparisons right at the tolerance boundary may differ across platforms or
    library versions.
- Complexity for $N$ candidates, $E$ existing points, $n$ selected points, and
  $d$ dimensions:
  - Both criteria update one score per candidate per step: $O(N (E + n) d)$
    time with no pairwise distance matrix (selecting from 100,000 candidates
    in ten dimensions uses a few tens of megabytes).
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
- When the space has at least one continuous dimension, `feasible_candidates`
  filters scrambled Sobol' points in power-of-two batches up to 1024 rows, up
  to `max_candidates` (default `2**20`), skipping repeated feasible rows in
  mixed spaces. `pool.n_evaluated` and `pool.feasible_fraction` include all
  rows of the final batch, even when extra feasible rows in that batch were
  truncated.
- When every column is non-continuous (a finite discrete product of size
  $M = \prod_k m_k$), `feasible_candidates` samples distinct combinations
  without replacement up to `min(M, max_candidates)`.
- When too few feasible points are found, `feasible_candidates` raises
  `ValueError`:
  - Continuous-only spaces report the accepted count, evaluated count, and
    observed feasible fraction.
  - Mixed spaces report counts (`evaluated`, `accepted`, and `unique`) and
    whether the finite space or the evaluation budget was exhausted.
  - When a finite discrete product is exhausted and some feasible combinations
    were found, the message states the largest request that can succeed; if the
    constraint rejected some combinations, it also notes whether relaxing it
    helps (and if none are feasible, it asks the user to relax the constraint).

## 5. GUI internals (`gui/`)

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
- **Stale-result handling on the Generate tab (`state.is_design_current`, `app.py`):**
  - While the sidebar table is invalid (`space is None`), **Download space
    (JSON)** is disabled and **Generate** shows *Fix the parameters in the
    sidebar first.*
  - Two exceptions apply on **Generate**:
    - Pressing **Generate** with invalid inputs clears the stored design and
      shows the `ValueError` message itself instead of *Fix the parameters in
      the sidebar first.*
    - A design generated from a continuous-only table stays visible, with its
      downloads, while the sidebar remains continuous-only—even while
      continuous bounds are being edited or are temporarily invalid
      (`space is None` and `not bounds.declares_mixed()`). As soon as any row
      declares a non-continuous kind (`declares_mixed()`) or the stored design
      came from a mixed space, the design stays visible only while
      `space == design.space`.
- **Comparison session cache (`comparison.py`):**
  - Keyed by `(n_samples, space.parameters, method, config, effective_seed)` so
    that changing parameter kinds, level order, or middle levels invalidates
    cached entries.
  - Keeps the 60 most recently used method results (`MAX_CACHE_ENTRIES = 60`,
    enough for 5 methods × 10 repeats plus headroom). Reused entries preserve
    their original timing.

### Charts and display budgets (`charts.py`)

- Diagonal histograms are pre-binned in Python from unit-cube coordinates to
  avoid Vega-Lite bin-edge floating-point drift hiding Latin hypercube
  one-point-per-bin structure.
- Bin count (`charts.histogram_bin_count`) targets about $\sqrt{n}$ bins,
  at least `min(n_samples, 5)` and at most `cell_size // 4` (every bin at
  least `MIN_BIN_WIDTH` = 4 pixels wide), then snaps to the divisor of
  `n_samples` closest to it within a factor of `BIN_SNAP_FACTOR` = 1.5 if
  such a divisor exists (otherwise the target is rounded to the nearest
  integer, e.g. 5 bins for 23 points), so that when it snaps every bin
  covers a whole number of the `n_samples` equal strata. The exact
  interval coverage table below the charts counts the strata themselves.
- In mixed spaces:
  - Categorical and boolean dimensions display their declared levels in
    declaration order on chart axes, and their diagonal cells show frequency
    bar charts counting points per level (excluded from the interval coverage
    table).
  - Numeric discrete levels use their actual numeric values in the **Original**
    view and equal-width bin centers (`Space.to_unit_cube`) in the **0–1
    normalized** view.
  - Nearest-neighbor distance histograms (shown for two or more points) use
    0–1 normalized Euclidean distances in continuous spaces and normalized
    mixed distances in mixed spaces.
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

## 6. Mixed parameter spaces (`core/space.py`, `core/_mixed.py`, `strategies/_mixed.py`)

### Parameter numeric and label limits

- `Continuous`: finite `lower < upper` with finite width (`0 < upper - lower < inf`).
- `Integer`: inclusive integer range `lower < upper` with `|endpoint| < 2**53`
  and `2` to `2**51` levels (`2 <= upper - lower + 1 <= 2**51`).
- `Discrete`: at least two finite numeric `levels`, strictly increasing both in
  `float64` and after linear normalization `(v - levels[0]) / (levels[-1] - levels[0])`
  to `[0, 1]`.
- `Categorical`: at least two distinct non-empty UTF-8 string `levels`, subject
  to the same CSV formula restrictions as dimension names.
- `Boolean`: two symmetric levels (`False` and `True`).

### Unit-cube bin mapping, log scale, and binary-grid bias

- **Log-scale continuous parameters:** `Continuous(..., scale="log")` requires
  `lower > 0` and maps to 0–1 normalized coordinates with
  $u = (\log x - \log \text{lower}) / (\log \text{upper} - \log \text{lower})$.
  Every sampling method, quality metric, `select()`, `augment()`,
  `feasible_candidates()`, and `evaluate_points()` uses that coordinate, while
  returned points, constraints, CSV files, and typed records stay in original
  values.
- `Space.from_unit_cube` maps linear continuous columns linearly and maps each
  non-continuous column of $m$ levels by equal-width bins
  $j = \min(\lfloor m u \rfloor, m - 1)$ (with $u = 1$ in the last bin), so a
  uniform $u \in [0, 1]$ selects every level with equal probability $1 / m$—even
  when numeric levels are unevenly spaced.
- `Space.to_unit_cube` maps level $j$ to its bin center $(j + 0.5) / m$, so
  levels round-trip exactly while the position within a bin is discarded.
- On binary grids (Sobol' and PCG64), level counts per bin differ by at most 1
  for $m \le 2^{20}$ (relative bias at most $2^{-10}$ on the 30-bit Sobol'
  grid); larger integer ranges ($m > 2^{20}$) draw extra PCG64 digits for exact
  equal probability on a uniform grid.
- A short unscrambled Sobol' prefix need not have uniform level counts; equal
  probability is a property of the coordinate mapping, not of every finite
  sample.
- When every column is non-continuous, candidate pools and the Sobol' fallback
  draw uniformly from the combinations not used yet, so level frequencies
  follow the remaining combinations (for example, in `Boolean` × `Integer(0, 2)`
  with existing rows `(False, 0)` and `(False, 1)`, most remaining combinations
  have `True`). Criterion-driven methods (`"gfp"`, `"best-candidate"`,
  `"maxpro"`) then score candidates by their criterion, which can strongly
  favor certain levels (such as points farther from existing points).

### Method internals in mixed spaces

- **`"lhs"`:** For each non-continuous column with $m$ levels and $n = qm + r$,
  `"lhs"` assigns $q + 1$ points to $r$ randomly chosen levels and $q$ points
  to the rest (so level counts differ by at most 1, and $n < m$ has no repeated
  levels). Continuous columns keep exact one-point-per-stratum coverage in
  latent unit-cube coordinates (though extremely narrow floating-point bounds
  can collapse adjacent strata after scaling). `random-cd` runs before
  discretization; on finite discrete products, duplicate rows are repaired
  without losing level balance.
- **`"sobol"`:** Low-discrepancy balance is not guaranteed for non-power-of-two
  level counts or after deduplication or fallback to unused combinations on a
  finite discrete product.
- **`"gfp"`, `"best-candidate"`, and `select` (`"maximin"`):** Score candidates
  in returned coordinates using the mixed Euclidean distance $D$ (normalized
  numeric gaps and mismatch `1` for categorical and boolean columns). When the
  space has both numeric and categorical/boolean columns, $D$ alone would let
  points with different levels repeat the same numeric values. Each candidate
  is therefore scored by $\min(D_{\text{nearest}}, \kappa N_{\text{nearest}})$,
  where $N_{\text{nearest}}$ is its nearest distance over numeric columns only
  and $\kappa = 1.5 \min(T, n)^{1/p}$, with $T$ categorical/boolean level
  combinations, $p$ numeric columns, and $n$ points in the final design
  (including existing points). Ties go to the larger $D$. This keeps the
  numeric projection of the whole design space-filling—as in optimal sliced
  Latin hypercube designs (Ba, Myers, and Brenneman 2015)—at the cost of a
  slightly smaller `min_distance` and a slightly larger `covering_radius`,
  since both metrics measure $D$. On finite discrete products, candidate pools
  are drawn without replacement up to the remaining capacity.
- **`"maxpro"`:** Starts from a balanced mixed LHS (or greedy MaxPro
  initialization in `augment`), optimizes the mixed MaxPro criterion of Joseph,
  Gul, and Ba (2020) by column swaps that reject duplicate rows, and runs
  Stage 2 L-BFGS-B refinement on continuous columns only (skipped when there
  are no continuous columns).
