# Changelog

All notable changes to this project are documented in this file. The project
uses Semantic Versioning, including during the pre-1.0 period.

## [Unreleased]

## [0.5.0] - 2026-12-20

Continuous parameters now support a log scale, quality can be evaluated inside
a constrained region or over reference points, and constrained sampling adds
linear equalities and hit-and-run sampling for narrow regions. `select` now
defaults to `"maxpro"` (and the GUI's Constraints & Select and Add points tabs
start with `maxpro`), so calls without an explicit criterion may return
different points. Fixed-seed `feasible_candidates` pools change when linear
inequalities narrow the search range. Saved design and space JSON files use
schema version 2, which optiseed 0.2.0 and earlier cannot read, while older
files still load. Fixed-seed points of `sample` and `augment` are unchanged.

### Added

- Write affine numeric equalities such as `a + b + c == 1` on separate
  constraint lines. The predicate allows a residual of 1e-6 times the
  largest column range weighted by its absolute coefficient sum before
  cancellation, or roundoff only without continuous columns. Continuous
  equalities require linear-scale continuous spaces and use hit-and-run
  directly with a narrower 1e-9 band. Evaluate them with
  `reference_points`. Integer and discrete equalities support
  rejection and constrained evaluation. Equality support does not itself
  change fixed-seed pools for other constraints.
  GUI: the Constraints & Select tab explains these equalities in its help.
  Docs: document numeric linear equalities, tolerances, sampling rules, and
  evaluation with `reference_points` in English and Japanese.
- `evaluate` and `evaluate_points` accept `constraint` to measure coverage
  within a feasible region and report the number of infeasible rows and the
  feasible fraction. Pass `reference_points` for exact coverage of a finite
  set. Both options leave centered discrepancy undefined.
- `QualityReport.numeric_min_distance` measures spacing across numeric
  columns when a design also has categorical or boolean columns. Fixed-seed
  sampling outputs are unchanged.
- GUI: the Constraints & Select tab measures quality inside the constraints
  for a generated pool and over the uploaded candidates, and shows how many
  evaluated points violate the constraints. Mixed spaces show and compare
  `numeric_min_distance`.
- Manual documentation (English and Japanese) for evaluating points under
  constraints or over reference points, `numeric_min_distance`, and the updated
  GUI quality reports.
- `feasible_candidates` supports hit-and-run on linear-scale continuous spaces
  for linear inequalities. Relative to the tightened rejection sampler below,
  fixed-seed pools are unchanged whenever rejection collects enough points.
  For inequalities, `auto` switches to hit-and-run only after rejection exhausts its
  budget. Each phase may test up to `max_candidates` points. The result records
  the samplers used and counts all tested candidates across phases.
  Hit-and-run rescales the region using a log barrier and starts chains
  at distinct interior points to improve mixing in thin or tilted regions.
  Hit-and-run preserves folded constants and drops unreliable cancelled
  coefficients from walk rows. All returned candidates pass the original
  constraint predicate.
- GUI: the Constraints & Select tab offers the sampling method under
  **Search limit** (automatic by default) and names the method that produced
  the pool.
- Manual (English and Japanese): document the `sampler` option (`auto`,
  `rejection`, `hit-and-run`) and the GUI **Sampling method** controls.
- `Continuous("Re", 1e4, 1e8, scale="log")` gives each decade equal weight
  in sampling, selection, augmentation, and quality metrics. Constraints
  and saved points use the original units. Log columns skip linear
  normalization to avoid spurious underflow across wide ranges.
  Adding log support preserves fixed-seed outputs for spaces without log
  parameters.
- GUI: the parameter table has a `continuous-log` kind for such parameters,
  and the charts draw them on log axes with bins of equal width in log.
- Docs: document log-scale continuous parameters, the GUI `continuous-log` kind
  and log axes, and JSON file compatibility in English and Japanese.

### Changed

- Manual (English and Japanese): deduplicate user-guide explanations
  (reproducibility, sampling-method rules, mixed-space limits, and Sobol'
  extension), balance parameter-kind descriptions, align diagrams with the
  glossary, and rename the augment page and GUI link to "Adding points"
  (点の追加).
- Constraint error messages say what to write instead, such as `==` for `=`,
  `**` for `^`, or a quoted label for a categorical parameter. Python-internal
  terms no longer appear. The accepted grammar is unchanged.
- `select` uses the `"maxpro"` criterion by default: `SelectConfig()` is now
  `SelectConfig(criterion="maxpro")`. Calls that omit `config` (or pass
  `SelectConfig()`) may return different points. Pass
  `SelectConfig(criterion="maximin")` to keep the previous ones. MaxPro tends
  to keep points apart in every subset of parameters and to place fewer of
  them near the boundary, usually at the cost of a smaller minimum distance in
  the full space.
  Results for an explicit criterion, `sample`, and `augment` are unchanged.
- GUI: the **Constraints & Select** tab starts with the `maxpro` criterion and
  the **Add points** tab with the `maxpro` method, instead of `maximin` and
  `gfp`. The English and Japanese manuals describe the new defaults and when
  to choose `maximin`.
- `save_design` and `save_space` (and the GUI downloads) write schema version 2
  for every space. Linear continuous-only spaces used schema version 1 for
  designs and an unversioned `bounds`/`names` object for spaces; both still
  load, and saving them again writes version 2. optiseed 0.2.0 and earlier
  cannot read the new files. `Design.to_dict()` returns the same layout, so
  read `data["space"]["parameters"]` instead of `data["space"]["bounds"]`.
  CSV files and fixed-seed points are unchanged.
- `feasible_candidates` uses linear inequalities in parsed constraints to
  narrow continuous sampling bounds before filtering Sobol' points.
  The solver uses linear coordinates. Tightened bounds are mapped to each axis's
  sampling scale, preserving equal weight per decade on log axes. Small
  regions can now fit within the evaluation budget. `feasible_fraction`
  reports acceptance among the candidates actually tested in that box.
  Fixed-seed pools change when linear constraints tighten the box. They
  stay unchanged for callables, expressions without usable linear rows,
  unchanged bounds, and fully finite spaces. If any linear solve fails,
  sampling uses the full bounds. If the solver reports infeasibility and
  sampling exhausts the budget without accepting any candidate, the error
  includes a hint about the linear constraints.
- The English and Japanese manuals document automatic search-range narrowing
  for linear inequalities, the meaning of `feasible_fraction`, and the
  fallback to full bounds when a linear solve fails.
- Errors from `feasible_candidates` name the parameters that rule out a linear
  equality or hit-and-run, and lead with linear constraints that appear to have
  no solution instead of advising a larger budget.
  GUI: when the search limit is used up, the Constraints & Select tab names the
  settings to change in the page's language. The message changes do not affect
  generated pools.

### Fixed

- GUI: the warning before a slow MaxPro run also works for mixed spaces, whose
  runtime was estimated 2 to 10 times too low, so that runs of up to about 30
  seconds showed no warning. It no longer suggests turning off `continuous`
  when the space has no continuous parameter, and the **Add points** tab shows
  it only once there are existing points. Estimates for all-continuous spaces
  and all generated points are unchanged.
- GUI: histograms, the strata table, and the comparison panels count a point
  that lies exactly on a bin edge in the bin above it for linear continuous
  columns with bounds that are not round numbers (such as `[-3.3, 7.9]`),
  and for integer and discrete levels on an edge. The shown edges of integer
  and discrete columns are exact (`-6`, not `-6.000000000000001`). A point
  on a linear edge counts in the bin above whether it holds the typed value
  (`0.6`) or the generated one (`0.6000000000000001`), and the edge shows the
  shorter decimal. Generated points are unchanged.

## [0.4.1] - 2026-12-17

The manual reads more like a reference again: each technical term is
explained once instead of on every page, and the GUI page follows the
workflow pages its tabs are built on. `optiseed-gui --help` and the last
hard-coded GUI labels follow the chosen language. The Python API, file
formats, and fixed-seed points are unchanged.

### Changed

- `optiseed-gui --help` describes its options in Japanese when `--lang ja`,
  `OPTISEED_GUI_LANGUAGE=ja`, or a Japanese terminal locale (`LC_ALL`,
  `LC_MESSAGES`, or `LANG` starting with `ja`) chooses it. The help of
  `streamlit run` that follows stays in English.
- The GUI's **Compare methods** tab labels its plot axis selectors "x axis" and
  "y axis" (x 軸 / y 軸 in Japanese), and the manual link to the GUI page is
  named "GUI" in both languages.
- The manual explains each technical term (seed, space-filling, mixed space,
  levels, and the quality metrics) once instead of on every page, has a
  shorter front page, and places the GUI page after the workflow pages its
  tabs follow (choosing a method, adding points, selecting candidates, and
  constraints). The GUI page is titled "GUI" in both languages.

## [0.4.0] - 2026-12-16

The GUI and the manual use plainer wording for readers who are not
specialists in design of experiments, and mixed spaces keep their numeric
columns better spread. Fixed-seed points of `"gfp"`, `"best-candidate"` and
`select` with `"maximin"` change in spaces that mix numeric with categorical
or boolean columns; all other spaces keep their fixed-seed points. The Python
API and file formats are unchanged.

### Changed

- In spaces with both numeric and categorical or boolean columns, `"gfp"`,
  `"best-candidate"`, and `select` with `"maximin"` now avoid placing points
  with different levels at nearly the same numeric values when the numeric
  columns have room. Each candidate is scored by the smaller of its nearest
  mixed distance and κ times its nearest distance over the numeric columns,
  with κ = 1.5 · min(T, n)^(1/p) for T level combinations, p numeric columns,
  and n points (as in optimal sliced Latin hypercube designs). Across the 2 to
  5 numeric dimensions studied, the smallest numeric gap increases by a factor
  of 1.5 to 7 on average, while `min_distance` drops by up to 13% and
  `covering_radius` increases by up to 9%. Fixed-seed points for these methods
  change in such spaces, as do `select` results with `"maxpro"` when a step
  falls back to maximin because every candidate has an infinite score.
  Continuous-only spaces, as well as spaces with only numeric or only nominal
  columns, keep their fixed-seed points.
- GUI labels use plainer wording in English and Japanese. The tabs are
  "Add points" (was "Augment") and "Constraints & Select" (was "Select");
  their buttons are now "Add" and "Select", respectively. The sidebar is
  "Shared settings" with a "Parameters" table (were "Settings" and
  "Bounds"), method settings are "Method options" (was "Config"), and the
  seed line reads "Seed used" (was "Effective seed"). Design JSON downloads
  and uploads are called "Result (JSON)". Chart coordinates are "Original"
  and "0–1 normalized" (were "Real" and "Unit cube"), strata coverage is
  "interval coverage", "mean rank" is "average rank", and the constraint
  budget is "Search limit" with "Maximum points to test". The Japanese labels
  follow the new glossary (for example 点の追加, 制約・候補から選択, 共通設定 and
  使用したシード), and the long help texts are shorter. Downloaded file names
  and their column names are unchanged.
- The manual (English and Japanese) is reorganized for first-time users: new
  "Overview" and "FAQ and troubleshooting" pages, a GUI quick start in
  "Getting started", a rule of thumb for the number of points, selection
  before constraints ("Generating points under constraints"), a GUI page
  that follows the workflow, and plainer method, metric, reproducibility and
  optimizer pages. Implementation details moved to the developer notes, and
  `devdocs/i18n-glossary.md` defines the terms of both languages.

## [0.3.0] - 2026-12-16

Parameters can be integer, discrete, categorical or boolean as well as
continuous, in the Python API, the GUI and the saved files. Continuous-only
spaces keep their fixed-seed points and file formats; mixed spaces use schema
v2 space and design JSON.

### Added

- Define columns with `Continuous`, `Integer`, `Discrete`, `Categorical` and
  `Boolean` using `Space.from_parameters`. Mixed spaces support records, unit
  cube conversion, typed CSV and schema v2 space and design JSON.
- Sample, augment, select and evaluate mixed spaces in the Python API.
  Constraints accept categorical labels and boolean logic. New mixed rows
  are distinct and finite products have a capacity limit.
- Use integer, discrete, categorical and boolean parameters in the GUI. The
  sidebar table has `kind` and `levels` columns: integer bounds, or levels
  as comma-separated values such as `0, 1, 3` or `"a, b", c` (quote a label
  that contains a comma or `"`, or has leading or trailing spaces, and double
  each `"` inside it). Mixed space, design,
  points and candidate files can be uploaded. Tables, existing-point editors
  and downloads show labels and truth values instead of codes.
  Categorical and boolean dimensions appear as frequency bars and level axes
  in declaration order. Metrics that a mixed space cannot have (the centered
  discrepancy, and distance metrics with too few dimensions or points) are
  shown as "not applicable" with the reason. Changing a kind or the order of
  levels makes results, including a generated design, and cached
  comparisons stale, also while a table that declares a non-continuous kind
  is invalid. Continuous GUI results and downloads are unchanged.
- Manual documentation (English and Japanese) for integer, discrete,
  categorical, and boolean parameters: a new "Parameter types" page
  (`docs/parameter-types.rst`) and updates to method selection, quality
  metrics, constraints, reproducibility, optimizer recipes, and the GUI guide.
- Download the sidebar's space as `space.json` from the GUI ("Download space
  (JSON)" under "Fill, load or save the table"). The file is written by
  `save_space` (schema v2 for mixed spaces; continuous file formats are unchanged)
  and loads back through the same expander or `load_space`. The button is
  disabled while the table is invalid, and a caption under the table says
  why.
- The GUI warns, with row numbers, when a name in the bounds table is a
  number or `name`, the usual trace of a paste that started in the wrong
  column, had too few columns or included a header row. The table help
  describes the paste format: five tab-separated columns (`name`, `kind`,
  `lower`, `upper`, `levels`) without a header row, starting at the first
  name cell, with `kind` one of the five kinds and numbers in ASCII digits.

### Changed

- The English and Japanese "Choosing a method" flowcharts now give `select`
  its own `"maximin"` and `"maxpro"` leaves and no longer route integer
  factors to `select`: typed parameters belong in the `Space`, where `sample`
  and `augment` handle them directly. The method guide and "Selecting from
  candidates" page also clarify when `select` is not needed and that its
  `"maxpro"` criterion is greedy only.
- When the GUI's Select tab generates a candidate pool without constraints, it
  now displays a hint suggesting the Generate tab (or the Augment tab when
  existing points are provided), which is not limited to a finite pool.
- Capacity errors for finite discrete spaces now state the number of combinations.
- GitHub Releases now use the corresponding version's changelog section as
  release notes.
- `QualityReport.centered_discrepancy` now has type `float | None`. It is
  `None` for mixed spaces. Continuous fixed-seed points and file formats are unchanged.
- Record value annotations widen from `float` to `float | int | str | bool`.
  Integer, categorical and boolean columns return integers, labels and truth
  values. Continuous-only outputs and file formats are unchanged.
- While the bounds are invalid, the GUI's Generate tab says "Fix the bounds
  in the sidebar first." instead of asking to press Generate. A failed
  Generate shows its error instead, and a design generated from a
  continuous-only table stays visible while continuous bounds are edited, as
  before.

### Removed

- The GUI's Text bounds mode (`lower, upper` or `name, lower, upper` lines,
  continuous only) and its Table/Text switch. Paste tab-separated rows into
  the bounds table instead, which supports every kind, or load a space JSON
  file. Generated points for the same bounds are unchanged.

## [0.2.0] - 2026-12-15

The command line tool is removed in favor of the Python API and the GUI, and
designs are easier to pass to optimization libraries.

### Added

- Convert points to named parameter dictionaries with `Space.to_records`,
  `Design.to_records` and `Selection.to_records`. Use `Space.from_records` to
  bring evaluated points back into `augment` or `select`.
- Manual page "Using designs with optimizers" (`docs/optimizers.rst`, English
  and Japanese) with recipes for Optuna, BoTorch/GPyTorch, CMA-ES (`cma`),
  pymoo, and `scipy.optimize`.

### Removed

- The `optiseed` command line tool. Use the Python API (`optiseed.sample`,
  `augment`, `select`, `evaluate`, `save_*`/`load_*`) or the GUI
  (`optiseed-gui`) instead.

### Fixed

- `Space` rejects dimension names that a spreadsheet could read as a formula
  in a CSV header: names starting with a tab or a carriage return, and names
  in which the whole name or any part after a `;`, a tab or a line break
  starts with `=`, `+`, `-` or `@` after optional whitespace and double
  quotes (spreadsheets may import CSV files with other separators). Existing
  space and design JSON files with such names no longer load. Rename the
  affected dimensions before loading them.

## [0.1.0] - 2026-12-14

First release.

### Added

- Library API in `optiseed.api`, re-exported from `optiseed`. `Space` holds
  the bounds and optional dimension names of a box-shaped search space.
- `sample` generates a `Design` with one of five methods, each configured by a
  frozen dataclass: `sobol` (`SobolConfig`, scrambled Sobol' sequence), `lhs`
  (`LHSConfig`, Latin hypercube with optional `random-cd` optimization), `gfp`
  (`GFPConfig`, greedy farthest point), `best-candidate`
  (`BestCandidateConfig`, Mitchell's best candidate) and `maxpro`
  (`MaxProConfig`, maximum projection design with optional continuous
  refinement). `list_methods` and `make_config` list the methods and build
  configs by name.
- `augment` adds space-filling points to an existing point set with `gfp`,
  `best-candidate` or `maxpro`, keeping the existing points unchanged and
  first (`Design.n_existing`). `list_augment_methods` lists these methods.
- `select` chooses space-filling points from a user-supplied candidate set,
  optionally taking existing points into account, with the `maximin` or
  `maxpro` criterion (`SelectConfig`). It is deterministic and returns a
  `Selection` with the selected candidate indices.
- Constrained designs: `parse_constraint` reads conditions in real
  coordinates (arithmetic, comparisons, `and`/`or`/`not`, common math
  functions; no Python code is executed), and `feasible_candidates`
  (`FeasibleConfig`) generates a pool of feasible candidates for `select`.
  A callable that maps an `(n_points, n_dim)` array to a boolean array of
  shape `(n_points,)` can be used as a constraint too.
- Quality metrics: `evaluate` and `evaluate_points` return a `QualityReport`
  with centered L2 discrepancy, minimum distance, estimated covering radius,
  minimum 2D projection distance and the MaxPro criterion.
- File I/O: `save_design` / `load_design` (design JSON, schema version 1,
  bit-exact round trip), `save_points` / `load_points` (points CSV) and
  `save_space` / `load_space` (space JSON).
- Reproducibility: every randomized call takes a seed with
  `0 <= seed < 2**63`. Without one, an effective seed is drawn and recorded
  on the result. All randomness of a call comes from one PCG64 generator, and
  each design records the optiseed, NumPy and SciPy versions.
- `optiseed` command line tool with the `sample`, `augment`, `select`,
  `evaluate` and `methods` subcommands: `sample` and `augment` write design
  JSON or points CSV, `select` writes the selected points as CSV (and their
  indices with `--indices-out`), and `evaluate` and `methods` print their
  results.
- Optional Streamlit GUI (`optiseed-gui`, installed with `optiseed[gui]`):
  - a sidebar with a bounds table (or text), space and design JSON upload,
    and the seed;
  - **Generate**: sample a design and inspect it in a scatter-plot matrix
    with histograms (in real or unit-cube coordinates), a strata table, a
    nearest-neighbour distance histogram and the quality report;
  - **Compare methods**: sample several methods with one shared seed and
    optional repeats, showing the mean and standard deviation of each metric,
    the Pareto front and the mean rank for a chosen focus, and side-by-side
    plots;
  - **Augment**: add points to existing points typed in or loaded from a
    points CSV or design JSON;
  - **Select**: select points from uploaded candidates (points CSV or design
    JSON) or from a pool generated in the space, optionally restricted by
    constraints typed in the page;
  - a runtime warning when MaxPro is expected to take long;
  - CSV, JSON and ZIP downloads of the results;
  - English and Japanese pages (`?lang=`, `optiseed-gui --lang` or the
    browser's language), with links to the bundled manual.
- Sphinx manual in English and Japanese (the API reference stays English):
  getting started, a page and diagrams for each method and the quality
  metrics, "Choosing a method", augmentation, selection, constrained designs,
  reproducibility, the CLI, the GUI and the API reference. Wheels bundle the
  rendered manual, and `optiseed-gui` serves it locally.
- Distribution: wheel and sdist attached to GitHub Releases. Requires Python
  3.12 or newer; the only runtime dependencies are NumPy and SciPy. The `gui`
  extra adds Streamlit (`>=1.56,<2`).
