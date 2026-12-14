# Changelog

All notable changes to this project are documented in this file. The project
uses Semantic Versioning, including during the pre-1.0 period.

## [Unreleased]

### Added

- GUI: English and Japanese. A **Language / 言語** selector at the top of
  the sidebar switches the page between English and 日本語 without
  changing any input (including unsaved bounds-table edits) or result
  (the page then shows the first tab), and records the choice in the URL
  (`?lang=en` or `?lang=ja`) so a reload keeps it and the browser's Back
  and Forward buttons follow it. Without a selection the
  page follows `?lang=`, then `optiseed-gui --lang en|ja` (or the
  `OPTISEED_GUI_LANGUAGE` environment variable), then the browser's
  language; invalid values are ignored. The whole page is translated: the
  sidebar and all four tabs, including help texts, messages, chart axis
  titles, legend and tooltip role labels, the display headers of the
  quality, comparison and strata tables, the MaxPro runtime warning and the
  manual links, which open the Japanese manual (`ja/` of the served
  manual; the API reference stays English). Method, metric and dimension
  names, the `index` and `role` columns, downloaded CSV/JSON/ZIP files and
  library error messages stay in English, and the English page is
  unchanged. Option widgets (bounds mode, plot coordinates, candidate
  source, comparison focus) now hold language-independent ids. No sampled
  or selected point changes.

- GUI **Select** tab: constrained regions. **Candidates** is now **Generate
  in the space** (the default) or **Upload CSV**. An optional
  **Constraints** text area takes conditions in the syntax of
  `api.parse_constraint` (one per line, all must hold), parsed as you type;
  an invalid expression is shown with its line and column and disables
  **Select**. **Generate in the space** builds a pool of **Candidates per
  selected point** (default 10) × the number of points to select with
  `api.feasible_candidates` and the sidebar seed (the effective seed is
  shown; **Generation budget** sets `max_candidates`), shows the feasible
  count, evaluated count and feasible fraction (also without constraints),
  and offers **Download
  candidate pool (CSV)**; the selected indices are rows of that pool. With
  a seed, the pool is reused while its inputs are unchanged. **Upload CSV**
  with constraints selects only from the candidates that satisfy them, says
  how many passed, and keeps the selected indices as rows of the uploaded
  file. Any edit of the constraints text (even a comment) or of the
  uploaded candidate values (even in a filtered-out row) hides the previous
  result, and switching to **Generate in the space** drops the uploaded file. Together
  with existing points this builds initial designs inside a
  constrained region and adds points to existing ones there. The
  **Generate** and **Augment** tabs point to it for constrained regions.
  Sampled points of the library do not change.
- GUI **Compare methods** tab: **Repeats** (1 to 10, default 1) samples every
  method with several seeds and shows the mean ± sample standard deviation
  of each metric (and the mean time). Repeat 1 uses the effective seed; the
  seeds of the other repeats are derived from it with
  `numpy.random.SeedSequence(seed).generate_state` (shifted into
  `0 <= seed < 2**63`) and shared by every method. An overall assessment on
  a chosen **Focus** (All metrics, Coverage, Projection, Uniformity) marks
  the Pareto front of the mean metrics and shows each method's mean rank
  (ties share their average rank), leaving out metrics undefined for any
  compared method; it is relative to the compared methods only. Ties are
  grouped once per metric (neighbouring values within a relative tolerance
  of 1e-12), so the Pareto front is never empty. Infinite metrics (such as
  `maxpro_criterion` of points sharing a coordinate) are kept: their mean is
  that infinity, without a standard deviation, and ranks as the worst value
  of a lower-is-better metric.
  `metrics.csv` now has one row per method and repeat with a new `repeat`
  column, and NaN is written as an empty cell; the new `summary.csv` (also
  in the ZIP) has the means, standard deviations, mean rank, Pareto flag and
  focus. Changing the focus re-serializes only `summary.csv`. Designs, points downloads
  and charts are those of repeat 1. The result cache now keeps 60 method
  results, and a failed **Compare** also drops the previous downloads from
  the session. Sampled points do not change: Repeats = 1 reproduces the
  previous results.
- GUI: a warning above the run button of the **Generate**, **Compare
  methods** and **Augment** tabs when MaxPro is selected and its rough
  runtime estimate (`optiseed.gui.runtime`, calibrated on one machine and
  only accurate within a factor of about two to three; multiplied by
  **Repeats** in the Compare methods tab) exceeds 5 s. It gives
  the estimated time and suggests turning off `continuous` or reducing the
  number of points. Sampled points do not change.
- Generate feasible candidate pools for initial designs and augmentation
  with `api.feasible_candidates` and `api.select`. Use a vectorized callable
  or parse constraints in real coordinates with `api.parse_constraint` to
  filter a supplied candidate set.
- GUI **Compare methods** tab: CSV and ZIP downloads. Each method also has a
  points CSV (`points-<method>.csv`, the same format as the **Generate** tab
  and `api.save_points`); **Metrics (CSV)** downloads the comparison table
  with raw, round-trippable numbers (columns `method`, `n_samples`, `seed`,
  every quality metric under its plain name, and `time_s`; undefined metrics
  are empty cells); **All (ZIP)** bundles `metrics.csv` with the design JSON
  and points CSV of every method, with fixed member metadata so the archive
  is byte-for-byte deterministic. Sampled points do not change.
- GUI **Select** tab: chooses points from an uploaded candidate set (points
  CSV or design JSON) with `api.select`, using the sidebar's bounds, its own
  number of points to select and criterion (`maximin` or `maxpro`), and
  optional existing points (the existing-points input of the **Augment** tab,
  now a shared component with separate points per tab). Shows the selected
  points with their candidate indices in selection order, charts of the
  existing and selected points with the unselected candidates drawn faintly
  behind the scatter plots, and the quality report of the existing and
  selected points, and downloads the selected points and indices as the
  same CSV files as `optiseed select --out/--indices-out` (and, with existing
  points, all points). Results are hidden when the inputs change or
  **Select** fails. An existing-points upload that cannot be read, or a
  design JSON whose space differs from the sidebar space, blocks **Select**
  and **Augment** (and hides their results) until it is replaced, removed,
  its space is loaded, or it is dismissed with **Keep the current table**. Subsampled scatter
  plots draw selected or new points first, and the unselected candidates only
  use what the foreground points leave. The **Select** tab links the
  manual's select page. Sampled and selected points do not change.
- GUI **Augment** tab: adds new points to existing ones with `api.augment`
  (`gfp`, `best-candidate` or `maxpro`), using the sidebar's bounds and seed
  and its own number of new points. Existing points are typed into a table
  or loaded from a points CSV or a design JSON (a design with another space
  offers to load its space into the sidebar). Shows the combined design with
  existing and new points coloured by role (stacked histograms, per-role
  strata counts), the effective seed and the quality report, and downloads
  the design JSON, all points, or the new points only. Results are hidden
  when the inputs change or **Augment** fails. Sampled points for a fixed
  seed do not change.
- GUI **Compare methods** tab: samples the selected methods (each with its own
  config) with the sidebar's number of points, space and one shared seed (a
  blank seed is drawn once by the library and reused), and shows a table of
  every quality metric with its better direction and the best value marked,
  the sampling time, side-by-side scatter plots (or histograms on one shared
  count axis) of a chosen pair of dimensions, and per-method design JSON
  downloads. Results are cached in the session by their full inputs, and are
  hidden when the inputs change or a comparison fails. The main area is now split into
  **Generate** and **Compare methods** tabs; the method, its config and the
  **Generate** button moved from the sidebar into the **Generate** tab.
  The **Generate** tab computes the quality report once per design. Sampled
  points for a fixed seed do not change.
- Wheels bundle the rendered HTML manual (`optiseed/_docs`, built by the
  Hatchling hook `hatch_build.py`). `optiseed-gui` serves it on `127.0.0.1`
  while the app runs (or `OPTISEED_DOCS_DIR`, or a checkout's
  `docs/_build/html`), and the GUI links the manual's home page and the
  selected method's page; the links open the manual in a new browser tab.

- Public API in `optiseed.api` (re-exported from `optiseed`): `sample`,
  `evaluate`, `evaluate_points`, `list_methods`, `make_config`, and JSON/CSV
  file functions `save_design`, `load_design`, `save_points`, `load_points`.
- `optiseed` command with `sample`, `evaluate` and `methods` subcommands.
- Optional Streamlit GUI (`optiseed-gui`, installed with `optiseed[gui]`,
  which requires Streamlit `>=1.56,<2`) to generate a design, inspect its
  points and quality metrics, and download the design JSON and points CSV.
- `api.save_space` and `api.load_space` write and read a space as a JSON
  object with `"bounds"` and `"names"` (the format of the CLI's `--space`
  option, which now uses `load_space`).
- GUI bounds editor: a table of `name`, `lower` and `upper` (the default),
  with the previous text format as an alternative mode, a quick fill of equal
  bounds for a given number of dimensions, and loading the space from an
  uploaded space or design JSON file.
- Sphinx manual: getting started, one page per method and for the quality
  metrics with references, reproducibility guarantees, CLI and GUI usage, and
  the API reference. Every function and class of `optiseed.api` has a doctest
  example, run by `sphinx-build -b doctest`.

- `covering_radius` quality metric (fill distance, Johnson, Moore &
  Ylvisaker, 1990) in `QualityReport`, the `optiseed evaluate` output and the
  GUI report: a deterministic lower-bound estimate of the largest distance
  from a point of the unit cube to its nearest design point, computed on a
  fixed probe set (a scrambled Sobol' sequence with a fixed scrambling seed
  that no optiseed seed reproduces, plus cube corners up to ten dimensions).
- GUI distribution charts: a scatter-plot matrix of up to six selected
  dimensions with per-dimension histograms on the diagonal, binned exactly in
  Python (about √n equal-width bins, moved to a divisor of the number of
  points when one lies within a factor of 1.5 so that a Latin hypercube
  shows equal bars, each bin at least four pixels wide, plus a table of
  strata occupancy), a switch between real and unit-cube coordinates, a
  scatter display budget of about 30,000 marks (a fixed pseudorandom subset
  per role, with a "showing m of n points" caption), and a histogram of exact
  nearest-neighbour distances (k-d tree). They replace the scatter plot of
  two selectable dimensions.

- `select` (in `optiseed.api` and `optiseed`) chooses `n_samples`
  space-filling points from a user-supplied candidate set (feasible points
  of a constrained domain, a grid, a pool of experiments), optionally taking
  `existing` points into account, and returns a `Selection` (candidate
  indices in selection order, points, space, config, `n_existing`).
  `SelectConfig(criterion=...)` chooses `"maximin"` (farthest-first) or
  `"maxpro"` (greedy MaxPro, with the discrete-factor terms of Joseph, Gul &
  Ba, 2020, for dimensions whose values repeat). Selection is deterministic:
  the first point is the candidate nearest to the centre, ties (up to a
  relative 1e-9) go to the smallest index, and duplicates or candidates equal
  to an existing point are never selected. Also the `optiseed select`
  subcommand (`--out` points CSV, optional `--indices-out` with the 0-based
  candidate rows) and the "Selecting points from a candidate set" manual
  page. `--out` and `--indices-out` must be different files. `sample` and
  `augment` results are unchanged.
- `augment` (in `optiseed.api` and `optiseed`) adds `n_new` space-filling
  points to an arbitrary existing point set with `gfp`, `best-candidate` or
  `maxpro`, keeping the existing points unchanged and first. `sobol` and
  `lhs` are rejected with an explanation; a Sobol' design from optiseed is
  extended by resampling with the same seed. Also `list_augment_methods`,
  the `optiseed augment` subcommand, and the "Adding points to an existing
  set" manual page. New points never coincide with an existing point or
  with each other (MaxPro: never share a coordinate with one) in the
  returned coordinates, also when the seed is reused or the unit-cube
  mapping rounds, and the result does not depend on the memory layout of
  the existing points.
- `Design.n_existing` records how many leading points were given to
  `augment` (0 for `sample`).

### Changed

- GFP sampling and augmentation and maximin selection now reuse a distance
  buffer to speed up farthest-first traversal. In eight or more dimensions,
  rounding differences in squared distances can change the order of nearly
  tied candidates, even with the same seed.
- Quality evaluation uses bounded distance blocks or nearest-neighbour
  searches for large designs, accelerates covering radius estimation in
  higher dimensions and avoids repeated validation of normalized points.
  Sampled points are unchanged. Distances can differ by rounding error.
- Best Candidate uses a KDTree to speed up sampling and augmentation in
  up to five dimensions once at least 512 points have been placed.
- MaxPro augmentation selects its initial points faster and the GUI estimates
  this stage using new timings. Scores switch to log space on underflow or
  overflow. Rounding near ties can change the points for a fixed seed.
- MaxPro sampling and augmentation now cache inverse pair products during
  annealing when numerically safe and within a 64 MiB cache budget. The GUI
  runtime estimate reflects the faster swaps. Rounding can change which
  swaps are accepted and thus the points generated for a fixed seed.
- GUI charts: clearer markers for existing points and candidates. Existing
  points (**Augment**, **Select**) are now blue (`#1f6fd1`) and drawn as
  opaque hollow squares (1.3 times the area of an unconstrained marker) in
  the scatter plots, instead of grey circles, so that they stay distinct from
  the filled red circles in grayscale and when markers are small;
  the unselected candidates of **Select** are small, faint grey dots instead
  of faint blue circles; new and selected points stay red circles, now at
  least 16 square pixels and 0.7 opacity so that they remain visible among
  hundreds of points. The
  scatter plots show one legend for colour, shape and fill, still only when
  more than one role is present, and the histogram bars of existing points
  are blue. The scatter markers of **Generate** and **Compare methods** are
  unchanged, and no sampled or selected point changes.
- MaxPro's default swap budget scales with the number of points being placed
  and the number of dimensions. Fixed-seed points can change when the automatic
  budget differs from 1000. Pass `swap_iterations=1000` for the previous
  behaviour. Loading a design JSON with `swap_iterations: null` resolves it
  to the effective integer budget.
- Faster MaxPro sampling and augmentation. Annealing reuses log differences,
  and continuous refinement computes the objective and gradient together in
  bounded blocks. With continuous refinement enabled, small rounding
  differences can change the generated points for a fixed seed. Individual
  coordinates can move farther when the optimizer follows a different path.
- `api.save_design` and `api.save_space` write `\n` line endings on every
  platform (previously the platform's line ending), so a design or space file
  has the same bytes on Windows as elsewhere. Reading is unchanged.
- MaxPro sampling and augmentation now update only the affected pairs during
  annealing. This reduces memory use and speeds up large designs; designs
  with about as many dimensions as points or more can anneal somewhat more
  slowly. Different floating-point summation can change acceptance decisions
  and the points returned for a fixed seed.

- Design JSON schema version 2 adds the `n_existing` key; version 1 files are
  still read (with `n_existing = 0`).
- The CLI's `--space` file is read by `api.load_space`. Its errors name the
  file by its path (for example `invalid JSON in '<path>'` or
  `invalid space in '<path>'`, previously `--space file '<path>'`),
  `NaN`/`Infinity` literals in the JSON are now rejected (duplicate keys were
  already rejected), a JSON nesting too deep to parse is reported as invalid
  JSON instead of a `RecursionError`, and a file that is not UTF-8 gives `expected UTF-8 text in '<path>'` instead of a
  raw codec error. Design files read by `api.load_design` report non-UTF-8
  content the same way.
- `Space` rejects names that cannot be encoded as UTF-8 (such as unpaired
  surrogates); such names broke UTF-8 output such as the points CSV and the
  GUI table.
- Reboot the project: remove the previous prototype and start a numpy/scipy
  only package with locked tooling, CI, and release workflows.
- README describes the final API, CLI, GUI, methods and metrics; its examples
  are executed by the test suite.
- Installation instructions in the README and the manual use the wheel
  attached to a GitHub release only; the `pip install ... @ git+https://...`
  examples and the repository link in the manual's header are removed.

### Removed

- GUI: the **Show documentation** toggle and the manual embedded in the page
  (with its topic selection). The sidebar's **Manual** link and the tabs'
  **About** links already open the manual in a new browser tab. Without a
  rendered manual, the sidebar now shows a short note with the command that
  builds it. The **Clear candidates** button of the **Select** tab, which
  only appeared after the documentation view emptied the uploader, is
  removed as well; removing the file from the uploader drops the
  candidates. Sampled and selected points do not change.

### Documentation

- Japanese README (`README.ja.md`) with language links between `README.md`
  and `README.ja.md`, Japanese GUI screenshots, and test coverage ensuring its
  code blocks stay identical to `README.md` and free of repository-owner
  mentions. Aligned the Japanese Sphinx manual (`docs/locale/ja/LC_MESSAGES/`)
  with the localized Japanese GUI labels and clarified the Japanese centered
  discrepancy wording on `methods/metrics`. Sampled points do not change.
- GUI screenshots in English and Japanese: the English screenshots in
  `docs/_static/gui/` were retaken (they now show the **Language / 言語**
  selector), and Japanese ones (`generate.ja.png`, `compare.ja.png`,
  `augment.ja.png`, `select.ja.png`), taken with the same inputs, are shown
  by the Japanese manual. `devdocs/capture_gui_screenshots.py` captures both
  languages (or one with `--language`) and takes widget labels from the
  GUI's message catalogs. `scripts/check-translations.py` now rejects a
  catalog that defines the same message twice (as GNU `msgfmt` does), which
  previously let a valid translation hide a later empty one. Sampled points
  do not change.
- Complete Japanese translation of the Sphinx manual: translated all remaining
  non-API pages (`augment`, `constraints`, `select`, `methods/index`,
  `methods/choosing`, `methods/sobol`, `methods/lhs`, `methods/gfp`,
  `methods/best-candidate`, `methods/maxpro`, `methods/metrics`), extended
  `REQUIRED_PAGES` in `scripts/check-translations.py` to enforce all 16
  non-API pages, added localized Japanese SVG diagrams under
  `docs/methods/_diagrams/ja/` (including the `methods/choosing` flowchart,
  extracted to `.. diagram:: choosing-flowchart`), and expanded
  `devdocs/i18n-glossary.md`. Sampled points do not change.
- Japanese documentation infrastructure and initial translations: Sphinx gettext
  i18n (`docs/locale/ja/LC_MESSAGES/*.po`) building English at
  `docs/_build/html/` and Japanese at `docs/_build/html/ja/` (both bundled in
  wheels under `optiseed/_docs/`), a navbar language switcher using relative
  links, a `.. diagram::` Sphinx directive (`docs/_ext/diagram.py`) with
  per-language override and English fallback, `figure_language_filename` for
  localized screenshots, a Japanese terminology glossary
  (`devdocs/i18n-glossary.md`), `scripts/build-docs.sh`, and
  `scripts/check-translations.py` enforced in `scripts/check.sh` and CI.
  Translated `index`, `getting-started`, `gui`, `cli`, and `reproducibility`
  into Japanese; `api` remains in English. Sampled points do not change.
- Conceptual diagrams on all five method pages (`sobol`, `lhs`, `gfp`,
  `best-candidate`, `maxpro`, with two diagrams for MaxPro covering projection
  spread and its two-stage optimization) and for all five quality metrics on
  `methods/metrics`. Each diagram is a responsive inline SVG styled with PyData
  Sphinx Theme variables via `docs/_static/css/diagrams.css`, so it adapts to
  light and dark themes, stacks cleanly on narrow screens, and works offline in
  the bundled HTML manual. Sampled points do not change.
- New manual page "Choosing a method" (`methods/choosing`): a decision
  tree that sends constrained or discrete spaces to `select`, existing
  points to `augment` and everything else to `sample`, and then picks the
  method by what matters most (projections, spacing, uniformity). Narrow
  screens show it as an indented tree. A comparison of the methods'
  strengths, weaknesses and run time with measured quality metrics
  follows. The GUI's manual links include the page. Sampled points do not
  change.
- The manual's GUI page shows a screenshot of each tab (**Generate**,
  **Compare methods**, **Augment**, **Select**), and the README shows the **Generate** and **Select** tabs. The
  screenshots are captured reproducibly with fixed inputs by
  `devdocs/capture_gui_screenshots.py` (see `DEVELOPMENT.md`).

### Fixed

- Manual: the left sidebar now lists the whole manual, grouped under the
  **User guide**, **Methods and metrics**, and **Interfaces and reference**
  captions, on every page and in both languages. It previously showed only
  the pages under the current top-level page, so it was an empty
  "Section Navigation" heading on every page except the sampling-method
  pages and was hidden on the home page. The navbar no longer repeats the
  top-level pages, which overflowed into a "More" menu. Page URLs do not
  change. Sampled points do not change.
- GUI **Compare methods** tab: the side-by-side plots were drawn as an empty
  chart in the browser, because the Vega-Embed bundled with Streamlit does
  not recognize a wrapped Vega-Lite `concat` spec without `$schema` as
  Vega-Lite and drew it with zero size. The chart is now a `vconcat` of rows of
  up to three `hconcat` panels, with the same panels, scales and layout.
  Sampled points do not change.
- Bound memory use when evaluating the MaxPro criterion and its gradient on
  large designs. Pairwise coordinate differences are processed in blocks.
  For large MaxPro designs, changes in floating-point summation order can
  change the optimized points for a fixed seed.
