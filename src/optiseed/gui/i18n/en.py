"""English message catalog of the GUI (the reference catalog).

Keys are stable dotted names; values use :meth:`str.format` placeholders,
with literal braces doubled. :mod:`optiseed.gui.i18n.ja` has the same keys
and placeholders.
"""

from __future__ import annotations

from typing import Final

MESSAGES: Final[dict[str, str]] = {
    # Page and language selector.
    "page.caption": (
        "Generate space-filling initial points for optimization algorithms."
    ),
    "language.label": "Language / 言語",
    # Tabs.
    "tab.generate": "Generate",
    "tab.compare": "Compare methods",
    "tab.augment": "Add points",
    "tab.select": "Constraints & Select",
    # Sidebar.
    "sidebar.header": "Shared settings",
    "sidebar.n_samples": "Number of points",
    "sidebar.seed": "Seed",
    "sidebar.seed.help": (
        "Integer from 0 to 2^63 - 1. Leave blank to pick a fresh seed."
    ),
    "sidebar.bounds": "Parameters",
    "sidebar.bounds.help": (
        "One row per parameter. To paste from a spreadsheet, copy tab-separated "
        "rows with 5 columns (name, kind, lower, upper, levels) and no header "
        "row, and paste them into the first name cell; rows are added as "
        "needed. kind accepts only the six kinds, and lower and upper only "
        "ASCII numbers. You can also load or save a space JSON file below."
    ),
    "sidebar.bounds.name.help": (
        "Optional; give a name on every row or on none. Start a paste here."
    ),
    "sidebar.bounds.kind.help": (
        "continuous, continuous-log and integer use lower and upper; discrete "
        "and categorical use levels; boolean needs only a name. Use "
        "continuous-log for positive values whose range spans several orders "
        "of magnitude (such as 1e-4 to 1e-1): each power of ten then gets "
        "about the same share of points. Switching kind clears unused cells; "
        "invalid pasted values are ignored."
    ),
    "sidebar.bounds.number.help": (
        "ASCII number such as -1.5 or 1e3. Full-width digits and other "
        "non-ASCII values are ignored when pasted."
    ),
    "sidebar.bounds.levels.help": (
        "Comma-separated values: increasing numbers for discrete (0, 1, 3) or "
        "labels for categorical (low, high). Quote labels containing commas, "
        'quotes, or edge spaces, and double each " inside them ("a, b", '
        '"12"" pipe"). JSON arrays are not accepted.'
    ),
    "sidebar.bounds.fill": "Fill, load or save the table",
    "sidebar.bounds.fill.n_dim": "Dimensions",
    "sidebar.bounds.fill.lower": "Lower",
    "sidebar.bounds.fill.upper": "Upper",
    "sidebar.bounds.fill.button": "Fill table",
    "sidebar.bounds.upload": "Load space or result (JSON)",
    "sidebar.bounds.upload.help": (
        "A space JSON file saved by optiseed, a hand-written one such as "
        '{{"bounds": [[0, 1], [-5, 5]], "names": ["a", "b"]}}, or a result '
        "JSON file saved by optiseed."
    ),
    "sidebar.bounds.download": "Download space (JSON)",
    "sidebar.bounds.download.help": (
        "Save the table as a space JSON file (readable by optiseed.load_space "
        "and the uploader above). Available while the table is valid."
    ),
    "sidebar.bounds.invalid": "The table is not a valid space yet: {message}",
    "sidebar.bounds.misaligned": (
        "Row(s) {rows}: the name is a number or 'name', so a paste may be "
        "misaligned. Paste five columns (name, kind, lower, upper, levels) "
        "without a header row, starting at the first name cell."
    ),
    "sidebar.bounds.loaded": "Loaded {n_dim} dimension(s) from {name}.",
    # Shared hints and errors.
    "common.error": "{message}",
    "common.constrained_hint": (
        "Need constraints? Use the Constraints & Select tab to generate "
        "points inside a constrained region."
    ),
    "common.invalid_bounds": "Fix the parameters in the sidebar first.",
    "common.no_candidates": "Upload a candidates file (CSV or result JSON) first.",
    "common.method": "Method",
    "common.config": "Method options",
    "common.effective_seed": "Seed used: `{seed}`",
    "common.config_repr": "Method options: `{config}`",
    "common.quality": "Quality",
    # Method config widgets.
    "config.auto": "Auto",
    "config.auto.help": (
        "Choose swap_iterations automatically from the number of points and dimensions."
    ),
    "config.sobol.scramble.help": (
        "Randomize the Sobol' sequence while keeping its even coverage. "
        "Turn off for the deterministic base sequence."
    ),
    "config.lhs.optimization.help": (
        "Choose 'random-cd' to improve uniformity by swapping coordinates, "
        "or 'None' for a basic Latin hypercube."
    ),
    "config.lhs.scramble.help": (
        "Place each point randomly within its interval. "
        "Turn off to place points at interval centers."
    ),
    "config.gfp.candidate_ratio.help": (
        "Number of random candidates generated per point. "
        "Higher values can increase spacing at higher cost."
    ),
    "config.best-candidate.candidates_per_point.help": (
        "Multiplier for fresh candidates tested per new point. "
        "Higher values can improve spacing but take longer for many points."
    ),
    "config.maxpro.swap_iterations.help": (
        "Number of coordinate-swap steps in stage 1. "
        "Leave Auto checked to scale automatically with problem size."
    ),
    "config.maxpro.continuous.help": (
        "Run continuous L-BFGS-B refinement after stage 1. "
        "Turn off to run faster with many points."
    ),
    "config.maxpro.max_iterations.help": (
        "Maximum number of L-BFGS-B iterations when continuous refinement is enabled."
    ),
    # MaxPro runtime warning.
    "runtime.maxpro_warning": (
        "MaxPro may take {duration} for these settings (rough estimate; varies "
        "by machine). To speed it up, {advice}."
    ),
    "runtime.advice.continuous": "turn off continuous or reduce the number of points",
    "runtime.advice.discrete": "reduce the number of points or the swap iterations",
    "runtime.seconds": "about {n} s",
    "runtime.minutes": "about {n} min",
    # Generate tab.
    "generate.button": "Generate",
    "generate.spinner": "Generating...",
    "generate.empty": "Set the inputs and press Generate.",
    "generate.stale": (
        "The space changed — press Generate to generate points for the current space."
    ),
    "generate.subheader": "{n_samples} points ({method})",
    "generate.download_json": "Download result (JSON)",
    "generate.download_csv": "Download points (CSV)",
    # Distribution plots.
    "plot.distribution": "Distribution",
    "plot.coordinates": "Coordinates",
    "plot.coordinates.real": "Original",
    "plot.coordinates.unit_cube": "0–1 normalized",  # noqa: RUF001
    "plot.dimensions": "Dimensions",
    "plot.bins.one_per_point": (
        "{bins} equal-width bins over the bounds, one per point (a Latin "
        "hypercube has one point per bin)"
    ),
    "plot.bins.strata": (
        "{bins} equal-width bins over the bounds; the table below counts the "
        "{n_samples} equal intervals exactly"
    ),
    "plot.matrix_caption": (
        "Lower triangle: scatter plots of each pair of dimensions. "
        "Diagonal: histograms with {bins}."
    ),
    "plot.shown_points": (
        "Showing {shown} of {total} points in scatter plots for "
        "responsiveness; histograms and metrics use all points."
    ),
    "plot.shown_background": (
        "Showing {shown} of {total} unselected candidates in scatter plots for "
        "responsiveness."
    ),
    "plot.levels_caption": (
        "Categorical and boolean dimensions show their levels in declaration "
        "order; their diagonal cells count the points per level and are not "
        "in the interval coverage table."
    ),
    "plot.strata": "**Interval coverage ({n_samples} equal intervals)**",
    "plot.no_dimensions": "Choose at least one dimension to plot.",
    "plot.nearest_neighbor": "**Nearest-neighbor distances**",
    "plot.nearest_neighbor.caption": (
        "Distance in 0–1 normalized coordinates from each point to its nearest "  # noqa: RUF001
        "neighbor. Values near zero mean clustered points; check "
        "`covering_radius` in the quality report for empty gaps."
    ),
    "plot.nearest_neighbor.caption.mixed": (
        "Distance from each point to its nearest neighbor (numeric differences "
        "scaled to each range, and 1 when a category or boolean differs). "
        "Values near zero mean clustered points; check `covering_radius` for "
        "empty gaps."
    ),
    # Chart axis, legend and tooltip titles.
    "chart.count": "count",
    "chart.points": "points",
    "chart.from": "from",
    "chart.to": "to",
    "chart.role": "role",
    "chart.nearest_neighbor": "nearest-neighbor distance (0–1 normalized)",  # noqa: RUF001
    "chart.nearest_neighbor.mixed": "nearest-neighbor distance (normalized)",
    # Legend and tooltip labels of the point roles (charts.*_ROLE).
    "chart.role.design": "generated",
    "chart.role.existing": "existing",
    "chart.role.new": "new",
    "chart.role.selected": "selected",
    "chart.role.candidate": "candidate",
    # Display column headers of the result tables (not of downloaded files).
    "table.metric": "metric",
    "table.value": "value",
    # Metrics that are not defined for the kinds of a space.
    "metrics.not_applicable": "not applicable",
    "metrics.not_applicable.kinds": (
        "Not applicable: {metrics} is defined only for spaces whose dimensions "
        "are all continuous."
    ),
    "metrics.not_applicable.columns": (
        "Not applicable: {metrics} needs both numeric and categorical or "
        "boolean parameters."
    ),
    "metrics.not_applicable.region": (
        "Not applicable: {metrics} compares the points with the whole search "
        "space, so it is not shown when the quality is measured inside the "
        "constraints or over the candidates."
    ),
    "metrics.not_applicable.dimensions": (
        "Not applicable with fewer than two dimensions: {metrics}."
    ),
    "metrics.not_applicable.samples": (
        "Not applicable with fewer than two points: {metrics}."
    ),
    "table.method": "method",
    "table.mean_rank": "average rank",
    "table.pareto": "Pareto",
    "table.time": "time [s]",
    "table.dimension": "dimension",
    "table.strata": "intervals",
    "table.one_point": "one point",
    "table.empty": "empty",
    "table.several_points": "several points",
    "table.with_role": "with {role}",
    # Manual links.
    "docs.manual": "Manual",
    "docs.not_built": (
        "The manual is not built yet. Build it from the repository root and "
        "restart optiseed-gui:"
    ),
    "docs.about_method": "About {method}",
    "docs.topic.home": "Home",
    "docs.topic.getting_started": "Getting started",
    "docs.topic.gui": "GUI",
    "docs.topic.methods": "Sampling methods",
    "docs.topic.choosing": "Choosing a method",
    "docs.topic.method": "Method: {method}",
    "docs.topic.metrics": "Quality metrics",
    "docs.topic.augment": "Adding points to an existing set",
    "docs.topic.constraints": "Generating points under constraints",
    "docs.topic.select": "Selecting from candidates",
    "docs.topic.reproducibility": "Reproducibility",
    "docs.topic.api": "Python API",
    # Shared result captions.
    "common.scatter_shapes": (
        "In the scatter plots, existing points are hollow squares."
    ),
    "common.load_space": "Load the space of {name} into the sidebar",
    # Existing-points input (Add points and Constraints & Select tabs).
    "points.upload": "Load points (CSV) or result (JSON)",
    "points.upload.help": (
        "A points CSV whose header matches the sidebar parameter names, or a "
        "result JSON saved by optiseed with the same space. Loading replaces "
        "the table below."
    ),
    "points.fix_bounds.pending": (
        "Fix the parameters in the sidebar to read {name} and enter existing points."
    ),
    "points.fix_bounds": (
        "Fix the parameters in the sidebar to enter existing points."
    ),
    "points.mismatch.hint": (
        "The existing points must belong to the space in the sidebar; load the "
        "file's space into the sidebar or edit the parameters there."
    ),
    "points.column_mismatch": (
        "The existing points have {n_columns} column(s), but the space in the "
        "sidebar has {n_dim} dimension(s). Restore the space, or clear the points."
    ),
    "points.clear_all": "Clear existing points",
    "points.clear": "Clear",
    "points.count": "{n} existing point(s).",
    "points.not_loaded": (
        "{name} was not loaded. Upload a corrected file or remove it, or keep "
        "the current table."
    ),
    "points.not_loaded.mismatch": (
        "{name} was not loaded. Load its space, upload another file or remove "
        "it, or keep the current table."
    ),
    "points.keep": "Keep the current table",
    "points.loaded": "Loaded {n} point(s) from {name}.",
    # Compare methods tab.
    "compare.caption": (
        "Generate points with each selected method using the sidebar settings "
        "and compare their quality metrics."
    ),
    "compare.methods": "Methods",
    "compare.config": "Method options: {method}",
    "compare.repeats": "Repeats",
    "compare.repeats.help": (
        "Run each method with this many seeds and average the metrics. "
        "Repeat 1 uses the sidebar seed; later repeats use seeds derived from "
        "it, shared by every method."
    ),
    "compare.button": "Compare",
    "compare.progress": "Generating with {method} ({step} of {count}{repeat})...",
    "compare.progress.repeat": ", repeat {repeat} of {repeats}",
    "compare.spinner": "Comparing methods...",
    "compare.empty": "Choose the methods and press Compare.",
    "compare.stale": (
        "Inputs changed — press Compare to compare the methods with the current inputs."
    ),
    "compare.subheader": "{n_samples} points, {n_methods} method(s){repeats}",
    "compare.subheader.repeats": ", {n_repeats} repeats",
    "compare.seed_drawn": " (drawn and shared by every method)",
    "compare.repeat_seed": "Seed of repeat 2 (derived): {seeds}",
    "compare.repeat_seeds": "Seeds of repeats 2 to {n_repeats} (derived): {seeds}",
    "compare.focus": "Focus",
    "compare.focus.help": (
        "Choose which metrics to rank by. Pareto (✓) marks methods that no "
        "other method matches on every chosen metric while beating on at least "
        "one. Average rank averages each method's rank across those metrics "
        "(1 is best)."
    ),
    "compare.focus.all": "All metrics",
    "compare.focus.coverage": "Coverage",
    "compare.focus.projection": "Projection",
    "compare.focus.uniformity": "Uniformity",
    "compare.legend": (
        "↓ lower is better, ↑ higher is better. {spread}{best} marks the best "
        "value per metric; `None` means undefined. Wall-clock time is for "
        "reference only."
    ),
    "compare.spread": (
        "Values are means over {n_repeats} repeats ± standard deviation. "
    ),
    "compare.partial": (
        "Undefined because one or more repeats were undefined: {items}."
    ),
    "compare.partial.item": "`{metric}` for {method}",
    "compare.assessed": (
        "Assessment uses {metrics} ({pareto} Pareto-optimal, {best} best "
        "average rank). "
    ),
    "compare.not_assessed": "No focus metric is defined for every method. ",
    "compare.excluded": "Excluded (undefined for some method): {metrics}. ",
    "compare.ranking": (
        "{assessed}{excluded}Rankings are relative to the compared methods "
        "only and exclude timing; no single method is best for every problem."
    ),
    "compare.plots_repeat": "The plots show the points of repeat 1 (seed {seed}).",
    "compare.histograms": "Histograms of {name} over its bounds, one per method.",
    "compare.x_axis": "x axis",
    "compare.y_axis": "y axis",
    "compare.shown_points": (
        "Showing {shown} of {total} points per method in scatter plots for "
        "responsiveness; metrics use all points."
    ),
    "compare.downloads": "Downloads",
    "compare.downloads.caption": (
        "Metrics (CSV) has one row per method and repeat; Summary (CSV) has "
        "means, standard deviations, and rankings. The JSON results and CSV "
        "points (also in the ZIP) are from repeat 1 (seed {seed})."
    ),
    "compare.download.metrics": "Metrics (CSV)",
    "compare.download.summary": "Summary (CSV)",
    "compare.download.zip": "All (ZIP)",
    "compare.download.design": "{method} result (JSON)",
    "compare.download.points": "{method} points (CSV)",
    # Add points tab.
    "augment.caption": (
        "Add new space-filling points around points you already have, keeping "
        "existing points unchanged. Uses the sidebar parameters and seed."
    ),
    "augment.existing": "**Existing points**",
    "augment.n_new": "Number of new points",
    "augment.method.help": (
        "Sobol' and Latin hypercube rely on global structure across all "
        "points, so they cannot add points around arbitrary existing points."
    ),
    "augment.button": "Add",
    "augment.spinner": "Adding points...",
    "augment.empty": "Enter the existing points and press Add.",
    "augment.stale": (
        "Inputs changed — press Add to add points with the current inputs."
    ),
    "augment.subheader": (
        "{n_samples} points: {n_existing} existing + {n_new} new ({method})"
    ),
    "augment.colors": (
        "Colors: existing points in blue, new points in red; histogram "
        "bars are stacked by role."
    ),
    "augment.quality": "Quality of the existing and new points together.",
    "augment.download.json": "Download result (JSON)",
    "augment.download.all": "Download all points (CSV)",
    "augment.download.new": "Download new points (CSV)",
    # Constraints & Select tab.
    "select.caption": (
        "Pick space-filling points from candidates generated in the sidebar "
        "space (with optional constraints) or uploaded from a file. Uses its "
        "own point count below."
    ),
    "select.docs": "About selection",
    "select.source": "Candidates",
    "select.source.help": (
        "Generate: create feasible candidates in the sidebar space. Upload: "
        "load candidates from a points CSV or result JSON (switching back "
        "clears the uploaded file)."
    ),
    "select.source.generate": "Generate in the space",
    "select.source.upload": "Upload CSV or JSON",
    "select.constraints": "Constraints (optional)",
    "select.constraints.help": (
        "One condition per line (all must hold). Use sidebar names (backticks "
        "for spaces or symbols, e.g. `` `temperature [K]` ``) or `x[0]`, "
        "`x[1]`, ... . Operators: `+`, `-`, `*`, `/`, `**`, `<`, `<=`, `>`, "
        "`>=` (chains like `0 <= a - b <= 3`), `and`, `or`, `not`, `()`. "
        "Functions: `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `min`, "
        "`max`; constants `pi`, `e`; `#` for comments. A linear equality "
        "between numeric parameters, e.g. `a + b + c == 1`, needs its own line "
        "and is met within a tiny tolerance. For a wider tolerance, write "
        "`0.999 <= a + b + c <= 1.001`."
    ),
    "select.constraints.caption": (
        "One condition per line (all must hold), e.g. `a + 10*b <= 100`, "
        "`0 <= a - b <= 3`, `a + b + c == 1`. Wrap names with spaces in "
        "backticks; `#` starts a comment. Hover `?` for the full syntax."
    ),
    "select.constraints.placeholder": "one condition per line; every line must hold",
    "select.unconstrained_hint": (
        "Without constraints, consider the Generate tab (or Add points if you "
        "have existing points). Those tabs can place points anywhere in the "
        "space and optimize new points together with maxpro rather than "
        "picking from a fixed pool."
    ),
    "select.constraints.docs": "Constraint syntax",
    "select.candidates.upload": "Load candidates (CSV) or result (JSON)",
    "select.candidates.upload.help": (
        "A points CSV whose header matches the sidebar parameter names, or a "
        "result JSON saved by optiseed with the same space. Rows are "
        "candidates numbered from 0."
    ),
    "select.candidates.fix_bounds": (
        "Fix the parameters in the sidebar to read the candidates of {name}."
    ),
    "select.candidates.count": "{n} candidate(s) from {name}.",
    "select.candidates.mismatch.hint": (
        "The candidates must belong to the space in the sidebar; load the "
        "file's space into the sidebar or edit the parameters there."
    ),
    "select.existing": "**Existing points** (optional)",
    "select.existing.caption": (
        "Points already chosen: the selection keeps away from them, and the "
        "quality report includes them. They need not be candidates or satisfy "
        "the constraints."
    ),
    "select.n": "Number of points to select",
    "select.ratio": "Candidates per selected point",
    "select.ratio.help": (
        "Size of the generated pool as a multiple of the number of "
        "points to select. Around 10 works well; much larger pools "
        "push maximin selections toward the boundary."
    ),
    "select.pool": (
        "Pool: {n} candidates generated with the seed of the sidebar (blank: a "
        "fresh seed on every Select)."
    ),
    "select.budget": "Search limit",
    "select.budget.hint": (
        "In this tab, raise **Maximum points to test** (under **Search limit**), "
        "lower **Number of points to select** or **Candidates per selected "
        "point**, or relax the constraints."
    ),
    "select.max_candidates": "Maximum points to test",
    "select.max_candidates.help": (
        "Maximum number of candidate points tested before giving up. Increase "
        "this if only a small part of the space satisfies your constraints. "
        "With the automatic sampling method, each of the two methods may test "
        "up to this many points."
    ),
    "select.sampler": "Sampling method",
    "select.sampler.auto": "Automatic",
    "select.sampler.rejection": "Test random points (rejection)",
    "select.sampler.hit-and-run": "Walk inside the constraints (hit-and-run)",
    "select.sampler.help": (
        "Used only with constraints. **Automatic** tests random points first "
        "and, if too few pass, switches to a chain of points that walks inside "
        "the linear constraints. **Test random points** never switches. "
        "**Walk inside the constraints** always uses the chain. The chain "
        "needs every parameter to be `continuous` (linear scale): "
        "`continuous-log` and other kinds are not supported, and "
        "**Automatic** then only tests random points. A linear equality that "
        "involves a `continuous` or `continuous-log` parameter always needs "
        "the chain, so every parameter must be `continuous`: **Automatic** "
        "then uses the chain from the start, and **Test random points** gives "
        "an error."
    ),
    "select.criterion": "Criterion",
    "select.criterion.maximin": (
        "Picks each point to be as far as possible from all existing and "
        "already selected points."
    ),
    "select.criterion.maxpro": (
        "Spreads points evenly across every combination of parameters."
    ),
    "select.filtered": (
        "{n_feasible} of {n_uploaded} uploaded candidate(s) satisfy the constraints."
    ),
    "select.button": "Select",
    "select.spinner.generate": "Generating candidates and selecting points...",
    "select.spinner.upload": "Selecting points...",
    "select.empty.generate": "Set the inputs and press Select.",
    "select.empty.upload": "Upload the candidates and press Select.",
    "select.stale": (
        "Inputs changed — press Select to select points with the current inputs."
    ),
    "select.subheader": (
        "{n_samples} of {n_candidates} {kind} selected ({criterion}{existing})"
    ),
    "select.subheader.generated": "generated candidates",
    "select.subheader.filtered": (
        "candidates satisfying the constraints (of {n_uploaded})"
    ),
    "select.subheader.uploaded": "candidates",
    "select.subheader.existing": ", {n_existing} existing point(s) taken into account",
    "select.pool.full": ("Generated {n} candidates in the full space (seed {seed})."),
    "select.pool.rejection": (
        "Generated {n} candidates by testing random points ({n_accepted} of "
        "{n_evaluated} tested points feasible, {percent}%; seed {seed})."
    ),
    "select.pool.hit-and-run": (
        "Generated {n} candidates by walking inside the constraints "
        "(hit-and-run; {n_accepted} of {n_evaluated} tested points feasible, "
        "{percent}%; seed {seed})."
    ),
    "select.pool.both": (
        "Generated {n} candidates by testing random points and, as too few "
        "passed, walking inside the constraints (hit-and-run; {n_accepted} of "
        "{n_evaluated} tested points feasible across both methods, {percent}%; "
        "seed {seed})."
    ),
    "select.rows.pool": (
        "Rows in selection order; index is the 0-based row number of each "
        "selected point in the candidate pool download."
    ),
    "select.rows.file": (
        "Rows in selection order; index is the 0-based row number of each "
        "selected point in the candidates file."
    ),
    "select.colors": "Colors: selected points in red.",
    "select.colors.existing": (
        "Colors: existing points in blue, selected points in red."
    ),
    "select.colors.background": (
        "Colors: selected points in red; unselected candidates are faint gray "
        "dots in scatter plots. Histograms, intervals, and distances include "
        "only selected points."
    ),
    "select.colors.background.existing": (
        "Colors: existing points in blue, selected points in red; unselected "
        "candidates are faint gray dots in scatter plots. Histograms, "
        "intervals, and distances include only existing and selected points."
    ),
    "select.quality": "Quality of the existing and selected points together.",
    "select.region.constraint": (
        "Measured inside the region that satisfies the constraints: the "
        "covering radius looks for empty gaps only there."
    ),
    "select.region.candidates": (
        "Measured over the {n} candidate(s): the covering radius is the largest "
        "distance from a candidate to its nearest point (exact)."
    ),
    "select.region.pool": (
        "The region that satisfies the constraints fills too little of the "
        "search space for the usual covering-radius check, as is always the "
        "case with a linear equality between `continuous` parameters. The "
        "covering radius is measured over the {n} generated candidate(s) "
        "instead, which all satisfy the constraints. The share of the search "
        "space that satisfies the constraints is not available."
    ),
    "select.region.fraction": (
        "About {percent}% of the search space satisfies the constraints (estimate)."
    ),
    "select.region.infeasible": (
        "{n_infeasible} of the {n} evaluated points do not satisfy the "
        "constraints. Selected points always do; existing points are used as "
        "given."
    ),
    "select.region.feasible": "All evaluated points satisfy the constraints.",
    "select.quality.failed": (
        "The quality report could not be computed: {message} The selection "
        "above is kept."
    ),
    "select.download.selected": "Download selected points (CSV)",
    "select.download.indices": "Download selected indices (CSV)",
    "select.download.all": "Download existing and selected points (CSV)",
    "select.download.pool": "Download candidate pool (CSV)",
    "cli.help": (
        "usage: optiseed-gui [--lang {{{languages}}}] [streamlit run options]\n"
        "\n"
        "Launch the optiseed GUI in the browser.\n"
        "\n"
        "options:\n"
        "  --lang {{{languages}}}  language of the page: English (en) or Japanese\n"
        "                  (ja). Sets {env}. Without it, the\n"
        "                  page follows ?lang= in the URL, then\n"
        "                  {env}, then the browser's language\n"
        "                  (Japanese for ja*, English otherwise). The sidebar\n"
        '                  selector "Language / 言語" switches it at any time.\n'
        "\n"
        "Every other option is passed on to `streamlit run`, whose help follows.\n"
    ),
}
"""English text of every GUI message key."""
