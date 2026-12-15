"""English message catalog of the GUI (the reference catalog).

Keys are stable dotted names; values use :meth:`str.format` placeholders,
with literal braces doubled. :mod:`optiseed.gui.i18n.ja` has the same keys
and placeholders.
"""

from __future__ import annotations

from typing import Final

MESSAGES: Final[dict[str, str]] = {
    # Page and language selector.
    "page.caption": "Space-filling initial designs for optimization algorithms.",
    "language.label": "Language / 言語",
    # Tabs.
    "tab.generate": "Generate",
    "tab.compare": "Compare methods",
    "tab.augment": "Augment",
    "tab.select": "Select",
    # Sidebar.
    "sidebar.header": "Settings",
    "sidebar.n_samples": "Number of points",
    "sidebar.seed": "Seed",
    "sidebar.seed.help": (
        "Integer from 0 to 2^63 - 1. Leave blank to draw a fresh seed."
    ),
    "sidebar.bounds": "Bounds",
    "sidebar.bounds.help": (
        "One row per dimension. To enter many dimensions, paste tab-separated "
        "rows (as copied from a spreadsheet) with the five columns name, kind, "
        "lower, upper, levels, without a header row, starting at the first "
        "name cell; rows are added as needed. kind accepts only continuous, "
        "integer, discrete, categorical and boolean, and numbers must use "
        "ASCII digits; other pasted values are ignored. You can also load or "
        "download a space JSON file below."
    ),
    "sidebar.bounds.name.help": (
        "Optional; give a name on every row or on none. Start a paste here."
    ),
    "sidebar.bounds.kind.help": (
        "continuous and integer use lower and upper; discrete and categorical "
        "use levels; boolean needs only a name. Changing the kind clears the "
        "values it does not use. Only these five kinds are accepted; other "
        "pasted values are ignored."
    ),
    "sidebar.bounds.number.help": (
        "A number in ASCII digits, such as -1.5 or 1e3; other pasted values "
        "(such as full-width digits or a Unicode minus sign) are ignored."
    ),
    "sidebar.bounds.levels.help": (
        "Comma-separated values: increasing numbers for discrete, such as "
        "0, 1, 3, or text labels for categorical, such as low, high. Put "
        'double quotes around a label that contains a comma or a ", or that '
        'starts or ends with a space, and double each " inside it, such as '
        '"a, b", c or "12"" pipe". JSON arrays are not accepted.'
    ),
    "sidebar.bounds.fill": "Fill, load or save the table",
    "sidebar.bounds.fill.n_dim": "Dimensions",
    "sidebar.bounds.fill.lower": "Lower",
    "sidebar.bounds.fill.upper": "Upper",
    "sidebar.bounds.fill.button": "Fill table",
    "sidebar.bounds.upload": "Load space or design JSON",
    "sidebar.bounds.upload.help": (
        'A space file such as {{"bounds": [[0, 1], [-5, 5]], '
        '"names": ["a", "b"]}} (as read by optiseed.load_space), '
        "or a design JSON saved by optiseed."
    ),
    "sidebar.bounds.download": "Download space (JSON)",
    "sidebar.bounds.download.help": (
        "Save the table as a space file (as written by optiseed.save_space), "
        "which optiseed.load_space and the uploader above read back. "
        "Available while the table is valid."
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
        "Need constraints? Use the Select tab to generate points inside a "
        "constrained region."
    ),
    "common.invalid_bounds": "Fix the bounds in the sidebar first.",
    "common.no_candidates": "Upload a candidates file (CSV or design JSON) first.",
    "common.method": "Method",
    "common.config": "Config",
    "common.effective_seed": "Effective seed: `{seed}`",
    "common.config_repr": "Config: `{config}`",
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
        "Number of random candidates generated per design point. "
        "Higher values can increase spacing at higher cost."
    ),
    "config.best-candidate.candidates_per_point.help": (
        "Multiplier for fresh candidates evaluated per new point. "
        "Higher values can improve spacing but slow down large designs."
    ),
    "config.maxpro.swap_iterations.help": (
        "Number of coordinate-swap steps in stage 1. "
        "Leave Auto checked to scale automatically with problem size."
    ),
    "config.maxpro.continuous.help": (
        "Run continuous L-BFGS-B refinement after stage 1. "
        "Turn off to speed up large designs."
    ),
    "config.maxpro.max_iterations.help": (
        "Maximum number of L-BFGS-B iterations when continuous refinement is enabled."
    ),
    # MaxPro runtime warning.
    "runtime.maxpro_warning": (
        "MaxPro may take {duration} for this design (rough estimate; varies by "
        "machine). To speed it up, {advice}."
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
        "The space changed — press Generate to sample the current space."
    ),
    "generate.subheader": "{n_samples} points ({method})",
    "generate.download_json": "Download design (JSON)",
    "generate.download_csv": "Download points (CSV)",
    # Distribution plots.
    "plot.distribution": "Distribution",
    "plot.coordinates": "Coordinates",
    "plot.coordinates.real": "Real",
    "plot.coordinates.unit_cube": "Unit cube",
    "plot.dimensions": "Dimensions",
    "plot.bins.one_per_point": (
        "{bins} equal-width bins over the bounds, one per point (a Latin "
        "hypercube has one point per bin)"
    ),
    "plot.bins.strata": (
        "{bins} equal-width bins over the bounds; the table below counts the "
        "{n_samples} equal strata exactly"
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
        "in the strata table."
    ),
    "plot.strata": "**Strata coverage ({n_samples} equal intervals)**",
    "plot.no_dimensions": "Choose at least one dimension to plot.",
    "plot.nearest_neighbor": "**Nearest-neighbor distances**",
    "plot.nearest_neighbor.caption": (
        "Distance in the unit cube from each point to its nearest neighbor. A "
        "tail toward zero indicates clustered points; check `covering_radius` "
        "in the quality report for empty gaps."
    ),
    "plot.nearest_neighbor.caption.mixed": (
        "Distance from each point to its nearest neighbor, measured as in the "
        "quality report: numeric differences relative to the declared range, "
        "and 1 for a different category or boolean value. A tail toward zero "
        "indicates clustered points; check `covering_radius` in the quality "
        "report for empty gaps."
    ),
    # Chart axis, legend and tooltip titles.
    "chart.count": "count",
    "chart.points": "points",
    "chart.from": "from",
    "chart.to": "to",
    "chart.role": "role",
    "chart.nearest_neighbor": "nearest-neighbor distance (unit cube)",
    "chart.nearest_neighbor.mixed": "nearest-neighbor distance (normalized)",
    # Legend and tooltip labels of the point roles (charts.*_ROLE).
    "chart.role.design": "design",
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
    "metrics.not_applicable.dimensions": (
        "Not applicable with fewer than two dimensions: {metrics}."
    ),
    "metrics.not_applicable.samples": (
        "Not applicable with fewer than two points: {metrics}."
    ),
    "table.method": "method",
    "table.mean_rank": "mean rank",
    "table.pareto": "Pareto",
    "table.time": "time [s]",
    "table.dimension": "dimension",
    "table.strata": "strata",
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
    "docs.topic.gui": "Graphical interface",
    "docs.topic.methods": "Methods and metrics",
    "docs.topic.choosing": "Choosing a method",
    "docs.topic.method": "Method: {method}",
    "docs.topic.metrics": "Quality metrics",
    "docs.topic.augment": "Augmenting existing points",
    "docs.topic.constraints": "Constrained designs",
    "docs.topic.select": "Selecting from candidates",
    "docs.topic.reproducibility": "Reproducibility",
    "docs.topic.api": "Python API",
    # Shared result captions.
    "common.scatter_shapes": (
        "In the scatter plots, existing points are hollow squares."
    ),
    "common.load_space": "Load the space of {name} into the sidebar",
    # Existing-points input (Augment and Select tabs).
    "points.upload": "Load points CSV or design JSON",
    "points.upload.help": (
        "A points CSV whose header row equals the dimension names of the "
        "sidebar space (as written by optiseed), or a design JSON saved by "
        "optiseed with the same space as the sidebar. Loading replaces the "
        "table below."
    ),
    "points.fix_bounds.pending": (
        "Fix the bounds in the sidebar to read {name} and enter existing points."
    ),
    "points.fix_bounds": "Fix the bounds in the sidebar to enter existing points.",
    "points.mismatch.hint": (
        "The existing points must belong to the space in the sidebar; load the "
        "design's space into the sidebar or edit the bounds there."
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
        "Sample every selected method with the number of points, space and "
        "seed of the sidebar, and compare their quality metrics."
    ),
    "compare.methods": "Methods",
    "compare.config": "Config: {method}",
    "compare.repeats": "Repeats",
    "compare.repeats.help": (
        "Sample every method with this many seeds and average the metrics. "
        "Repeat 1 uses the sidebar seed; the others use seeds derived from "
        "it, the same for every method."
    ),
    "compare.button": "Compare",
    "compare.progress": "Sampling with {method} ({step} of {count}{repeat})...",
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
        "Choose which metrics drive the overall assessment. "
        "Pareto (✓) marks methods that no other method dominates (at least "
        "as good on every focus metric and strictly better on at least "
        "one); mean rank averages each method's rank across the focus "
        "metrics (1 is best)."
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
        "Assessment uses {metrics} ({pareto} Pareto-optimal, {best} best mean rank). "
    ),
    "compare.not_assessed": "No focus metric is defined for every method. ",
    "compare.excluded": "Excluded (undefined for some method): {metrics}. ",
    "compare.ranking": (
        "{assessed}{excluded}Rankings are relative to the compared methods "
        "only and exclude timing; no single method is best for every problem."
    ),
    "compare.plots_repeat": "The plots show the designs of repeat 1 (seed {seed}).",
    "compare.histograms": "Histograms of {name} over its bounds, one per method.",
    "compare.shown_points": (
        "Showing {shown} of {total} points per design in scatter plots for "
        "responsiveness; metrics use all points."
    ),
    "compare.downloads": "Downloads",
    "compare.downloads.caption": (
        "Metrics (CSV) has one row per method and repeat; Summary (CSV) the "
        "means, standard deviations and assessment. The designs and points "
        "(also in the ZIP) are those of repeat 1 (seed {seed})."
    ),
    "compare.download.metrics": "Metrics (CSV)",
    "compare.download.summary": "Summary (CSV)",
    "compare.download.zip": "All (ZIP)",
    "compare.download.design": "{method} design (JSON)",
    "compare.download.points": "{method} points (CSV)",
    # Augment tab.
    "augment.caption": (
        "Add new space-filling points around points you already have, keeping "
        "existing points unchanged. Uses the sidebar bounds and seed."
    ),
    "augment.existing": "**Existing points**",
    "augment.n_new": "Number of new points",
    "augment.method.help": (
        "Sobol' and Latin hypercube designs rely on global structure, "
        "so they cannot be augmented around arbitrary points."
    ),
    "augment.button": "Augment",
    "augment.spinner": "Adding points...",
    "augment.empty": "Enter the existing points and press Augment.",
    "augment.stale": (
        "Inputs changed — press Augment to add points with the current inputs."
    ),
    "augment.subheader": (
        "{n_samples} points: {n_existing} existing + {n_new} new ({method})"
    ),
    "augment.colors": (
        "Colors: existing points in blue, new points in red; histogram "
        "bars are stacked by role."
    ),
    "augment.quality": "Quality of the combined design (existing and new points).",
    "augment.download.json": "Download design (JSON)",
    "augment.download.all": "Download all points (CSV)",
    "augment.download.new": "Download new points (CSV)",
    # Select tab.
    "select.caption": (
        "Choose space-filling points from a pool generated in the sidebar "
        "space (with optional constraints) or from an uploaded file. Selection "
        "is deterministic and uses its own point count below."
    ),
    "select.docs": "About selection",
    "select.source": "Candidates",
    "select.source.help": (
        "Generate: sample feasible points from a scrambled Sobol' sequence "
        "in the sidebar space. Upload: load candidates from a points CSV "
        "or design JSON (switching to Generate clears the uploaded file)."
    ),
    "select.source.generate": "Generate in the space",
    "select.source.upload": "Upload CSV or JSON",
    "select.constraints": "Constraints (optional)",
    "select.constraints.help": (
        "Enter one condition per line; all conditions must hold. Reference "
        "dimensions by their sidebar names (wrap names with spaces or "
        "punctuation in backticks, such as `` `temperature [K]` ``) or by "
        "0-based index (`x[0]`, `x[1]`, ...). Supported operators: `+`, `-`, "
        "`*`, `/`, `**`, comparisons `<`, `<=`, `>`, `>=` (including chains "
        "like `0 <= a - b <= 3`), `and`, `or`, `not`, and parentheses. "
        "Functions: `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, "
        "`min(...)`, and `max(...)`; constants: `pi` and `e`. Text after `#` "
        "is a comment."
    ),
    "select.constraints.caption": (
        "One condition per line, all must hold; for example "
        "`a + 10*b <= 100`, `0 <= a - b <= 3`, `sqrt(a) < 2 or b > 1`. "
        "Names with spaces go in backticks; `x[i]` is column i; `#` starts a "
        "comment. Hover the help icon for the full syntax."
    ),
    "select.constraints.placeholder": "one condition per line; every line must hold",
    "select.unconstrained_hint": (
        "Without constraints, the candidate pool just samples the whole space. "
        "Consider the Generate tab instead (or the Augment tab if you have "
        "existing points): they can place points anywhere in the space, and "
        "their maxpro method keeps improving the new points together instead "
        "of only picking them greedily (existing points stay fixed)."
    ),
    "select.constraints.docs": "Constraint syntax",
    "select.candidates.upload": "Load candidates CSV or design JSON",
    "select.candidates.upload.help": (
        "A points CSV whose header row equals the dimension names of the "
        "sidebar space (as written by optiseed), or a design JSON saved by "
        "optiseed with the same space as the sidebar. Every row is a "
        "candidate, numbered from 0 in file order."
    ),
    "select.candidates.fix_bounds": (
        "Fix the bounds in the sidebar to read the candidates of {name}."
    ),
    "select.candidates.count": "{n} candidate(s) from {name}.",
    "select.candidates.mismatch.hint": (
        "The candidates must belong to the space in the sidebar; load the design's "
        "space into the sidebar or edit the bounds there."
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
    "select.budget": "Generation budget",
    "select.max_candidates": "Maximum points evaluated",
    "select.max_candidates.help": (
        "Maximum number of candidate points tested before giving up. Increase "
        "this if only a small part of the space satisfies your constraints."
    ),
    "select.criterion": "Criterion",
    "select.criterion.maximin": (
        "Picks each point to be as far as possible from all existing and "
        "already selected points."
    ),
    "select.criterion.maxpro": (
        "Spreads points evenly across all projections onto subsets of dimensions."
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
    "select.pool.constrained": (
        "Generated {n} candidates ({n_accepted} of {n_evaluated} tested points "
        "feasible, {percent}%; seed {seed})."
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
        "dots in scatter plots. Histograms, strata, and distances include only "
        "selected points."
    ),
    "select.colors.background.existing": (
        "Colors: existing points in blue, selected points in red; unselected "
        "candidates are faint gray dots in scatter plots. Histograms, strata, "
        "and distances include only existing and selected points."
    ),
    "select.quality": "Quality of the existing and selected points together.",
    "select.download.selected": "Download selected points (CSV)",
    "select.download.indices": "Download selected indices (CSV)",
    "select.download.all": "Download existing and selected points (CSV)",
    "select.download.pool": "Download candidate pool (CSV)",
}
"""English text of every GUI message key."""
