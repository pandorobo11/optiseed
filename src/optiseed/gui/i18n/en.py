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
        "Edit the bounds as a table, or as text to paste many dimensions."
    ),
    "sidebar.bounds.mode.table": "Table",
    "sidebar.bounds.mode.text": "Text",
    "sidebar.bounds.text": "Bounds text",
    "sidebar.bounds.text.help": (
        "One dimension per line: 'lower, upper' or 'name, lower, upper'. "
        "Give a name on every line or on none."
    ),
    "sidebar.bounds.name.help": "Optional; give a name on every row or on none.",
    "sidebar.bounds.fill": "Fill or load the table",
    "sidebar.bounds.fill.n_dim": "Dimensions",
    "sidebar.bounds.fill.lower": "Lower",
    "sidebar.bounds.fill.upper": "Upper",
    "sidebar.bounds.fill.button": "Fill table",
    "sidebar.bounds.upload": "Load space or design JSON",
    "sidebar.bounds.upload.help": (
        'A space file such as {{"bounds": [[0, 1], [-5, 5]], '
        '"names": ["a", "b"]}} (as for the command line\'s --space), '
        "or a design JSON saved by optiseed."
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
    "plot.strata": "**Strata coverage ({n_samples} equal intervals)**",
    "plot.no_dimensions": "Choose at least one dimension to plot.",
    "plot.nearest_neighbor": "**Nearest-neighbor distances**",
    "plot.nearest_neighbor.caption": (
        "Distance in the unit cube from each point to its nearest neighbor. A "
        "tail toward zero indicates clustered points; check `covering_radius` "
        "in the quality report for empty gaps."
    ),
    # Chart axis, legend and tooltip titles.
    "chart.count": "count",
    "chart.points": "points",
    "chart.from": "from",
    "chart.to": "to",
    "chart.role": "role",
    "chart.nearest_neighbor": "nearest-neighbor distance (unit cube)",
    # Option labels of other tabs (their text is translated separately).
    "select.source.generate": "Generate in the space",
    "select.source.upload": "Upload CSV or JSON",
    "compare.focus.all": "All metrics",
    "compare.focus.coverage": "Coverage",
    "compare.focus.projection": "Projection",
    "compare.focus.uniformity": "Uniformity",
}
"""English text of every GUI message key."""
