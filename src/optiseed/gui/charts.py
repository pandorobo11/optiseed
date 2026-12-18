"""Vega-Lite chart specifications of a design, for the GUI results area.

Every function here is pure: it builds a Vega-Lite specification as a plain
``dict`` (the data inlined as ``{"values": [...]}``) or a small summary that
the Streamlit page renders. Neither Streamlit nor Altair is imported, and the
library is used only through :mod:`optiseed.api`.

Dimension names may contain characters that Vega-Lite parses in field names
(``.``, ``:``, ``[``, spaces), so the data uses fixed field names ``d0``,
``d1``, ... (by dimension index) and shows the names only as axis titles.

Histograms are binned here, in Python: Vega's own bin transform can put a
value that lies just inside a bin into the previous one through
floating-point rounding of the bin edges, which would hide the
one-point-per-stratum structure of a Latin hypercube. The specifications
therefore carry pre-aggregated bars with explicit edges and counts, and
every point is compared with the edges shown, so a point on an edge falls
into the bin above it.

A continuous dimension on a log scale (``Continuous(..., scale="log")``) is
drawn on a log axis (Vega-Lite ``"scale": {"type": "log"}``) in real
coordinates, and its histogram bins are equal-width in the log-normalized
unit-cube coordinate, so every bin covers the same ratio of values. In
unit-cube coordinates every axis is linear on ``[0, 1]``.

Every record carries a ``role`` field. All points of a generated design have
the role :data:`DESIGN_ROLE`; the points of an augmented design have the roles
of :func:`design_roles`. Only when more than one role is present, the charts
color points and bars by role (:data:`ROLE_COLORS`) and the scatter cells
also set the marker shape (:data:`ROLE_SHAPES`), fill (:data:`HOLLOW_ROLES`)
and size (:data:`ROLE_SIZE_FACTORS`) by role, with one legend for color,
shape and fill. New and selected points keep a minimum size and opacity
(:data:`PRIORITY_MIN_SIZE`, :data:`PRIORITY_MIN_OPACITY`) so that they stay
visible in large point sets.

The charts accept any :class:`PointSet` (points in a space), such as a
:class:`optiseed.api.Design`. The scatter-plot matrix can also draw
*background* points (for example the unselected candidates of a selection)
faintly and small behind the point set, with the role :data:`CANDIDATE_ROLE`;
they are not counted in the histograms, the strata, or the nearest-neighbor distances.

In a mixed space, integer and discrete dimensions are numeric: they use the
real values on their axes (and the equal-width level bins of
:meth:`optiseed.api.Space.to_unit_cube` in unit-cube coordinates).
Categorical and boolean dimensions are *nominal*: their fields hold the
labels (``"false"`` and ``"true"`` for booleans), their axes list the levels
in declaration order in either coordinates, and their diagonal cells are
frequency bar charts (:func:`frequency_records`) instead of histograms.

Examples
--------
>>> design = api.sample(4, api.Space([[0.0, 1.0], [0.0, 2.0]], ("a", "b")),
...                     "lhs", seed=0)
>>> spec = scatter_matrix_spec(design, MatrixOptions(dimensions=(0, 1)))
>>> [len(row["hconcat"]) for row in spec["vconcat"]]
[1, 2]
>>> [record["count"] for record in spec["vconcat"][0]["hconcat"][0]["data"]["values"]]
[1, 1, 1, 1]
>>> nearest_neighbor_spec(design)["mark"]["type"]
'bar'
"""

from __future__ import annotations

import decimal
import json
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree

from optiseed import api

DESIGN_ROLE: Final[str] = "design"
"""Role of the points of a generated design."""

EXISTING_ROLE: Final[str] = "existing"
"""Role of the existing points of an augmented design."""

NEW_ROLE: Final[str] = "new"
"""Role of the points added by :func:`optiseed.api.augment`."""

SELECTED_ROLE: Final[str] = "selected"
"""Role of the points chosen by :func:`optiseed.api.select`."""

CANDIDATE_ROLE: Final[str] = "candidate"
"""Role of the background points (unselected candidates) of the scatter cells."""

PRIORITY_ROLES: Final[frozenset[str]] = frozenset({NEW_ROLE, SELECTED_ROLE})
"""Roles drawn first, in full when they fit, by :func:`scatter_indices`."""

ROLE_COLORS: Final[dict[str, str]] = {
    DESIGN_ROLE: "#4c78a8",
    EXISTING_ROLE: "#1f6fd1",
    NEW_ROLE: "#e45756",
    SELECTED_ROLE: "#e45756",
    CANDIDATE_ROLE: "#9a9a9a",
}
"""Color of each known role: existing points blue, new and selected points
red, candidates gray (drawn faintly and small)."""

ROLE_SHAPES: Final[dict[str, str]] = {EXISTING_ROLE: "square"}
"""Marker shape of the roles that are not drawn as circles in the scatter
cells: existing points are squares."""

ROLE_SIZE_FACTORS: Final[dict[str, float]] = {
    EXISTING_ROLE: 1.3,
    CANDIDATE_ROLE: 0.5,
}
"""Marker area of a role relative to :func:`marker_style` (1 when absent):
existing squares slightly larger, candidates about half the area."""

HOLLOW_ROLES: Final[frozenset[str]] = frozenset({EXISTING_ROLE})
"""Roles drawn as outlines in the scatter cells: existing points are hollow
squares, so that they stay distinct from the filled circles of new or
selected points even in grayscale and when the markers are small."""

HOLLOW_STROKE_WIDTH: Final[float] = 1.2
"""Outline width in pixels of the markers of :data:`HOLLOW_ROLES`."""

PRIORITY_MIN_SIZE: Final[float] = 16.0
"""Smallest marker area in square pixels of the :data:`PRIORITY_ROLES` (new
and selected points), which :func:`marker_style` would otherwise shrink to a
few pixels in large point sets."""

PRIORITY_MIN_OPACITY: Final[float] = 0.7
"""Smallest opacity of the :data:`PRIORITY_ROLES` in the scatter cells."""

CANDIDATE_OPACITY: Final[float] = 0.35
"""Maximum opacity of the background points of the scatter cells."""

FOREGROUND_OPACITY: Final[float] = 0.9
"""Opacity of the point set's own points when background points are drawn."""

_EMPHASIS_FIELD: Final[str] = "emphasis"
"""Prefixed copy of ``role`` computed in the scatter cells for the size and
opacity."""

_EMPHASIS_PREFIX: Final[str] = "emphasis:"

_BAR_FIELD: Final[str] = "bar"
"""Prefixed copy of ``role`` computed in the histograms of a matrix with
scatter cells, for the bar colors (see :func:`_bar_color`)."""

_BAR_PREFIX: Final[str] = "bar:"

_DESCRIPTION_FIELD: Final[str] = "description"
"""Field computed in the histograms with prefixed bar colors, for the
accessibility description of each bar (which would otherwise show the
prefixed role)."""

_ROLE_LABEL_FIELD: Final[str] = "role_label"
"""Field computed for tooltips that show a role's label (see ChartText.roles)."""

_LEGEND_SYMBOL_SIZE: Final[float] = 80.0

_FALLBACK_COLORS: Final[tuple[str, ...]] = (
    "#f58518",
    "#54a24b",
    "#b279a2",
    "#eeca3b",
    "#72b7b2",
)

MAX_DIMENSIONS: Final[int] = 6
"""Maximum number of dimensions shown in the scatter-plot matrix at once."""

NN_MAX_BINS: Final[int] = 30
"""Maximum number of bins of the nearest-neighbor distance histogram."""

SCATTER_MARK_BUDGET: Final[int] = 30_000
"""Approximate maximum number of points drawn over all scatter cells."""

SUBSET_ENTROPY: Final[int] = 0x6F70_7469_7365_6564_2D73_6361_7474_6572
"""Fixed ``SeedSequence`` entropy of the scatter display subset.

It is the ASCII text ``"optiseed-scatter"`` read as a big-endian integer. A
fixed pseudorandom subset is used instead of evenly spaced indices, which
alias with the structure of low-discrepancy sequences (every fourth Sobol'
point, for example, can lie in one half of the cube).
"""

COMPARISON_COLUMNS: Final[int] = 3
"""Maximum number of panels per row of :func:`comparison_spec`."""

COMPARISON_CELL: Final[int] = 220
"""Width and height in pixels of one panel of :func:`comparison_spec`."""

_TARGET_WIDTH: Final[int] = 720
"""Approximate total width of the scatter-plot matrix in pixels."""

_AXIS_EXTENT: Final[int] = 40
"""Pixels reserved for the ticks and labels of every shown y axis."""

_TITLE_EXTENT: Final[int] = 16
"""Pixels taken by a rotated y axis title."""

_TITLE_LIMIT: Final[int] = 160
"""Maximum axis title length in pixels; longer titles are truncated."""

_SPACING: Final[int] = 8
"""Spacing between matrix cells in pixels."""

MIN_BIN_WIDTH: Final[int] = 4
"""Minimum width in pixels of a histogram bin (:func:`histogram_bin_count`)."""

BIN_SNAP_FACTOR: Final[float] = 1.5
"""Largest factor by which :func:`histogram_bin_count` moves its target
number of bins to reach a divisor of the number of points."""

_MIN_CELL: Final[int] = 80
_MAX_CELL: Final[int] = 320

Spec = dict[str, Any]
"""A Vega-Lite specification."""


class PointSet(Protocol):
    """Points in a search space, as the chart functions read them.

    :class:`optiseed.api.Design` is a point set; so is any object with these
    read-only attributes.
    """

    @property
    def points(self) -> npt.NDArray[np.float64]:
        """Points of shape ``(n_samples, space.n_dim)`` in real coordinates."""
        ...

    @property
    def space(self) -> api.Space:
        """Search space of the points."""
        ...

    @property
    def n_samples(self) -> int:
        """Number of points."""
        ...


@dataclass(frozen=True)
class ChartText:
    """Titles of the chart axes, legends and tooltips, in the page's language.

    The defaults are the English titles; the GUI passes the titles of the
    selected language. Dimension names are never translated. Roles stay
    role ids in the data; ``roles`` only changes how the legends and
    tooltips show them.

    Parameters
    ----------
    count : str, default "count"
        Title of the histogram count axis.
    points : str, default "points"
        Title of the role legend, of the nearest-neighbor count axis and of
        the bin count in histogram tooltips.
    start : str, default "from"
        Tooltip title of a histogram bin's lower edge.
    end : str, default "to"
        Tooltip title of a histogram bin's upper edge.
    role : str, default "role"
        Tooltip title of a histogram bar's role.
    nearest_neighbor : str, default "nearest-neighbor distance (unit cube)"
        Title of the nearest-neighbor distance axis.
    nearest_neighbor_mixed : str, optional
        Title of that axis for a mixed space, whose distance is the one of
        the quality report (:func:`mixed_distance_coordinates`).
    roles : Mapping of str to str, default {}
        Label of a role in the legends and tooltips; a role without a label,
        or labeled with itself, is shown as it is.

    Examples
    --------
    >>> ChartText().points
    'points'
    >>> ChartText(points="点").count
    'count'
    >>> ChartText(roles={"new": "新しい点"}).roles["new"]
    '新しい点'
    """

    count: str = "count"
    points: str = "points"
    start: str = "from"
    end: str = "to"
    role: str = "role"
    nearest_neighbor: str = "nearest-neighbor distance (unit cube)"
    nearest_neighbor_mixed: str = (
        "nearest-neighbor distance (range-normalized; a category mismatch counts 1)"
    )
    roles: Mapping[str, str] = field(default_factory=dict)


DEFAULT_CHART_TEXT: Final[ChartText] = ChartText()
"""English chart titles, the default of the chart functions."""


@dataclass(frozen=True)
class MatrixOptions:
    """Options of the scatter-plot matrix.

    Parameters
    ----------
    dimensions : tuple of int
        Indices of the dimensions to show, in display order. Must be distinct
        and non-empty.
    unit_cube : bool, default False
        Show unit-cube coordinates (``Space.to_unit_cube``) instead of the
        real coordinates.
    cell_size : int or None, default None
        Width and height of one cell in pixels (at least 1); ``None`` chooses
        :func:`default_cell_size` for the number of dimensions.

    Raises
    ------
    ValueError
        If ``cell_size`` is not ``None`` and not a positive ``int``.

    Examples
    --------
    >>> MatrixOptions(dimensions=(0, 2), unit_cube=True).dimensions
    (0, 2)
    >>> MatrixOptions(dimensions=(0, 1, 2)).effective_cell_size
    202
    """

    dimensions: tuple[int, ...]
    unit_cube: bool = False
    cell_size: int | None = None

    def __post_init__(self) -> None:
        size = self.cell_size
        if size is not None and (
            isinstance(size, bool) or not isinstance(size, int) or size < 1
        ):
            raise ValueError(f"expected a positive int cell size, got {size!r}")

    @property
    def effective_cell_size(self) -> int:
        """Return ``cell_size``, or :func:`default_cell_size` when it is ``None``.

        Returns
        -------
        int
            Width and height of one cell in pixels.
        """
        if self.cell_size is None:
            return default_cell_size(len(self.dimensions))
        return self.cell_size


@dataclass(frozen=True)
class MatrixSummary:
    """What the scatter-plot matrix of a design shows.

    Parameters
    ----------
    n_points : int
        Number of points of the design.
    shown_points : int
        Number of points drawn in each scatter cell (all points unless the
        display budget :data:`SCATTER_MARK_BUDGET` is exceeded).
    histogram_bins : int
        Number of equal-width bins of each diagonal histogram.
    cell_size : int
        Width and height of one cell in pixels.
    n_background : int, default 0
        Number of background points.
    shown_background : int, default 0
        Number of background points drawn in each scatter cell (the display
        budget left by the point set's own points).

    Examples
    --------
    >>> design = api.sample(4, api.Space([[0.0, 1.0]]), "lhs", seed=0)
    >>> matrix_summary(design, MatrixOptions((0,)))  # doctest: +NORMALIZE_WHITESPACE
    MatrixSummary(n_points=4, shown_points=4, histogram_bins=4, cell_size=320,
                  n_background=0, shown_background=0)
    """

    n_points: int
    shown_points: int
    histogram_bins: int
    cell_size: int
    n_background: int = 0
    shown_background: int = 0

    @property
    def one_bin_per_point(self) -> bool:
        """Return whether the histograms show one bin per point (strata).

        Returns
        -------
        bool
            ``histogram_bins == n_points``.
        """
        return self.histogram_bins == self.n_points


def design_roles(design: api.Design) -> list[str]:
    """Return the role of every point of a design, for the charts.

    Parameters
    ----------
    design : Design
        A design from :func:`optiseed.api.sample` or
        :func:`optiseed.api.augment`.

    Returns
    -------
    list of str
        :data:`EXISTING_ROLE` for the first ``design.n_existing`` points and
        :data:`NEW_ROLE` for the others; :data:`DESIGN_ROLE` for every point
        when ``n_existing`` is 0.

    Examples
    --------
    >>> design = api.augment([[0.5]], 2, api.Space([[0.0, 1.0]]), "gfp", seed=0)
    >>> design_roles(design)
    ['existing', 'new', 'new']
    >>> design_roles(api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0))
    ['design', 'design']
    """
    if design.n_existing == 0:
        return [DESIGN_ROLE] * design.n_samples
    n_new = design.n_samples - design.n_existing
    return [EXISTING_ROLE] * design.n_existing + [NEW_ROLE] * n_new


def default_dimensions(n_dim: int) -> tuple[int, ...]:
    """Return the dimensions shown by default: the first six at most.

    Parameters
    ----------
    n_dim : int
        Number of dimensions of the design.

    Returns
    -------
    tuple of int
        ``(0, 1, ..., min(n_dim, MAX_DIMENSIONS) - 1)``.

    Examples
    --------
    >>> default_dimensions(3)
    (0, 1, 2)
    >>> default_dimensions(9)
    (0, 1, 2, 3, 4, 5)
    """
    return tuple(range(min(n_dim, MAX_DIMENSIONS)))


def default_cell_size(n_shown: int) -> int:
    """Return the cell size in pixels for a matrix of ``n_shown`` dimensions.

    The whole matrix, axes included, stays about 720 pixels wide, with cells
    between 80 and 320 pixels.

    Parameters
    ----------
    n_shown : int
        Number of dimensions in the matrix (at least 1).

    Returns
    -------
    int
        Width and height of one cell.

    Examples
    --------
    >>> default_cell_size(1), default_cell_size(3), default_cell_size(6)
    (320, 202, 97)
    """
    n = max(n_shown, 1)
    available = _TARGET_WIDTH - 2 * _AXIS_EXTENT - _TITLE_EXTENT - (n - 1) * _SPACING
    return max(_MIN_CELL, min(_MAX_CELL, available // n))


def histogram_bin_count(n_samples: int, cell_size: int) -> int:
    """Return the number of bins of a diagonal histogram.

    The target is about :math:`\\sqrt{n}` bins, so that a bin holds several
    points and the bars show the distribution of the coordinate rather than
    the noise of single points. The target is at least ``min(n_samples, 5)``
    and at most ``cell_size // 4`` bins (every bin at least
    :data:`MIN_BIN_WIDTH` pixels wide). It is then moved to the divisor of
    ``n_samples`` closest to it within a factor of :data:`BIN_SNAP_FACTOR`,
    if there is one, so that every bin covers a whole number of the
    ``n_samples`` equal strata: a Latin hypercube then shows equal bars
    instead of an uneven pattern of one-point differences.

    Parameters
    ----------
    n_samples : int
        Number of points.
    cell_size : int
        Width of the histogram in pixels.

    Returns
    -------
    int
        Number of bins, at least 1.

    Examples
    --------
    >>> histogram_bin_count(50, 308), histogram_bin_count(200, 308)
    (10, 20)
    >>> histogram_bin_count(23, 308)  # prime: no divisor close enough
    5
    >>> histogram_bin_count(4, 308), histogram_bin_count(10_000, 308)
    (4, 77)
    """
    cap = max(cell_size // MIN_BIN_WIDTH, 1)
    n = max(n_samples, 1)
    target = min(max(float(np.sqrt(n)), float(min(n, 5))), float(cap))
    low = max(int(np.ceil(target / BIN_SNAP_FACTOR)), 1)
    high = min(int(np.floor(target * BIN_SNAP_FACTOR)), cap)
    divisors = [d for d in range(low, high + 1) if n % d == 0]
    if divisors:
        # Closest on a log scale; on a tie (two divisors whose product is
        # n_samples), the finer histogram. Rounding makes exact ties compare
        # equal despite floating-point error.
        return min(divisors, key=lambda d: (round(abs(np.log(d / target)), 9), -d))
    return max(min(int(np.floor(target + 0.5)), cap), 1)


def marker_style(n_samples: int) -> dict[str, float]:
    """Return the point size and opacity used for ``n_samples`` points.

    Points get smaller and more transparent as their number grows, so that
    large designs remain readable.

    Parameters
    ----------
    n_samples : int
        Number of points.

    Returns
    -------
    dict
        ``{"size": area in square pixels, "opacity": in (0, 1]}``.

    Examples
    --------
    >>> marker_style(10)
    {'size': 60.0, 'opacity': 0.9}
    >>> marker_style(10_000)
    {'size': 4.0, 'opacity': 0.3}
    """
    size = float(np.clip(3000.0 / max(n_samples, 1), 4.0, 60.0))
    opacity = float(np.clip(150.0 / max(n_samples, 1), 0.3, 0.9))
    return {"size": size, "opacity": opacity}


def field_name(dimension: int) -> str:
    """Return the internal Vega-Lite field name of a dimension.

    Parameters
    ----------
    dimension : int
        Dimension index.

    Returns
    -------
    str
        ``"d<dimension>"``.

    Examples
    --------
    >>> field_name(3)
    'd3'
    """
    return f"d{dimension}"


def scatter_indices(
    roles: Sequence[str],
    n_cells: int,
    *,
    budget: int | None = None,
) -> npt.NDArray[np.intp]:
    """Return the indices of the points drawn in the scatter cells.

    When ``len(roles) * n_cells`` exceeds ``budget``, ``budget // n_cells``
    points are kept: a pseudorandom subset without replacement within each
    role. The roles of :data:`PRIORITY_ROLES` (the new or selected points)
    come first and are kept in full when they fit; the other roles share the
    rest in proportion to their sizes by the largest-remainder method, with
    at least one point per role (taken from the larger roles' shares) so that
    every role stays visible. When the priority roles do not fit, they share
    the limit the same way. Only when the priority roles leave fewer points
    than there are other roles, or there are more priority roles than the
    limit, is the limit exceeded: every role still keeps one point. The
    subset is drawn from a generator seeded with :data:`SUBSET_ENTROPY`, so
    the choice is deterministic and independent of the design's seed.

    Parameters
    ----------
    roles : sequence of str
        Role of each point.
    n_cells : int
        Number of scatter cells; with none, no point is drawn.
    budget : int or None, default None
        Approximate maximum number of marks over all cells; ``None`` uses
        :data:`SCATTER_MARK_BUDGET`.

    Returns
    -------
    numpy.ndarray
        Sorted point indices.

    Examples
    --------
    >>> scatter_indices(["design"] * 10, n_cells=1, budget=4).size
    4
    >>> scatter_indices(["a"] * 3, n_cells=0).tolist()
    []
    """
    n = len(roles)
    if n_cells < 1:
        return np.empty(0, dtype=np.intp)
    if budget is None:
        budget = SCATTER_MARK_BUDGET
    limit = max(budget // n_cells, 1)
    if n <= limit:
        return np.arange(n, dtype=np.intp)
    role_array = np.asarray(roles, dtype=object)
    members = {
        role: np.flatnonzero(role_array == role) for role in dict.fromkeys(roles)
    }
    first = [role for role in members if role in PRIORITY_ROLES]
    rest = [role for role in members if role not in PRIORITY_ROLES]
    sizes = [members[role].size for role in first]
    if sum(sizes) <= limit:
        quotas = dict(zip(first, sizes, strict=True))
        left = limit - sum(sizes)
        others = [members[role].size for role in rest]
        quotas |= zip(rest, _shares(others, left), strict=True)
    else:
        quotas = dict(zip(first, _shares(sizes, limit), strict=True))
        quotas |= {role: 1 for role in rest}
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(SUBSET_ENTROPY)))
    selected = [
        rng.choice(indices, size=quotas[role], replace=False)
        for role, indices in members.items()
    ]
    return np.sort(np.concatenate(selected))


def _shares(sizes: Sequence[int], capacity: int) -> list[int]:
    """Split ``capacity`` in proportion to ``sizes`` (largest remainder).

    Every share is at most its size, and every non-empty size keeps at least
    one; the slots of that minimum are taken from the largest shares. The
    shares add up to ``min(capacity, sum(sizes))`` unless the minimum of one
    per non-empty size exceeds ``capacity``.
    """
    total = sum(sizes)
    if total <= capacity:
        return list(sizes)
    # Integer arithmetic, so that equal remainders are exactly equal.
    split = [divmod(capacity * size, total) for size in sizes]
    shares = [quotient for quotient, _ in split]
    spare = capacity - sum(shares)
    # Earlier sizes win ties, so the split is deterministic.
    order = sorted(range(len(sizes)), key=lambda i: (-split[i][1], i))
    for i in order[:spare]:
        shares[i] += 1
    for i, size in enumerate(sizes):
        if size > 0 and shares[i] == 0:
            donor = max(range(len(sizes)), key=lambda j: (shares[j], -j))
            if shares[donor] > 1:
                shares[donor] -= 1
            shares[i] = 1
    return shares


def matrix_summary(
    design: PointSet,
    options: MatrixOptions,
    *,
    roles: Sequence[str] | None = None,
    background: npt.ArrayLike | None = None,
) -> MatrixSummary:
    """Return what :func:`scatter_matrix_spec` shows for these options.

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    options : MatrixOptions
        Dimensions to show, coordinates, and cell size.
    roles : sequence of str or None, default None
        Role of each point.
    background : array_like or None, default None
        Background points of shape ``(n_background, n_dim)``; see
        :func:`scatter_matrix_spec`.

    Returns
    -------
    MatrixSummary
        Numbers of points and shown points, histogram bins, and cell size.

    Raises
    ------
    ValueError
        If ``roles`` does not have one entry per point, or ``background`` does
        not have one column per dimension.

    Examples
    --------
    >>> design = api.sample(3000, api.Space([[0.0, 1.0]] * 6), "lhs", seed=0)
    >>> summary = matrix_summary(design, MatrixOptions(tuple(range(6))))
    >>> summary.shown_points, summary.histogram_bins
    (2000, 24)
    """
    cell = options.effective_cell_size
    n_cells = _scatter_cells(options)
    indices = scatter_indices(_roles(design, roles), n_cells)
    extra = _background(design, background)
    # With one dimension there is no scatter plot to draw the background in.
    shown_background = background_indices(
        extra.shape[0], n_cells if len(options.dimensions) > 1 else 0, indices.size
    )
    return MatrixSummary(
        n_points=design.n_samples,
        shown_points=int(indices.size),
        histogram_bins=histogram_bin_count(design.n_samples, cell),
        cell_size=cell,
        n_background=int(extra.shape[0]),
        shown_background=int(shown_background.size),
    )


def background_indices(
    n_background: int,
    n_cells: int,
    n_shown: int,
    *,
    budget: int | None = None,
) -> npt.NDArray[np.intp]:
    """Return the indices of the background points drawn in the scatter cells.

    The point set's own points come first: the background gets the display
    budget they leave, ``budget - n_cells * n_shown`` marks, as a fixed
    pseudorandom subset (:func:`scatter_indices`). Nothing is drawn when
    less than one mark per cell is left.

    Parameters
    ----------
    n_background : int
        Number of background points.
    n_cells : int
        Number of scatter cells.
    n_shown : int
        Number of the point set's own points drawn in each cell.
    budget : int or None, default None
        Approximate maximum number of marks over all cells; ``None`` uses
        :data:`SCATTER_MARK_BUDGET`.

    Returns
    -------
    numpy.ndarray
        Sorted background point indices.

    Examples
    --------
    >>> background_indices(100, 1, 10, budget=1000).size
    100
    >>> background_indices(100, 2, 10, budget=100).size
    40
    >>> background_indices(100, 2, 50, budget=100).size
    0
    """
    if budget is None:
        budget = SCATTER_MARK_BUDGET
    left = budget - n_cells * n_shown
    if n_background < 1 or n_cells < 1 or left < n_cells:
        return np.empty(0, dtype=np.intp)
    return scatter_indices([CANDIDATE_ROLE] * n_background, n_cells, budget=left)


def _scatter_cells(options: MatrixOptions) -> int:
    k = len(options.dimensions)
    return max(k * (k - 1) // 2, 1)


def _background(
    design: PointSet, background: npt.ArrayLike | None
) -> npt.NDArray[np.float64]:
    n_dim = design.space.n_dim
    if background is None:
        return np.empty((0, n_dim), dtype=np.float64)
    array = np.asarray(background, dtype=np.float64)
    if array.shape == (0,):
        return np.empty((0, n_dim), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != n_dim:
        raise ValueError(
            f"expected background points of shape (n_background, {n_dim}), "
            f"got {array.shape}"
        )
    return array


def point_records(
    design: PointSet,
    dimensions: Sequence[int],
    *,
    unit_cube: bool = False,
    roles: Sequence[str] | None = None,
    indices: Sequence[int] | npt.NDArray[np.intp] | None = None,
) -> list[dict[str, float | str]]:
    """Return one Vega-Lite data record per point.

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    dimensions : sequence of int
        Dimension indices to include, as fields :func:`field_name`.
    unit_cube : bool, default False
        Use unit-cube coordinates instead of real ones.
    roles : sequence of str or None, default None
        Role of each point; ``None`` gives every point :data:`DESIGN_ROLE`.
    indices : sequence of int or None, default None
        Points to include, in this order; ``None`` includes all points.

    Returns
    -------
    list of dict
        ``{"d<i>": coordinate, ..., "role": role}`` for each point; the
        coordinate of a categorical or boolean dimension is its label
        (:func:`level_labels`).

    Raises
    ------
    ValueError
        If a dimension index is out of range or repeated, or ``roles`` does
        not have one entry per point.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 10.0]], ("a",)), "lhs",
    ...                     config=api.LHSConfig(scramble=False), seed=0)
    >>> sorted(r["d0"] for r in point_records(design, [0], unit_cube=True))
    [0.25, 0.75]
    >>> space = api.Space.from_parameters((api.Boolean("on"),))
    >>> sorted(r["d0"] for r in point_records(api.sample(2, space, "sobol",
    ...                                                  seed=0), [0]))
    ['false', 'true']
    """
    _check_dimensions(dimensions, design.space.n_dim)
    all_roles = _roles(design, roles)
    rows = (
        np.arange(design.n_samples)
        if indices is None
        else np.asarray(indices, dtype=np.intp)
    )
    columns = _field_values(
        design.space, np.asarray(design.points)[rows], dimensions, unit_cube
    )
    return [
        {
            **{name: values[i] for name, values in columns.items()},
            "role": all_roles[row],
        }
        for i, row in enumerate(rows.tolist())
    ]


def level_labels(parameter: object) -> list[str] | None:
    """Return the axis labels of a nominal parameter, in declaration order.

    Parameters
    ----------
    parameter : object
        A parameter of a space.

    Returns
    -------
    list of str or None
        The labels of a categorical parameter, ``["false", "true"]`` for a
        boolean one (as written in CSV files), and ``None`` for numeric
        parameters.

    Examples
    --------
    >>> level_labels(api.Categorical("c", ("b", "a")))
    ['b', 'a']
    >>> level_labels(api.Boolean("on")), level_labels(api.Integer("n", 0, 2))
    (['false', 'true'], None)
    """
    if isinstance(parameter, api.Categorical):
        return list(parameter.levels)
    if isinstance(parameter, api.Boolean):
        return ["false", "true"]
    return None


def _field_values(
    space: api.Space,
    points: npt.NDArray[np.float64],
    dimensions: Sequence[int],
    unit_cube: bool,
) -> dict[str, list[float] | list[str]]:
    """Return the chart field of each dimension for points in real coordinates."""
    coordinates = space.to_unit_cube(points) if unit_cube and points.size else points
    columns: dict[str, list[float] | list[str]] = {}
    for d in dimensions:
        labels = level_labels(space.parameters[d])
        if labels is None:
            columns[field_name(d)] = np.asarray(coordinates[:, d]).tolist()
        else:
            # Codes of categories and booleans are 0, 1, ... in level order.
            columns[field_name(d)] = [labels[int(code)] for code in points[:, d]]
    return columns


def frequency_records(
    design: PointSet,
    dimension: int,
    *,
    roles: Sequence[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """Return the bars of a frequency bar chart of a nominal dimension.

    Each non-empty (level, role) pair gives one bar; bars of the same level
    are stacked in order of first appearance of the role.

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    dimension : int
        Index of a categorical or boolean dimension.
    roles : sequence of str or None, default None
        Role of each point; ``None`` gives every point :data:`DESIGN_ROLE`.

    Returns
    -------
    list of dict
        ``{"level", "base", "top", "count", "role"}`` per bar: the level's
        label (:func:`level_labels`), the stacked extent ``[base, top]`` and
        the number of points.

    Raises
    ------
    ValueError
        If the dimension is out of range or not nominal, or ``roles`` does
        not have one entry per point.

    Examples
    --------
    >>> space = api.Space.from_parameters((api.Categorical("c", ("b", "a")),))
    >>> design = api.sample(2, space, "sobol", seed=0)
    >>> [(r["level"], r["count"]) for r in frequency_records(design, 0)]
    [('b', 1), ('a', 1)]
    """
    _check_dimensions([dimension], design.space.n_dim)
    labels = level_labels(design.space.parameters[dimension])
    if labels is None:
        raise ValueError(
            f"expected a categorical or boolean dimension, got dimension {dimension}"
        )
    all_roles = _roles(design, roles)
    codes = np.asarray(design.points)[:, dimension].astype(np.intp)
    role_array = np.asarray(all_roles, dtype=object)
    base = np.zeros(len(labels), dtype=np.int64)
    records: list[dict[str, float | int | str]] = []
    for role in dict.fromkeys(all_roles):
        counts = np.bincount(codes[role_array == role], minlength=len(labels))
        for level in np.flatnonzero(counts).tolist():
            count = int(counts[level])
            records.append(
                {
                    "level": labels[level],
                    "base": int(base[level]),
                    "top": int(base[level]) + count,
                    "count": count,
                    "role": role,
                }
            )
        base += counts
    return records


def mixed_distance_coordinates(
    space: api.Space, points: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return coordinates whose Euclidean distances are the mixed-space distance.

    The quality report of a mixed space measures numeric differences
    relative to the declared range and counts a category or boolean
    mismatch as one (see :class:`optiseed.api.QualityReport`). Numeric
    columns are therefore scaled to ``(x - lower) / (upper - lower)`` (the
    log-normalized coordinate of :meth:`optiseed.api.Space.to_unit_cube` for
    a continuous column on a log scale), and
    each nominal column becomes one coordinate per level, ``1 / sqrt(2)``
    for the point's level and 0 otherwise, so that two different levels lie
    at distance one.

    Parameters
    ----------
    space : Space
        Space of the points.
    points : array_like
        Points of shape ``(n_samples, space.n_dim)`` in real coordinates
        (codes for nominal columns).

    Returns
    -------
    numpy.ndarray
        Coordinates of shape ``(n_samples, n_coordinates)``.

    Examples
    --------
    >>> space = api.Space.from_parameters(
    ...     (api.Integer("n", 0, 4), api.Categorical("c", ("a", "b", "c"))))
    >>> x = mixed_distance_coordinates(space, [[0, 0], [2, 2]])
    >>> float(np.round(np.linalg.norm(x[0] - x[1]) ** 2, 12))
    1.25
    """
    array = np.asarray(points, dtype=np.float64).reshape(-1, space.n_dim)
    log = _log_dimensions(space)
    unit = space.to_unit_cube(array) if log and array.size else array
    columns: list[npt.NDArray[np.float64]] = []
    for d, parameter in enumerate(space.parameters):
        labels = level_labels(parameter)
        if d in log:
            columns.append(unit[:, d, np.newaxis])
        elif labels is None:
            lo, hi = (float(bound) for bound in space.bounds[d])
            columns.append(((array[:, d] - lo) / (hi - lo))[:, np.newaxis])
        else:
            one_hot = np.zeros((array.shape[0], len(labels)), dtype=np.float64)
            one_hot[np.arange(array.shape[0]), array[:, d].astype(np.intp)] = (
                1 / np.sqrt(2)
            )
            columns.append(one_hot)
    return np.hstack(columns)


def histogram_records(
    design: PointSet,
    dimension: int,
    n_bins: int,
    *,
    unit_cube: bool = False,
    roles: Sequence[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """Return the bars of a histogram of one dimension, binned in Python.

    The bounds are split into ``n_bins`` equal bins (equal in the
    log-normalized coordinate for a continuous dimension on a log scale, so
    the real edges grow geometrically). Each bar counts the points in
    ``[start, end)`` of its shown edges, and the last bin is closed. A point
    on an edge falls into the bin above it whatever the rounding: a linear
    edge has two representations, the exact division of the bounds (such as
    0.6, as typed) and the value
    :meth:`optiseed.api.Space.from_unit_cube` generates (such as
    0.6000000000000001), and a point at either is in the bin above. The edge
    shows the shortest decimal between them. A continuous dimension compares
    its real values in both coordinates, so its points fall into the same
    bins. Each
    non-empty (bin, role) pair gives one bar;
    bars of the same bin are stacked in order of first appearance of the role.

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    dimension : int
        Dimension index.
    n_bins : int
        Number of bins (at least 1).
    unit_cube : bool, default False
        Give the bin edges in unit-cube coordinates instead of real ones.
    roles : sequence of str or None, default None
        Role of each point; ``None`` gives every point :data:`DESIGN_ROLE`.

    Returns
    -------
    list of dict
        ``{"start", "end", "base", "top", "count", "role"}`` per bar: the bin
        edges, the stacked extent ``[base, top]`` and the number of points.

    Raises
    ------
    ValueError
        If the dimension is out of range, ``n_bins`` is not positive, or
        ``roles`` does not have one entry per point.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 10.0]]), "lhs", seed=0)
    >>> [(r["start"], r["end"], r["count"]) for r in histogram_records(design, 0, 2)]
    [(0.0, 5.0, 1), (5.0, 10.0, 1)]
    >>> log = api.Space.from_parameters((api.Continuous("Re", 1e4, 1e8, scale="log"),))
    >>> design = api.sample(2, log, "lhs", seed=0)
    >>> [(round(r["start"]), round(r["end"])) for r in histogram_records(design, 0, 2)]
    [(10000, 1000000), (1000000, 100000000)]
    """
    _check_dimensions([dimension], design.space.n_dim)
    if n_bins < 1:
        raise ValueError(f"expected a positive number of bins, got {n_bins}")
    all_roles = _roles(design, roles)
    bins = _bin_indices(design, dimension, n_bins, unit_cube=unit_cube)
    edges = _bin_edges(design.space, dimension, n_bins, unit_cube=unit_cube)
    role_array = np.asarray(all_roles, dtype=object)
    base = np.zeros(n_bins, dtype=np.int64)
    records: list[dict[str, float | int | str]] = []
    for role in dict.fromkeys(all_roles):
        counts = np.bincount(bins[role_array == role], minlength=n_bins)
        for b in np.flatnonzero(counts).tolist():
            count = int(counts[b])
            records.append(
                {
                    "start": edges[b],
                    "end": edges[b + 1],
                    "base": int(base[b]),
                    "top": int(base[b]) + count,
                    "count": count,
                    "role": role,
                }
            )
        base += counts
    return records


def strata_table(
    design: PointSet,
    dimensions: Sequence[int],
    *,
    roles: Sequence[str] | None = None,
    unit_cube: bool = False,
) -> dict[str, list[str | int]]:
    """Return how the points occupy the ``n_samples`` equal strata of dimensions.

    Each dimension is split into ``n_samples`` equal strata over its bounds; a
    Latin hypercube has exactly one point in every stratum. The strata are
    those of the histograms in the same coordinates: integer and discrete
    dimensions are binned by real value, or by their unit-cube positions
    (:meth:`~optiseed.api.Space.to_unit_cube`) with ``unit_cube``. A
    continuous dimension has the same strata in both coordinates.

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    dimensions : sequence of int
        Dimension indices, in display order.
    roles : sequence of str or None, default None
        Role of each point. With more than one role, a column ``"with
        <role>"`` per role (in order of first appearance) counts the strata
        that hold at least one point of that role.
    unit_cube : bool, default False
        Whether the strata are taken in unit-cube coordinates.

    Returns
    -------
    dict
        Columns ``"dimension"`` (names), ``"strata"``, ``"one point"``,
        ``"empty"`` and ``"several points"`` (numbers of strata), then the
        role columns, if any.

    Raises
    ------
    ValueError
        If a dimension index is out of range or repeated, or ``roles`` does
        not have one entry per point.

    Examples
    --------
    >>> design = api.sample(4, api.Space([[0.0, 1.0]], ("a",)), "lhs", seed=0)
    >>> table = strata_table(design, [0])
    >>> table["one point"], table["empty"], table["several points"]
    ([4], [0], [0])
    >>> design = api.augment([[0.1]], 3, api.Space([[0.0, 1.0]], ("a",)), "gfp",
    ...                      seed=0)
    >>> table = strata_table(design, [0], roles=design_roles(design))
    >>> table["with existing"], table["with new"]
    ([1], [3])
    """
    _check_dimensions(dimensions, design.space.n_dim)
    all_roles = _roles(design, roles)
    role_names = list(dict.fromkeys(all_roles)) if len(set(all_roles)) > 1 else []
    role_array = np.asarray(all_roles, dtype=object)
    n = design.n_samples
    table: dict[str, list[str | int]] = {
        "dimension": [],
        "strata": [],
        "one point": [],
        "empty": [],
        "several points": [],
    }
    for role in role_names:
        table[f"with {role}"] = []
    for dimension in dimensions:
        bins = _bin_indices(design, dimension, n, unit_cube=unit_cube)
        counts = np.bincount(bins, minlength=n)
        table["dimension"].append(design.space.names[dimension])
        table["strata"].append(n)
        table["one point"].append(int(np.count_nonzero(counts == 1)))
        table["empty"].append(int(np.count_nonzero(counts == 0)))
        table["several points"].append(int(np.count_nonzero(counts > 1)))
        for role in role_names:
            occupied = np.unique(bins[role_array == role]).size
            table[f"with {role}"].append(int(occupied))
    return table


def scatter_matrix_spec(
    design: PointSet,
    options: MatrixOptions,
    *,
    roles: Sequence[str] | None = None,
    background: npt.ArrayLike | None = None,
    text: ChartText = DEFAULT_CHART_TEXT,
) -> Spec:
    """Return a scatter-plot matrix of the chosen dimensions.

    Row ``i`` of the matrix holds scatter plots of dimension ``j`` (x) against
    dimension ``i`` (y) for every ``j < i`` and, on the diagonal, a histogram
    of dimension ``i`` with :func:`histogram_bin_count` equal-width bins over
    its bounds, binned in Python (:func:`histogram_records`). While there is
    one bin per point, a Latin hypercube shows one point per bin. With one
    dimension the matrix is just that histogram.

    The scatter cells draw the points of :func:`scatter_indices`: all points
    unless the display budget :data:`SCATTER_MARK_BUDGET` is exceeded. The
    histograms always count all points.

    Every axis spans the bounds (or ``[0, 1]`` in unit-cube coordinates),
    on a log scale for a continuous dimension on a log scale in real
    coordinates. X
    axes are labeled on the bottom row and y axes on the first column only,
    with fixed extents so that the columns align; the histogram counts are on
    a right-hand axis of each diagonal cell (left on the first column).

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    options : MatrixOptions
        Dimensions to show, coordinates, and cell size.
    roles : sequence of str or None, default None
        Role of each point. With more than one role present, points and bars
        are colored by role, and the points also take the shape, fill and
        size of their role (existing points are larger hollow squares, new
        and selected points filled circles of at least
        :data:`PRIORITY_MIN_SIZE` and :data:`PRIORITY_MIN_OPACITY`,
        candidates smaller circles).
    background : array_like or None, default None
        Points of shape ``(n_background, n_dim)`` in real coordinates, drawn
        faintly (opacity at most :data:`CANDIDATE_OPACITY`) and small behind
        the point set in the scatter cells, with the role :data:`CANDIDATE_ROLE`. They
        use the display budget left by the point set's own points
        (:func:`background_indices`) and do not enter the histograms.
    text : ChartText, optional
        Axis, legend and tooltip titles; English by default.

    Returns
    -------
    dict
        Vega-Lite specification with a ``vconcat`` of ``hconcat`` rows.

    Raises
    ------
    ValueError
        If ``options.dimensions`` is empty, repeats an index or is out of
        range, ``roles`` does not have one entry per point, or
        ``background`` does not have one column per dimension.

    Examples
    --------
    >>> design = api.sample(4, api.Space([[0.0, 8.0]], ("a",)), "lhs", seed=1)
    >>> spec = scatter_matrix_spec(design, MatrixOptions(dimensions=(0,)))
    >>> cell = spec["vconcat"][0]["hconcat"][0]
    >>> [(r["start"], r["end"]) for r in cell["data"]["values"]]
    [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0)]
    """
    dimensions = options.dimensions
    _check_dimensions(dimensions, design.space.n_dim)
    if not dimensions:
        raise ValueError("expected at least one dimension to plot, got none")
    all_roles = _roles(design, roles)
    extra = _background(design, background)
    summary = matrix_summary(design, options, roles=all_roles, background=extra)
    cell = summary.cell_size
    k = len(dimensions)
    n_cells = _scatter_cells(options)
    indices = scatter_indices(all_roles, n_cells)
    records: list[dict[str, float | str]] = []
    opacity: Spec | None = None
    if k > 1:
        shown_extra = background_indices(extra.shape[0], n_cells, indices.size)
        columns = _field_values(
            design.space, extra[shown_extra], dimensions, options.unit_cube
        )
        # Drawn first, so the point set's own points lie on top.
        records = [
            {
                **{name: values[i] for name, values in columns.items()},
                "role": CANDIDATE_ROLE,
            }
            for i in range(shown_extra.size)
        ]
        records += point_records(
            design,
            dimensions,
            unit_cube=options.unit_cube,
            roles=all_roles,
            indices=indices,
        )
    color_roles = [CANDIDATE_ROLE] * summary.shown_background + all_roles
    color = _color_encoding(color_roles if k > 1 else all_roles, text)
    marker = marker_style(summary.shown_points + summary.shown_background)
    if color is not None and k > 1:
        opacity = _opacity_encoding(
            color["scale"]["domain"],
            marker["opacity"],
            background=summary.shown_background > 0,
        )
    # With scatter cells, their legend (stroke, fill and shape) is the one
    # legend; the histogram colors stay out of it.
    histogram_color = _bar_color(color) if color is not None and k > 1 else color
    names = design.space.names
    domains = _domains(design, options.unit_cube)
    log = set() if options.unit_cube else _log_dimensions(design.space)
    levels = _levels(design.space)
    last = k - 1

    rows: list[Spec] = []
    for i, row_dim in enumerate(dimensions):
        cells: list[Spec] = []
        for j, column_dim in enumerate(dimensions[: i + 1]):
            x_axis = _x_axis(names[column_dim] if i == last else None)
            labels = levels[column_dim]
            if i == j and labels is not None:
                cells.append(
                    _frequency_cell(
                        frequency_records(design, column_dim, roles=all_roles),
                        labels,
                        title=names[column_dim],
                        x_axis=x_axis,
                        first_column=j == 0,
                        size=cell,
                        color=histogram_color,
                        text=text,
                    )
                )
            elif i == j:
                cells.append(
                    _histogram_cell(
                        histogram_records(
                            design,
                            column_dim,
                            summary.histogram_bins,
                            unit_cube=options.unit_cube,
                            roles=all_roles,
                        ),
                        domains[column_dim],
                        x_axis=x_axis,
                        first_column=j == 0,
                        size=cell,
                        color=histogram_color,
                        text=text,
                        log=column_dim in log,
                    )
                )
            else:
                cells.append(
                    _scatter_cell(
                        column_dim,
                        row_dim,
                        domains,
                        names,
                        x_axis=x_axis,
                        y_axis=_y_axis(names[row_dim] if j == 0 else None, j == 0),
                        size=cell,
                        marker=marker,
                        color=color,
                        opacity=opacity,
                        levels=levels,
                        log=log,
                    )
                )
        # "flush" keeps columns aligned whatever the width of axis titles.
        rows.append({"hconcat": cells, "spacing": _SPACING, "bounds": "flush"})
    return {
        "data": {"values": records},
        "vconcat": rows,
        "spacing": _SPACING,
    }


def nearest_neighbor_distances(
    points: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Return the Euclidean distance from each point to its nearest other point.

    The distances come from a k-d tree (``scipy.spatial.KDTree``), which
    computes them from coordinate differences: they are exact up to rounding
    of each difference (a separation of ``1e-9`` is preserved and duplicate
    points give exactly ``0``), and memory grows linearly with the number of
    points.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with ``n_samples >= 2``.

    Returns
    -------
    numpy.ndarray
        Distances of shape ``(n_samples,)``.

    Raises
    ------
    ValueError
        If ``points`` is not two-dimensional or has fewer than two rows.

    Examples
    --------
    >>> nearest_neighbor_distances([[0.0, 0.0], [0.0, 1.0], [0.0, 3.0]]).tolist()
    [1.0, 1.0, 2.0]
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2:
        raise ValueError(
            "expected points of shape (n_samples, n_dim) with n_samples >= 2, "
            f"got {array.shape}"
        )
    # The nearest of k=2 neighbors is the point itself (or a duplicate of
    # it, at distance 0 too); the second is its nearest other point.
    distances, _ = KDTree(array).query(array, k=2)
    result: npt.NDArray[np.float64] = np.asarray(distances[:, 1], dtype=np.float64)
    return result


def nearest_neighbor_spec(
    design: PointSet,
    *,
    roles: Sequence[str] | None = None,
    text: ChartText = DEFAULT_CHART_TEXT,
) -> Spec | None:
    """Return a histogram of nearest-neighbor distances in the unit cube.

    For every point, the Euclidean distance to its nearest other point is
    computed in unit-cube coordinates. In a mixed space it is the distance
    of the quality report instead (:func:`mixed_distance_coordinates`). A
    narrow distribution means the points have similar local spacing; a long
    tail toward zero shows clustered points. A narrow distribution does not
    imply full coverage (evenly spaced clusters can leave large holes): the
    covering radius of the quality report measures that.

    Parameters
    ----------
    design : PointSet
        Generated design, or another point set.
    roles : sequence of str or None, default None
        Role of each point; bars are colored by role when more than one role
        is present.
    text : ChartText, optional
        Axis and legend titles; English by default.

    Returns
    -------
    dict or None
        Vega-Lite specification, or ``None`` for fewer than two points.

    Raises
    ------
    ValueError
        If ``roles`` does not have one entry per point.

    Examples
    --------
    >>> design = api.sample(1, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> nearest_neighbor_spec(design) is None
    True
    """
    all_roles = _roles(design, roles)
    if design.n_samples < 2:
        return None
    mixed = any(not isinstance(p, api.Continuous) for p in design.space.parameters)
    distances = nearest_neighbor_distances(
        mixed_distance_coordinates(design.space, design.points)
        if mixed
        else design.space.to_unit_cube(design.points)
    )
    title = text.nearest_neighbor_mixed if mixed else text.nearest_neighbor
    records = [
        {"distance": distance, "role": role}
        for distance, role in zip(distances.tolist(), all_roles, strict=True)
    ]
    encoding: Spec = {
        "x": {
            "field": "distance",
            "type": "quantitative",
            "bin": {"maxbins": NN_MAX_BINS, "extent": [0.0, float(distances.max())]},
            "title": title,
        },
        "y": {"aggregate": "count", "type": "quantitative", "title": text.points},
    }
    color = _color_encoding(all_roles, text)
    spec: Spec = {}
    if color is not None:
        encoding["color"] = color
        label = role_label_expression("datum.role", text.roles)
        if label is not None:
            # Spelled out, so that the tooltip shows the role's label.
            spec["transform"] = [{"calculate": label, "as": _ROLE_LABEL_FIELD}]
            encoding["tooltip"] = [
                {
                    "field": "distance",
                    "type": "quantitative",
                    "bin": encoding["x"]["bin"],
                    "title": title,
                },
                {"aggregate": "count", "type": "quantitative", "title": text.points},
                {"field": _ROLE_LABEL_FIELD, "type": "nominal", "title": text.role},
            ]
    return {
        **spec,
        "data": {"values": records},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": encoding,
        "width": 480,
        "height": 220,
    }


def comparison_shown_points(n_points: int, n_panels: int) -> int:
    """Return how many points each scatter panel of :func:`comparison_spec` draws.

    The panels share the display budget :data:`SCATTER_MARK_BUDGET`, as the
    cells of the scatter-plot matrix do (:func:`scatter_indices`).

    Parameters
    ----------
    n_points : int
        Number of points of each design.
    n_panels : int
        Number of panels (designs).

    Returns
    -------
    int
        ``n_points``, or about ``SCATTER_MARK_BUDGET // n_panels`` when that
        is smaller.

    Examples
    --------
    >>> comparison_shown_points(100, 5)
    100
    >>> comparison_shown_points(10_000, 5)
    6000
    """
    return int(scatter_indices([DESIGN_ROLE] * n_points, max(n_panels, 1)).size)


def comparison_spec(
    designs: Sequence[api.Design],
    dimensions: Sequence[int],
    *,
    unit_cube: bool = False,
    titles: Sequence[str] | None = None,
    cell_size: int = COMPARISON_CELL,
    text: ChartText = DEFAULT_CHART_TEXT,
) -> Spec:
    """Return one panel per design side by side, for comparing methods.

    With two dimensions each panel is a scatter plot of ``dimensions[0]``
    (x) against ``dimensions[1]`` (y), drawing the points of
    :func:`scatter_indices` with the display budget shared by all panels
    (:func:`comparison_shown_points`). With one dimension each panel is a
    histogram of that dimension over its bounds, with
    :func:`histogram_bin_count` bins counted in Python from all points (a
    frequency bar chart for a categorical or boolean dimension). Every
    panel spans the bounds (or ``[0, 1]`` in unit-cube coordinates), so the
    panels share their scales; histogram panels also share one count axis from
    zero to the largest bin count of any panel, with integer ticks. Panels
    wrap after :data:`COMPARISON_COLUMNS`.

    Parameters
    ----------
    designs : sequence of Design
        Designs on the same space, at least one.
    dimensions : sequence of int
        One dimension index, or two distinct ones.
    unit_cube : bool, default False
        Show unit-cube coordinates instead of the real coordinates.
    titles : sequence of str or None, default None
        Panel titles, one per design; ``None`` uses each design's method.
    cell_size : int, default COMPARISON_CELL
        Width and height of one panel in pixels.
    text : ChartText, optional
        Axis and tooltip titles; English by default.

    Returns
    -------
    dict
        Vega-Lite specification with a ``vconcat`` of rows, each an
        ``hconcat`` of up to :data:`COMPARISON_COLUMNS` panels; each panel
        carries its own data.

    Raises
    ------
    ValueError
        If there is no design, the designs have different spaces, the number
        of titles differs from the number of designs, or ``dimensions`` does
        not hold one or two distinct valid indices.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0], [0.0, 2.0]], ("a", "b"))
    >>> designs = [api.sample(4, space, m, seed=0) for m in ("sobol", "lhs")]
    >>> spec = comparison_spec(designs, (0, 1))
    >>> [[panel["title"] for panel in row["hconcat"]] for row in spec["vconcat"]]
    [['sobol', 'lhs']]
    >>> spec["vconcat"][0]["hconcat"][1]["encoding"]["y"]["field"]
    'd1'
    >>> comparison_spec(designs, (1,))["vconcat"][0]["hconcat"][0]["mark"]["type"]
    'rect'
    """
    if not designs:
        raise ValueError("expected at least one design to compare, got none")
    space = designs[0].space
    for design in designs[1:]:
        if design.space != space:
            raise ValueError(
                "expected designs on the same space, got spaces with bounds "
                f"{space.bounds.tolist()} and {design.space.bounds.tolist()}"
            )
    labels = [design.method for design in designs] if titles is None else titles
    if len(labels) != len(designs):
        raise ValueError(
            f"expected one title per design ({len(designs)}), got {len(labels)}"
        )
    if len(dimensions) not in (1, 2):
        raise ValueError(
            f"expected one or two dimensions to plot, got {len(dimensions)}"
        )
    _check_dimensions(dimensions, space.n_dim)
    if isinstance(cell_size, bool) or not isinstance(cell_size, int) or cell_size < 1:
        raise ValueError(f"expected a positive int cell size, got {cell_size!r}")

    domains = _domains(designs[0], unit_cube)
    log = set() if unit_cube else _log_dimensions(space)
    levels = _levels(space)
    names = space.names
    histograms: list[list[dict[str, float | int | str]]] = []
    if len(dimensions) == 1:
        for design in designs:
            if levels[dimensions[0]] is not None:
                histograms.append(frequency_records(design, dimensions[0]))
                continue
            n_bins = histogram_bin_count(design.n_samples, cell_size)
            histograms.append(
                histogram_records(design, dimensions[0], n_bins, unit_cube=unit_cube)
            )
    # One count scale for every histogram panel, so the bars compare.
    count_max = max(
        (int(record["top"]) for records in histograms for record in records),
        default=1,
    )
    panels: list[Spec] = []
    for position, (design, title) in enumerate(zip(designs, labels, strict=True)):
        if len(dimensions) == 1:
            (dimension,) = dimensions
            dimension_levels = levels[dimension]
            if dimension_levels is not None:
                panel = _frequency_cell(
                    histograms[position],
                    dimension_levels,
                    title=names[dimension],
                    x_axis=_x_axis(names[dimension]),
                    first_column=True,
                    size=cell_size,
                    color=None,
                    count_max=count_max,
                    text=text,
                )
            else:
                panel = _histogram_cell(
                    histograms[position],
                    domains[dimension],
                    x_axis=_x_axis(names[dimension]),
                    first_column=True,
                    size=cell_size,
                    color=None,
                    count_max=count_max,
                    text=text,
                    log=dimension in log,
                )
        else:
            x_dim, y_dim = dimensions
            indices = scatter_indices([DESIGN_ROLE] * design.n_samples, len(designs))
            panel = _scatter_cell(
                x_dim,
                y_dim,
                domains,
                names,
                x_axis=_x_axis(names[x_dim]),
                y_axis=_y_axis(names[y_dim], True),
                size=cell_size,
                marker=marker_style(int(indices.size)),
                color=None,
                levels=levels,
                log=log,
            )
            panel["data"] = {
                "values": point_records(
                    design, dimensions, unit_cube=unit_cube, indices=indices
                )
            }
        panel["title"] = title
        panels.append(panel)
    # Rows of an explicit vconcat of hconcat: the Vega-Embed bundled with
    # Streamlit (1.68) does not recognize a wrapped ``concat`` spec without
    # ``$schema`` as Vega-Lite and draws an empty chart.
    rows = [
        {"hconcat": panels[start : start + COMPARISON_COLUMNS], "spacing": 2 * _SPACING}
        for start in range(0, len(panels), COMPARISON_COLUMNS)
    ]
    return {"vconcat": rows, "spacing": 2 * _SPACING}


def _check_dimensions(dimensions: Sequence[int], n_dim: int) -> None:
    for dimension in dimensions:
        if not 0 <= dimension < n_dim:
            raise ValueError(
                f"expected dimension indices in [0, {n_dim}), got {dimension}"
            )
    if len(set(dimensions)) != len(dimensions):
        raise ValueError(f"expected distinct dimension indices, got {dimensions}")


def _roles(design: PointSet, roles: Sequence[str] | None) -> list[str]:
    if roles is None:
        return [DESIGN_ROLE] * design.n_samples
    if len(roles) != design.n_samples:
        raise ValueError(
            f"expected one role per point ({design.n_samples}), got {len(roles)}"
        )
    return list(roles)


#: Widest run of approximate thresholds near one value that is evaluated
#: exactly per value; wider runs evaluate every threshold exactly.
_EXACT_WINDOW: Final[int] = 64


def _bin_indices(
    design: PointSet, dimension: int, n_bins: int, *, unit_cube: bool = True
) -> npt.NDArray[np.intp]:
    """Return the bin of every point among ``n_bins`` equal bins of a dimension.

    A point on an edge falls into the bin above it, and the last bin is
    closed. Integer and discrete levels in unit-cube coordinates are compared
    with the edges ``b / n_bins``. Otherwise the real values are compared with
    the thresholds of :func:`_real_thresholds`, also for a continuous
    dimension in unit-cube coordinates, so its points land in the same bins
    in both coordinates (normalizing a value back to the unit cube can round
    a point on an edge, such as unit coordinate 0.75, just below it).

    The comparison is vectorized (:func:`_real_bin_indices`), so its cost
    stays linear in the number of points even with one bin per point.
    """
    space = design.space
    parameter = space.parameters[dimension]
    if unit_cube and not isinstance(parameter, api.Continuous):
        # Integer and discrete levels at the centers of their unit-cube bins,
        # against the correctly rounded edges b / n_bins.
        values = space.to_unit_cube(design.points)[:, dimension]
        bins = _real_bin_indices(None, 0.0, 1.0, n_bins, values)
    else:
        values = np.asarray(design.points, dtype=np.float64)[:, dimension]
        lo, hi = (float(bound) for bound in space.bounds[dimension])
        bins = _real_bin_indices(parameter, lo, hi, n_bins, values)
    return np.clip(bins, 0, n_bins - 1).astype(np.intp)


def _real_bin_indices(
    parameter: object,
    lo: float,
    hi: float,
    n_bins: int,
    values: npt.NDArray[np.float64],
) -> npt.NDArray[np.intp]:
    """Return ``searchsorted(thresholds, values, "right") - 1`` (unclipped).

    ``thresholds`` are those of :func:`_real_thresholds` for ``parameter``
    over the bounds ``[lo, hi]`` (``None`` for plain divisions). A log dimension
    compares the values with all of them. Otherwise the position of each
    value among the equal bins is computed arithmetically; only the edges
    within a few units in the last place of a value are evaluated exactly.
    """
    if _is_log(parameter):
        thresholds = _real_thresholds(parameter, lo, hi, n_bins)
        return np.searchsorted(thresholds, values, side="right") - 1
    # Every threshold lies within ``margin`` of the exact division
    # lo + (hi - lo) * k / n_bins: the correctly rounded division within half
    # a unit in the last place of max(|lo|, |hi|), the generated value within
    # a few.
    margin = 64.0 * float(np.spacing(max(abs(lo), abs(hi))))
    scale = 1.0 if np.isfinite(hi - lo) else 0.5  # halving keeps hi - lo finite
    width = hi * scale - lo * scale
    with np.errstate(under="ignore"):
        position = np.clip(
            (values * scale - lo * scale) / width * n_bins, -1, n_bins + 1
        )
        slack = margin * scale / width * n_bins + 1e-13 * (np.abs(position) + n_bins)
    # Thresholds 0 .. first - 1 are at most the value, and thresholds from
    # last on are above it.
    first = np.clip(np.floor(position - slack).astype(np.intp) + 1, 0, n_bins + 1)
    last = np.clip(np.floor(position + slack).astype(np.intp) + 1, 0, n_bins + 1)
    bins = first - 1
    near = np.flatnonzero(last > first)
    if near.size == 0:
        return bins
    run = int((last[near] - first[near]).max())
    if run > _EXACT_WINDOW:
        # Bins narrower than the rounding error of the bounds: evaluate every
        # threshold exactly.
        exact = _real_thresholds(parameter, lo, hi, n_bins)
        return np.searchsorted(exact, values, side="right") - 1
    window = first[near, None] + np.arange(run)
    inside = window < last[near, None]
    ks = np.unique(window[inside])
    thresholds = np.zeros(n_bins + 1, dtype=np.float64)
    thresholds[ks] = _real_thresholds(parameter, lo, hi, n_bins, ks)
    below = (thresholds[np.where(inside, window, 0)] <= values[near, None]) & inside
    bins[near] += np.count_nonzero(below, axis=1)
    return bins


def _real_thresholds(
    parameter: object,
    lo: float,
    hi: float,
    n_bins: int,
    ks: npt.NDArray[np.intp] | None = None,
) -> npt.NDArray[np.float64]:
    """Return the real thresholds of the edges ``ks`` (default: all).

    A value at or above threshold ``k`` lies in bin ``k`` or above. The
    threshold of a linear continuous edge is the lower of its two
    representations: the correctly rounded exact division
    ``lo + (hi - lo) * k / n_bins`` (a round value users type, such as 0.6
    for ``[-1, 1]`` in five bins) and the value
    :meth:`optiseed.api.Space.from_unit_cube` maps ``k / n_bins`` to (where
    generated points lie; one unit in the last place away, such as
    0.6000000000000001), so a point equal to either is in the bin above. A
    log edge is the generated value; an integer or discrete edge (or any edge
    for ``parameter=None``) is the exact division.
    """
    if ks is None:
        ks = np.arange(n_bins + 1)
    generated = _generated_edges(parameter, n_bins, ks)
    if generated is not None and _is_log(parameter):
        return generated
    divisions = np.asarray(_exact_divisions(lo, hi, n_bins, ks), dtype=np.float64)
    if generated is None:
        return divisions
    return np.fmin(generated, divisions)


def _is_log(parameter: object) -> bool:
    return isinstance(parameter, api.Continuous) and parameter.scale == "log"


def _generated_edges(
    parameter: object, n_bins: int, ks: npt.NDArray[np.intp]
) -> npt.NDArray[np.float64] | None:
    """Return the real values of the unit-cube edges ``ks / n_bins``.

    These are the values :meth:`optiseed.api.Space.from_unit_cube` generates
    for a continuous parameter; ``None`` for an integer or discrete one.
    """
    if not isinstance(parameter, api.Continuous):
        return None
    unit = (np.asarray(ks, dtype=np.float64) / n_bins)[:, None]
    space = api.Space.from_parameters((parameter,))
    edges: npt.NDArray[np.float64] = space.from_unit_cube(unit)[:, 0]
    return edges


def _exact_divisions(
    lo: float, hi: float, n_bins: int, ks: Iterable[int]
) -> list[float]:
    """Return ``lo + (hi - lo) * k / n_bins`` correctly rounded for each ``k``.

    The bounds are binary fractions with a common power-of-two denominator,
    and Python's integer true division is correctly rounded, so the result is
    exact up to its final rounding and never overflows for finite bounds.
    """
    p_lo, q_lo = lo.as_integer_ratio()
    p_hi, q_hi = hi.as_integer_ratio()
    q = max(q_lo, q_hi)
    a, b = p_lo * (q // q_lo), p_hi * (q // q_hi)
    denominator = q * n_bins
    return [(a * n_bins + (b - a) * int(k)) / denominator for k in ks]


def _bin_edges(
    space: api.Space, dimension: int, n_bins: int, *, unit_cube: bool
) -> list[float]:
    """Return the ``n_bins + 1`` shown edges of the equal bins of a dimension.

    Unit-cube edges are ``b / n_bins``. The real edges are the thresholds of
    :func:`_real_thresholds` (with the exact bounds), except that a linear
    continuous edge shows the shortest decimal between its two
    representations, every value of which is in the bin above: 0.6 rather
    than 0.6000000000000001 for ``[-1, 1]`` in five bins, and -0.5 and 5.1
    rather than -0.4999999999999998 and 5.1000000000000005 for
    ``[-3.3, 7.9]`` in four. Log edges are geometric. The edges never
    overflow, even for large finite bounds such as ``[0, 1e308]``.
    """
    if unit_cube:
        return [b / n_bins for b in range(n_bins + 1)]
    parameter = space.parameters[dimension]
    lo, hi = (float(bound) for bound in space.bounds[dimension])
    if not isinstance(parameter, api.Continuous) or _is_log(parameter):
        edges: list[float] = _real_thresholds(parameter, lo, hi, n_bins).tolist()
        return edges
    ks = np.arange(n_bins + 1)
    generated = _generated_edges(parameter, n_bins, ks)
    assert generated is not None
    divisions = _exact_divisions(lo, hi, n_bins, ks)
    return [
        _shortest_between(min(g, d), max(g, d))
        for g, d in zip(generated.tolist(), divisions, strict=True)
    ]


def _shortest_between(low: float, high: float) -> float:
    """Return the float of fewest significant decimal digits in ``[low, high]``.

    Examples
    --------
    >>> _shortest_between(5.099999999999999, 5.1000000000000005)
    5.1
    >>> _shortest_between(0.6, 0.6000000000000001)
    0.6
    >>> _shortest_between(0.1 + 0.2, 0.1 + 0.2)
    0.30000000000000004
    """
    exact = decimal.Decimal(low)
    for digits in range(1, 17):
        context = decimal.Context(prec=digits, rounding=decimal.ROUND_CEILING)
        candidate = float(context.plus(exact))  # smallest such decimal >= low
        if candidate <= high:
            return candidate
    return low  # needs all 17 digits


def _log_dimensions(space: api.Space) -> set[int]:
    """Return the indices of the continuous dimensions on a log scale."""
    return {
        d
        for d, p in enumerate(space.parameters)
        if isinstance(p, api.Continuous) and p.scale == "log"
    }


def _scale(domain: tuple[float, float], log: bool) -> Spec:
    """Return a quantitative position scale over ``domain``, linear or log."""
    lo, hi = domain
    if log:
        # Vega-Lite 6 drops "zero" from a log scale with a warning.
        return {"type": "log", "domain": [lo, hi], "nice": False}
    return {"domain": [lo, hi], "nice": False, "zero": False}


def _domains(design: PointSet, unit_cube: bool) -> list[tuple[float, float]]:
    if unit_cube:
        return [(0.0, 1.0)] * design.space.n_dim
    return [(float(lo), float(hi)) for lo, hi in design.space.bounds]


def _color_encoding(roles: Sequence[str], text: ChartText) -> Spec | None:
    present = list(dict.fromkeys(roles))
    if len(present) < 2:
        return None
    colors = [
        ROLE_COLORS.get(role, _FALLBACK_COLORS[position % len(_FALLBACK_COLORS)])
        for position, role in enumerate(present)
    ]
    # Fixed symbols: the legend shows color and shape only.
    legend: Spec = {
        "orient": "top",
        "symbolSize": _LEGEND_SYMBOL_SIZE,
        "symbolOpacity": 1,
    }
    label = role_label_expression("datum.label", text.roles)
    if label is not None:
        legend["labelExpr"] = label
    return {
        "field": "role",
        "type": "nominal",
        "title": text.points,
        "scale": {"domain": present, "range": colors},
        "legend": legend,
    }


def role_label_expression(value: str, labels: Mapping[str, str]) -> str | None:
    """Return a Vega expression showing a role id as its label.

    Parameters
    ----------
    value : str
        Vega expression of the role id, such as ``"datum.role"``.
    labels : Mapping of str to str
        Label of each role id (:attr:`ChartText.roles`).

    Returns
    -------
    str or None
        An expression evaluating to the label of the role, or to the role
        itself when it has no label; ``None`` when no role has a label
        other than itself.

    Examples
    --------
    >>> print(role_label_expression("datum.role", {"new": "new"}))
    None
    >>> role_label_expression("datum.role", {"new": "新しい点"})
    'datum.role === "new" ? "新しい点" : datum.role'
    """
    expression = value
    for role, label in reversed(list(labels.items())):
        if label != role:
            expression = (
                f"{value} === {json.dumps(role, ensure_ascii=False)} ? "
                f"{json.dumps(label, ensure_ascii=False)} : {expression}"
            )
    return None if expression == value else expression


def _bar_color(color: Spec) -> Spec:
    """Return histogram bar colors that stay out of the scatter legend.

    Vega-Lite merges legends whose scales have equal domains, even across
    fields and channels. The histograms' ``color`` legend, merged into the
    scatter cells' stroke, fill and shape legend, would fill the hollow
    symbols (and a disabled one would hide the merged legend). The bars
    therefore color a prefixed copy of the role, with the same colors and
    no legend.
    """
    return {
        "field": _BAR_FIELD,
        "type": "nominal",
        "title": color["title"],
        "scale": {
            "domain": [f"{_BAR_PREFIX}{role}" for role in color["scale"]["domain"]],
            "range": color["scale"]["range"],
        },
        "legend": None,
    }


def _bar_description(text: ChartText, role: str, *, level: str | None = None) -> str:
    """Return a Vega expression describing a histogram bar for screen readers.

    It replaces Vega-Lite's default description, which lists every encoded
    field and so would show the prefixed role of :func:`_bar_color`. With
    ``level`` (the dimension's title), it describes a frequency bar by its
    level instead of its range.
    """

    def title(value: str) -> str:
        return json.dumps(f"{value}: ", ensure_ascii=False)

    if level is not None:
        return (
            f"{title(text.role)} + {role} + "
            f"', ' + {title(level)} + datum.level + "
            f"', ' + {title(text.points)} + datum.count"
        )
    return (
        f"{title(text.role)} + {role} + "
        f"', ' + {title(text.start)} + format(datum.start, '.4~g') + "
        f"', ' + {title(text.end)} + format(datum.end, '.4~g') + "
        f"', ' + {title(text.points)} + datum.count"
    )


def _emphasis_domain(roles: Sequence[str]) -> list[str]:
    return [f"{_EMPHASIS_PREFIX}{role}" for role in roles]


def _opacity_encoding(
    roles: Sequence[str], opacity: float, *, background: bool
) -> Spec:
    """Opacity by role: candidates faint, existing points at full emphasis.

    The point set's other roles keep ``opacity`` (from :func:`marker_style`),
    at least :data:`PRIORITY_MIN_OPACITY` for new and selected points, unless
    background points are drawn, when they are emphasized too.
    """

    def role_opacity(role: str) -> float:
        if role == CANDIDATE_ROLE:
            return min(opacity, CANDIDATE_OPACITY)
        if role == EXISTING_ROLE or background:
            return FOREGROUND_OPACITY
        if role in PRIORITY_ROLES:
            return max(opacity, PRIORITY_MIN_OPACITY)
        return opacity

    return {
        "field": _EMPHASIS_FIELD,
        "type": "nominal",
        "scale": {
            "type": "ordinal",
            "domain": _emphasis_domain(roles),
            "range": [role_opacity(role) for role in roles],
        },
        "legend": None,
    }


def _x_axis(title: str | None) -> Spec:
    if title is None:
        return {"title": None, "labels": False, "ticks": False}
    return {"title": title, "labelOverlap": True, "titleLimit": _TITLE_LIMIT}


def _y_axis(title: str | None, labeled: bool, *, orient: str = "left") -> Spec:
    if not labeled:
        return {
            "title": None,
            "labels": False,
            "ticks": False,
            "minExtent": 0,
            "maxExtent": 0,
        }
    return {
        "title": title,
        "orient": orient,
        "minExtent": _AXIS_EXTENT,
        "maxExtent": _AXIS_EXTENT,
        "labelLimit": _AXIS_EXTENT - 8,
        "labelOverlap": True,
        "titleLimit": _TITLE_LIMIT,
    }


def _histogram_cell(
    records: list[dict[str, float | int | str]],
    domain: tuple[float, float],
    *,
    x_axis: Spec,
    first_column: bool,
    size: int,
    color: Spec | None,
    count_max: int | None = None,
    text: ChartText,
    log: bool = False,
) -> Spec:
    scale = _scale(domain, log)
    y_axis = _y_axis(
        text.count if first_column else None,
        True,
        orient="left" if first_column else "right",
    )
    # Integer counts: never more ticks than the largest count.
    if count_max is None:
        top = max((int(record["top"]) for record in records), default=1)
        y_scale: Spec = {"domainMin": 0}
    else:
        # A fixed count domain shared with other panels.
        top = max(count_max, 1)
        y_scale = {"domain": [0, top], "nice": False, "zero": True}
    y_axis.update({"tickMinStep": 1, "tickCount": min(top, 5), "format": "d"})
    encoding: Spec = {
        "x": {"field": "start", "type": "quantitative", "scale": scale, "axis": x_axis},
        "x2": {"field": "end"},
        "y": {
            "field": "base",
            "type": "quantitative",
            "scale": y_scale,
            "axis": y_axis,
        },
        "y2": {"field": "top"},
        "tooltip": [
            {"field": "start", "type": "quantitative", "title": text.start},
            {"field": "end", "type": "quantitative", "title": text.end},
            {"field": "count", "type": "quantitative", "title": text.points},
            {"field": "role", "type": "nominal", "title": text.role},
        ],
    }
    cell: Spec = {}
    label = role_label_expression("datum.role", text.roles)
    if label is not None:
        cell["transform"] = [{"calculate": label, "as": _ROLE_LABEL_FIELD}]
        encoding["tooltip"][-1]["field"] = _ROLE_LABEL_FIELD
    if color is not None:
        encoding["color"] = color
        if color["field"] == _BAR_FIELD:
            cell.setdefault("transform", []).extend(
                [
                    {"calculate": f"'{_BAR_PREFIX}' + datum.role", "as": _BAR_FIELD},
                    {
                        "calculate": _bar_description(
                            text,
                            # The translated role computed above, if any.
                            f"datum.{_ROLE_LABEL_FIELD}" if label else "datum.role",
                        ),
                        "as": _DESCRIPTION_FIELD,
                    },
                ]
            )
            encoding["description"] = {"field": _DESCRIPTION_FIELD, "type": "nominal"}
    # Thin separators: histogram_bin_count keeps every bin at least
    # MIN_BIN_WIDTH pixels wide, enough to keep its fill.
    mark: Spec = {"type": "rect", "stroke": "white", "strokeWidth": 0.5}
    return {
        **cell,
        "data": {"values": records},
        "mark": mark,
        "encoding": encoding,
        "width": size,
        "height": size,
    }


def _levels(space: api.Space) -> list[list[str] | None]:
    return [level_labels(parameter) for parameter in space.parameters]


def _frequency_cell(
    records: list[dict[str, float | int | str]],
    labels: list[str],
    *,
    title: str,
    x_axis: Spec,
    first_column: bool,
    size: int,
    color: Spec | None,
    count_max: int | None = None,
    text: ChartText,
) -> Spec:
    """Return a frequency bar chart of a nominal dimension (levels in order)."""
    cell = _histogram_cell(
        records,
        (0.0, 1.0),
        x_axis=x_axis,
        first_column=first_column,
        size=size,
        color=color,
        count_max=count_max,
        text=text,
    )
    encoding = cell["encoding"]
    encoding["x"] = {
        "field": "level",
        "type": "ordinal",
        "scale": {"domain": labels},
        "axis": x_axis,
    }
    del encoding["x2"]
    encoding["tooltip"] = [
        {"field": "level", "type": "nominal", "title": title},
        *encoding["tooltip"][2:],
    ]
    for step in cell.get("transform", []):
        if step.get("as") == _DESCRIPTION_FIELD:
            # Describe the bar by its level: it has no start or end.
            role = "datum.role"
            if any(s.get("as") == _ROLE_LABEL_FIELD for s in cell["transform"]):
                role = f"datum.{_ROLE_LABEL_FIELD}"
            step["calculate"] = _bar_description(text, role, level=title)
    cell["mark"] = {"type": "bar", "stroke": "white", "strokeWidth": 0.5}
    return cell


def _role_size(role: str, size: float) -> float:
    area = size * ROLE_SIZE_FACTORS.get(role, 1.0)
    return max(area, PRIORITY_MIN_SIZE) if role in PRIORITY_ROLES else area


def _scatter_cell(
    x_dim: int,
    y_dim: int,
    domains: Sequence[tuple[float, float]],
    names: Sequence[str],
    *,
    x_axis: Spec,
    y_axis: Spec,
    size: int,
    marker: dict[str, float],
    color: Spec | None,
    opacity: Spec | None = None,
    levels: Sequence[list[str] | None] | None = None,
    log: Set[int] = frozenset(),
) -> Spec:
    encoding: Spec = {}
    kinds: dict[int, str] = {}
    for channel, dimension, axis in (("x", x_dim, x_axis), ("y", y_dim, y_axis)):
        labels = None if levels is None else levels[dimension]
        if labels is not None:
            # Levels in declaration order, evenly spaced.
            kinds[dimension] = "nominal"
            encoding[channel] = {
                "field": field_name(dimension),
                "type": "ordinal",
                "scale": {"domain": labels},
                "axis": axis,
            }
            continue
        kinds[dimension] = "quantitative"
        encoding[channel] = {
            "field": field_name(dimension),
            "type": "quantitative",
            "scale": _scale(domains[dimension], dimension in log),
            "axis": axis,
        }
    encoding["tooltip"] = [
        {"field": field_name(d), "type": kinds[d], "title": title}
        for d, title in ((x_dim, names[x_dim]), (y_dim, names[y_dim]))
    ]
    mark: Spec = {"type": "circle", **marker}
    if color is not None:
        # Outlined point marks take a stroke, a fill, a shape and a size per
        # role: hollow roles get a transparent fill and an outline, the
        # others a fill and no outline. The stroke, fill and shape legends
        # share the role field, title and domain, so Vega-Lite merges them
        # into one legend that draws each role's marker. The channels are
        # not ``color``: in the matrix, the histograms' ``color`` legend
        # (filled bars) would merge in and fill the hollow symbols, so the
        # histograms there show no legend of their own.
        domain = color["scale"]["domain"]
        colors = color["scale"]["range"]
        # Legend outlines as thin as the markers', so the hollow square
        # reads as hollow.
        legend = {**color["legend"], "symbolStrokeWidth": HOLLOW_STROKE_WIDTH}

        def by_role(values: list[str]) -> Spec:
            return {
                "field": "role",
                "type": "nominal",
                "title": color["title"],
                "scale": {"domain": domain, "range": values},
                "legend": legend,
            }

        encoding["stroke"] = by_role(list(colors))
        encoding["fill"] = by_role(
            [
                "transparent" if role in HOLLOW_ROLES else role_color
                for role, role_color in zip(domain, colors, strict=True)
            ]
        )
        shapes = [ROLE_SHAPES.get(role, "circle") for role in domain]
        encoding["shape"] = by_role(shapes)
        encoding["strokeWidth"] = {
            "field": _EMPHASIS_FIELD,
            "type": "nominal",
            "scale": {
                "type": "ordinal",
                "domain": _emphasis_domain(domain),
                "range": [
                    HOLLOW_STROKE_WIDTH if role in HOLLOW_ROLES else 0.0
                    for role in domain
                ],
            },
            "legend": None,
        }
        encoding["size"] = {
            "field": _EMPHASIS_FIELD,
            "type": "nominal",
            # An explicit ordinal scale maps the domain to the range one to
            # one; Vega-Lite's default point scale for size interpolates it.
            "scale": {
                "type": "ordinal",
                "domain": _emphasis_domain(domain),
                "range": [_role_size(role, marker["size"]) for role in domain],
            },
            "legend": None,
        }
        mark = {"type": "point", "filled": False, "opacity": marker["opacity"]}
    if opacity is not None:
        encoding["opacity"] = opacity
    cell: Spec = {}
    if color is not None or opacity is not None:
        # Size, outline width and opacity use a prefixed copy of the role,
        # with a domain distinct from the legend domain: Vega-Lite merges legends
        # with equal domains, and would otherwise draw the legend symbols
        # with the size and opacity of each role (the faint, small candidate
        # symbol all but disappears).
        cell["transform"] = [
            {"calculate": f"'{_EMPHASIS_PREFIX}' + datum.role", "as": _EMPHASIS_FIELD}
        ]
    return {
        **cell,
        "mark": mark,
        "encoding": encoding,
        "width": size,
        "height": size,
    }
