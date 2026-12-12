"""Vega-Lite chart specifications of a design, for the GUI results area.

Every function here is pure: it builds a Vega-Lite specification as a plain
``dict`` (the data inlined as ``{"values": [...]}``) that the Streamlit page
renders with ``st.vega_lite_chart``. Neither Streamlit nor Altair is imported,
and the library is used only through :mod:`optiseed.api`.

Dimension names may contain characters that Vega-Lite parses in field names
(``.``, ``:``, ``[``, spaces), so the data uses fixed field names ``d0``,
``d1``, ... (by dimension index) and shows the names only as axis titles.

Every record carries a ``role`` field. All points of a generated design have
the role :data:`DESIGN_ROLE`; the charts colour points by role only when more
than one role is present.

Examples
--------
>>> design = api.sample(4, api.Space([[0.0, 1.0], [0.0, 2.0]], ("a", "b")),
...                     "lhs", seed=0)
>>> spec = scatter_matrix_spec(design, MatrixOptions(dimensions=(0, 1)))
>>> [len(row["hconcat"]) for row in spec["vconcat"]]
[1, 2]
>>> nearest_neighbor_spec(design)["mark"]["type"]
'bar'
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from optiseed import api

DESIGN_ROLE: Final[str] = "design"
"""Role of the points of a generated design."""

MAX_DEFAULT_DIMENSIONS: Final[int] = 6
"""Number of dimensions shown in the scatter-plot matrix by default."""

NN_MAX_BINS: Final[int] = 30
"""Maximum number of bins of the nearest-neighbour distance histogram."""

_CHUNK_ELEMENTS: Final[int] = 4_000_000
"""Distance-matrix entries per chunk (32 MB of ``float64``)."""

_SPACING: Final[int] = 8
"""Spacing between matrix cells in pixels."""

Spec = dict[str, Any]
"""A Vega-Lite specification."""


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
        Width and height of one cell in pixels; ``None`` chooses
        :func:`default_cell_size` for the number of dimensions.

    Examples
    --------
    >>> MatrixOptions(dimensions=(0, 2), unit_cube=True).dimensions
    (0, 2)
    """

    dimensions: tuple[int, ...]
    unit_cube: bool = False
    cell_size: int | None = None


def default_dimensions(n_dim: int) -> tuple[int, ...]:
    """Return the dimensions shown by default: the first six at most.

    Parameters
    ----------
    n_dim : int
        Number of dimensions of the design.

    Returns
    -------
    tuple of int
        ``(0, 1, ..., min(n_dim, MAX_DEFAULT_DIMENSIONS) - 1)``.

    Examples
    --------
    >>> default_dimensions(3)
    (0, 1, 2)
    >>> default_dimensions(9)
    (0, 1, 2, 3, 4, 5)
    """
    return tuple(range(min(n_dim, MAX_DEFAULT_DIMENSIONS)))


def default_cell_size(n_shown: int) -> int:
    """Return the cell size in pixels for a matrix of ``n_shown`` dimensions.

    The whole matrix stays about 720 pixels wide, with cells between 120 and
    320 pixels.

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
    >>> default_cell_size(1), default_cell_size(3), default_cell_size(12)
    (320, 240, 120)
    """
    return max(120, min(320, 720 // max(n_shown, 1)))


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


def point_records(
    design: api.Design,
    dimensions: Sequence[int],
    *,
    unit_cube: bool = False,
    roles: Sequence[str] | None = None,
) -> list[dict[str, float | str]]:
    """Return one Vega-Lite data record per point.

    Parameters
    ----------
    design : Design
        Generated design.
    dimensions : sequence of int
        Dimension indices to include, as fields :func:`field_name`.
    unit_cube : bool, default False
        Use unit-cube coordinates instead of real ones.
    roles : sequence of str or None, default None
        Role of each point; ``None`` gives every point :data:`DESIGN_ROLE`.

    Returns
    -------
    list of dict
        ``{"d<i>": coordinate, ..., "role": role}`` for each point.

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
    """
    _check_dimensions(dimensions, design.space.n_dim)
    roles = _roles(design, roles)
    points = _coordinates(design, unit_cube)
    columns = {field_name(d): points[:, d].tolist() for d in dimensions}
    return [
        {**{name: values[row] for name, values in columns.items()}, "role": role}
        for row, role in enumerate(roles)
    ]


def scatter_matrix_spec(
    design: api.Design,
    options: MatrixOptions,
    *,
    roles: Sequence[str] | None = None,
) -> Spec:
    """Return a scatter-plot matrix of the chosen dimensions.

    Row ``i`` of the matrix holds scatter plots of dimension ``j`` (x) against
    dimension ``i`` (y) for every ``j < i`` and, on the diagonal, a histogram
    of dimension ``i`` with exactly ``n_samples`` equal-width bins over its
    bounds. A Latin hypercube design therefore shows one point per bin. With
    one dimension the matrix is just that histogram.

    Every axis spans the bounds (or ``[0, 1]`` in unit-cube coordinates). X
    axis titles are shown on the bottom row and y axis titles on the first
    column, where each column shares the x dimension and each row the y
    dimension.

    Parameters
    ----------
    design : Design
        Generated design.
    options : MatrixOptions
        Dimensions to show, coordinates, and cell size.
    roles : sequence of str or None, default None
        Role of each point; points are coloured by role when more than one
        role is present.

    Returns
    -------
    dict
        Vega-Lite specification with a ``vconcat`` of ``hconcat`` rows.

    Raises
    ------
    ValueError
        If ``options.dimensions`` is empty, repeats an index or is out of
        range, ``options.cell_size`` is not positive, or ``roles`` does not
        have one entry per point.

    Examples
    --------
    >>> design = api.sample(4, api.Space([[0.0, 8.0]], ("a",)), "lhs", seed=1)
    >>> spec = scatter_matrix_spec(design, MatrixOptions(dimensions=(0,)))
    >>> spec["vconcat"][0]["hconcat"][0]["encoding"]["x"]["bin"]
    {'extent': [0.0, 8.0], 'step': 2.0, 'nice': False}
    """
    dimensions = options.dimensions
    _check_dimensions(dimensions, design.space.n_dim)
    if not dimensions:
        raise ValueError("expected at least one dimension to plot, got none")
    cell = options.cell_size or default_cell_size(len(dimensions))
    if cell < 1:
        raise ValueError(f"expected a positive cell size, got {cell}")
    records = point_records(
        design, dimensions, unit_cube=options.unit_cube, roles=roles
    )
    color = _color_encoding(records)
    marker = marker_style(design.n_samples)
    names = design.space.names
    domains = _domains(design, options.unit_cube)
    last = len(dimensions) - 1

    rows: list[Spec] = []
    for i, row_dim in enumerate(dimensions):
        cells: list[Spec] = []
        for j, column_dim in enumerate(dimensions[: i + 1]):
            x_title = names[column_dim] if i == last else None
            if i == j:
                cells.append(
                    _histogram_cell(
                        column_dim,
                        domains[column_dim],
                        design.n_samples,
                        x_title=x_title,
                        size=cell,
                        color=color,
                    )
                )
            else:
                cells.append(
                    _scatter_cell(
                        column_dim,
                        row_dim,
                        domains,
                        names,
                        x_title=x_title,
                        y_title=names[row_dim] if j == 0 else None,
                        size=cell,
                        marker=marker,
                        color=color,
                    )
                )
        rows.append({"hconcat": cells, "spacing": _SPACING})
    return {
        "data": {"values": records},
        "vconcat": rows,
        "spacing": _SPACING,
    }


def nearest_neighbor_distances(
    points: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Return the Euclidean distance from each point to its nearest other point.

    The distances are computed in chunks of rows so that memory stays bounded
    (about 32 MB) for any number of points.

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
    n = array.shape[0]
    squared_norms = np.einsum("ij,ij->i", array, array)
    chunk = max(1, _CHUNK_ELEMENTS // n)
    result = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = array[start:stop]
        # |a - b|^2 = |a|^2 + |b|^2 - 2 a.b, clipped at 0 against rounding.
        squared = (squared_norms[start:stop, None] + squared_norms[None, :]) - 2.0 * (
            block @ array.T
        )
        np.maximum(squared, 0.0, out=squared)
        squared[np.arange(stop - start), np.arange(start, stop)] = np.inf
        result[start:stop] = np.sqrt(squared.min(axis=1))
    return result


def nearest_neighbor_spec(
    design: api.Design,
    *,
    roles: Sequence[str] | None = None,
) -> Spec | None:
    """Return a histogram of nearest-neighbour distances in the unit cube.

    For every point, the Euclidean distance to its nearest other point is
    computed in unit-cube coordinates. A narrow distribution means the points
    are evenly spread; a long tail towards zero shows clustered points.

    Parameters
    ----------
    design : Design
        Generated design.
    roles : sequence of str or None, default None
        Role of each point; bars are coloured by role when more than one role
        is present.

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
    roles = _roles(design, roles)
    if design.n_samples < 2:
        return None
    distances = nearest_neighbor_distances(_coordinates(design, unit_cube=True))
    records = [
        {"distance": distance, "role": role}
        for distance, role in zip(distances.tolist(), roles, strict=True)
    ]
    encoding: Spec = {
        "x": {
            "field": "distance",
            "type": "quantitative",
            "bin": {"maxbins": NN_MAX_BINS, "extent": [0.0, float(distances.max())]},
            "title": "nearest-neighbour distance (unit cube)",
        },
        "y": {"aggregate": "count", "type": "quantitative", "title": "points"},
    }
    color = _color_encoding(records)
    if color is not None:
        encoding["color"] = color
    return {
        "data": {"values": records},
        "mark": {"type": "bar", "tooltip": True},
        "encoding": encoding,
        "width": 480,
        "height": 220,
    }


def _check_dimensions(dimensions: Sequence[int], n_dim: int) -> None:
    for dimension in dimensions:
        if not 0 <= dimension < n_dim:
            raise ValueError(
                f"expected dimension indices in [0, {n_dim}), got {dimension}"
            )
    if len(set(dimensions)) != len(dimensions):
        raise ValueError(f"expected distinct dimension indices, got {dimensions}")


def _roles(design: api.Design, roles: Sequence[str] | None) -> list[str]:
    if roles is None:
        return [DESIGN_ROLE] * design.n_samples
    if len(roles) != design.n_samples:
        raise ValueError(
            f"expected one role per point ({design.n_samples}), got {len(roles)}"
        )
    return list(roles)


def _coordinates(design: api.Design, unit_cube: bool) -> npt.NDArray[np.float64]:
    if unit_cube:
        return design.space.to_unit_cube(design.points)
    return np.asarray(design.points, dtype=np.float64)


def _domains(design: api.Design, unit_cube: bool) -> list[tuple[float, float]]:
    if unit_cube:
        return [(0.0, 1.0)] * design.space.n_dim
    return [(float(lo), float(hi)) for lo, hi in design.space.bounds]


def _color_encoding(records: Sequence[dict[str, Any]]) -> Spec | None:
    if len({record["role"] for record in records}) < 2:
        return None
    return {"field": "role", "type": "nominal", "title": "role"}


def _histogram_cell(
    dimension: int,
    domain: tuple[float, float],
    n_bins: int,
    *,
    x_title: str | None,
    size: int,
    color: Spec | None,
) -> Spec:
    lo, hi = domain
    encoding: Spec = {
        "x": {
            "field": field_name(dimension),
            "type": "quantitative",
            # nice=False keeps the bin edges at lo + k * step exactly.
            "bin": {"extent": [lo, hi], "step": (hi - lo) / n_bins, "nice": False},
            "scale": {"domain": [lo, hi], "nice": False, "zero": False},
            "axis": {"title": x_title},
        },
        "y": {
            "aggregate": "count",
            "type": "quantitative",
            "axis": {"title": "count", "tickMinStep": 1},
        },
    }
    if color is not None:
        encoding["color"] = color
    return {
        "mark": {"type": "bar"},
        "encoding": encoding,
        "width": size,
        "height": size,
    }


def _scatter_cell(
    x_dim: int,
    y_dim: int,
    domains: Sequence[tuple[float, float]],
    names: Sequence[str],
    *,
    x_title: str | None,
    y_title: str | None,
    size: int,
    marker: dict[str, float],
    color: Spec | None,
) -> Spec:
    encoding: Spec = {}
    for channel, dimension, title in (("x", x_dim, x_title), ("y", y_dim, y_title)):
        lo, hi = domains[dimension]
        encoding[channel] = {
            "field": field_name(dimension),
            "type": "quantitative",
            "scale": {"domain": [lo, hi], "nice": False, "zero": False},
            "axis": {"title": title},
        }
    encoding["tooltip"] = [
        {"field": field_name(d), "type": "quantitative", "title": title}
        for d, title in ((x_dim, names[x_dim]), (y_dim, names[y_dim]))
    ]
    if color is not None:
        encoding["color"] = color
    return {
        "mark": {"type": "circle", **marker},
        "encoding": encoding,
        "width": size,
        "height": size,
    }
