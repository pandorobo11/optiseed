"""Adding points to an existing point set, for the GUI's **Augment** tab.

The tab collects existing points (from an uploaded points CSV or design JSON,
or typed into a table) and calls :func:`optiseed.api.augment`. Everything that
can be decided without Streamlit lives here as plain functions: reading the
uploaded file, converting the table to an array, building the validated
request, and deciding whether a stored result still belongs to the inputs.
The library is used only through :mod:`optiseed.api`, and Streamlit is not
imported.

The points table has one column per dimension. Its data columns are named
``d0``, ``d1``, ... by position (:func:`optiseed.gui.charts.field_name`) and
show the dimension names only as labels, so renaming a dimension keeps the
entered points.

Examples
--------
>>> space = api.Space([[0.0, 1.0], [0.0, 1.0]], ("a", "b"))
>>> rows = {"d0": [0.2, None], "d1": [0.8, None]}
>>> existing = parse_point_rows(rows, space.names)
>>> existing.tolist()
[[0.2, 0.8]]
>>> request = build_augment_request(
...     existing=existing, n_new=3, space=space, method="gfp",
...     config_values={"candidate_ratio": 5}, seed_text="1",
... )
>>> result = run_augment(request)
>>> result.design.n_existing, result.design.n_samples
(1, 4)
>>> result.design == api.augment(existing, 3, space, "gfp", seed=1,
...                              config=api.GFPConfig(candidate_ratio=5))
True
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from optiseed import api
from optiseed.gui import charts, state

PointRows = dict[str, list[object]]
"""Cells of the points table per data column (``d0``, ``d1``, ...)."""


class SpaceMismatchError(ValueError):
    """An uploaded design whose space differs from the sidebar space.

    Parameters
    ----------
    message : str
        Error message for the user.
    space : Space
        Space of the uploaded design.

    Examples
    --------
    >>> error = SpaceMismatchError("differs", api.Space([[0.0, 1.0]]))
    >>> error.space.n_dim, str(error)
    (1, 'differs')
    """

    def __init__(self, message: str, space: api.Space) -> None:
        super().__init__(message)
        self.space = space


def point_columns(n_dim: int) -> list[str]:
    """Return the data columns of the points table.

    Parameters
    ----------
    n_dim : int
        Number of dimensions.

    Returns
    -------
    list of str
        ``["d0", "d1", ...]``.

    Examples
    --------
    >>> point_columns(3)
    ['d0', 'd1', 'd2']
    """
    return [charts.field_name(dimension) for dimension in range(n_dim)]


def point_rows(points: npt.ArrayLike, n_dim: int) -> PointRows:
    """Return points as base rows of the points table.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_points, n_dim)``; no points gives one blank row
        to type into.
    n_dim : int
        Number of dimensions (the number of columns).

    Returns
    -------
    dict of str to list
        ``{"d<i>": column}`` with ``float`` cells (``None`` in the blank row).

    Raises
    ------
    ValueError
        If ``points`` is neither empty (``[]`` or shape ``(0, n_dim)``) nor
        of shape ``(n_points, n_dim)``.

    Examples
    --------
    >>> point_rows([[1, 2]], 2)
    {'d0': [1.0], 'd1': [2.0]}
    >>> point_rows(np.empty((0, 2)), 2)
    {'d0': [None], 'd1': [None]}
    >>> point_rows([[1, 2, 3, 4]], 2)
    Traceback (most recent call last):
    ...
    ValueError: expected points of shape (n_points, 2), got (1, 4)
    """
    array = np.asarray(points, dtype=np.float64)
    if array.shape in ((0,), (0, n_dim)):
        return {column: [None] for column in point_columns(n_dim)}
    if array.ndim != 2 or array.shape[1] != n_dim:
        raise ValueError(
            f"expected points of shape (n_points, {n_dim}), got {array.shape}"
        )
    return {
        column: array[:, index].tolist()
        for index, column in enumerate(point_columns(n_dim))
    }


def rows_are_empty(rows: Mapping[str, Sequence[object]]) -> bool:
    """Return whether every cell of a points table is empty.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Cells per column.

    Returns
    -------
    bool
        ``True`` if no cell holds a value (see
        :func:`optiseed.gui.state.is_empty_cell`).

    Examples
    --------
    >>> rows_are_empty({"d0": [None], "d1": [None]}), rows_are_empty({"d0": [0.0]})
    (True, False)
    """
    return all(state.is_empty_cell(cell) for cells in rows.values() for cell in cells)


def editor_cells(
    rows: Mapping[str, Sequence[object]], names: Sequence[str]
) -> tuple[PointRows, list[str]]:
    """Return the cells of a points table as base rows for the table editor.

    The editor infers a column's type from its base rows and rejects a
    number column holding ``bool`` or text cells, and a column holding only
    ``int`` cells would truncate later fractional edits. Numbers and numeric
    strings therefore become ``float``, empty cells ``None`` (a NaN float is
    kept), and every other cell is cleared to ``None`` and reported.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Cells per data column (``d0``, ``d1``, ...).
    names : sequence of str
        Dimension names of the columns, used in the messages.

    Returns
    -------
    rows : dict of str to list
        The same columns with ``float`` or ``None`` cells.
    problems : list of str
        One message per cleared cell, naming its row (counting from 1) and
        dimension, in row order.

    Examples
    --------
    >>> editor_cells({"d0": [1, "2", True], "d1": [np.int64(3), " ", "x"]},
    ...              ["a", "b"])  # doctest: +NORMALIZE_WHITESPACE
    ({'d0': [1.0, 2.0, None], 'd1': [3.0, None, None]},
     ['row 3: expected a number for a, got True; the cell was cleared',
      "row 3: expected a number for b, got 'x'; the cell was cleared"])
    """
    columns = list(rows)
    labels = dict(zip(point_columns(len(names)), names, strict=True))
    converted: PointRows = {column: [] for column in columns}
    problems: list[str] = []
    n_rows = max((len(cells) for cells in rows.values()), default=0)
    for row in range(n_rows):
        for column in columns:
            cells = rows[column]
            if row >= len(cells):
                continue
            cell = cells[row]
            value = _editor_cell(cell)
            if value is _INVALID:
                shown = cell.item() if isinstance(cell, np.generic) else cell
                problems.append(
                    f"row {row + 1}: expected a number for "
                    f"{labels.get(column, column)}, got {shown!r}; the cell was "
                    "cleared"
                )
                value = None
            converted[column].append(value)
    return converted, problems


_INVALID = object()


def _editor_cell(cell: object) -> object:
    """Return a cell as ``float`` or ``None``, or ``_INVALID`` for other cells."""
    if isinstance(cell, bool | np.bool_):
        return _INVALID
    if isinstance(cell, int | float | np.integer | np.floating):
        return float(cell)
    if state.is_empty_cell(cell):
        return None
    if isinstance(cell, str):
        try:
            return float(cell)
        except ValueError:
            return _INVALID
    return _INVALID


def parse_point_rows(
    rows: Mapping[str, Sequence[object]], names: Sequence[str]
) -> npt.NDArray[np.float64]:
    """Convert the points table into an array.

    Rows whose cells are all empty are ignored, so the table may end with a
    blank row. Bounds are not checked here; :func:`optiseed.api.augment`
    checks them.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Cells per data column, as returned by the table editor; a missing
        column counts as empty.
    names : sequence of str
        Dimension names, used in error messages; their number is the number
        of columns.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_points, len(names))``; ``n_points`` may be 0.

    Raises
    ------
    ValueError
        If the columns have different lengths, or a row is partly empty or
        holds a cell that is not a finite number. The message names the row,
        counting from 1, and the dimension.

    Examples
    --------
    >>> parse_point_rows({"d0": [0.5, "1"], "d1": [2.0, 3.0]}, ["a", "b"])
    array([[0.5, 2. ],
           [1. , 3. ]])
    >>> parse_point_rows({"d0": [0.5], "d1": [None]}, ["a", "b"])
    Traceback (most recent call last):
    ...
    ValueError: row 1: expected a finite number for b, got an empty cell
    """
    columns = point_columns(len(names))
    lengths = {column: len(rows[column]) for column in columns if column in rows}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"expected columns of equal length, got lengths {lengths}")
    n_rows = max(lengths.values(), default=0)
    table = [list(rows.get(column, [None] * n_rows)) for column in columns]
    points: list[list[float]] = []
    for row in range(n_rows):
        cells = [column[row] for column in table]
        if all(state.is_empty_cell(cell) for cell in cells):
            continue
        points.append(
            [
                state.cell_number(cell, row + 1, name)
                for cell, name in zip(cells, names, strict=True)
            ]
        )
    return np.array(points, dtype=np.float64).reshape(-1, len(names))


EXISTING_POINTS_HINT = (
    "The existing points must belong to the space being augmented; load the "
    "design's space into the sidebar or edit the bounds there."
)
"""Last sentence of the space-mismatch message of :func:`read_points_file`."""


def read_points_file(
    name: str, data: bytes, space: api.Space, *, hint: str = EXISTING_POINTS_HINT
) -> npt.NDArray[np.float64]:
    """Read existing points from an uploaded points CSV or design JSON.

    Parameters
    ----------
    name : str
        File name: a name ending in ``.json`` (any case) is read as a design
        with :func:`optiseed.api.load_design`, any other as a points CSV with
        :func:`optiseed.api.load_points`. Error messages name this file.
    data : bytes
        File content.
    space : Space
        Space of the sidebar. A CSV header must equal its names and its
        values must lie within its bounds; a design must have this space.
    hint : str, default EXISTING_POINTS_HINT
        Sentence that ends the space-mismatch message, saying what the
        points are for and how to resolve the mismatch.

    Returns
    -------
    numpy.ndarray
        All points of the file, of shape ``(n_points, space.n_dim)``.

    Raises
    ------
    SpaceMismatchError
        If the space of a design differs from ``space``; the error carries
        the design's space.
    ValueError
        If the file is not a valid points CSV or design JSON for ``space``.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]], ("a",))
    >>> read_points_file("points.csv", b"a\\n0.25\\n", space).tolist()
    [[0.25]]
    >>> design = api.sample(2, api.Space([[0.0, 2.0]], ("a",)), "sobol", seed=0)
    >>> read_points_file("design.json", state.design_json(design), space)
    Traceback (most recent call last):
    ...
    optiseed.gui.augmentation.SpaceMismatchError: the space of 'design.json' ...
    """
    if name.lower().endswith(".json"):
        design = _read_upload(name, data, api.load_design)
        if design.space != space:
            raise SpaceMismatchError(
                f"the space of {name!r} differs from the space in the sidebar: "
                f"the design has names {list(design.space.names)} and bounds "
                f"{design.space.bounds.tolist()}, the sidebar has names "
                f"{list(space.names)} and bounds {space.bounds.tolist()}. {hint}",
                design.space,
            )
        return np.array(design.points, dtype=np.float64)
    return _read_upload(name, data, lambda path: api.load_points(path, space=space))


def _read_upload[T](name: str, data: bytes, read: Callable[[Path], T]) -> T:
    """Run a path-based ``api`` reader on uploaded bytes, naming the upload."""
    with tempfile.TemporaryDirectory(prefix="optiseed-gui-") as directory:
        path = Path(directory) / "upload"
        path.write_bytes(data)
        try:
            return read(path)
        except ValueError as error:
            message = str(error).replace(repr(str(path)), repr(name))
            message = message.replace(str(path), name)
            if repr(name) not in message:
                message = f"in {name!r}: {message}"
            raise ValueError(message) from None


@dataclass(frozen=True, eq=False)
class AugmentRequest:
    """Validated arguments of one :func:`optiseed.api.augment` call.

    Requests compare equal when all their fields are equal, the existing
    points exactly (``np.array_equal``).

    Parameters
    ----------
    existing : numpy.ndarray
        Existing points of shape ``(n_existing, space.n_dim)``; a read-only
        copy is kept.
    n_new : int
        Number of points to add.
    space : Space
        Search space.
    method : Method
        Method from :func:`optiseed.api.list_augment_methods`.
    config : Config
        Config of ``method``.
    seed : int or None
        Seed, or ``None`` to draw one.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> request = AugmentRequest(np.array([[0.5]]), 2, space, "gfp",
    ...                          api.GFPConfig(), 0)
    >>> request == AugmentRequest(np.array([[0.5]]), 2, space, "gfp",
    ...                           api.GFPConfig(), 0)
    True
    >>> request.run() == api.augment([[0.5]], 2, space, "gfp", seed=0)
    True
    """

    existing: npt.NDArray[np.float64]
    n_new: int
    space: api.Space
    method: api.Method
    config: api.Config
    seed: int | None

    def __post_init__(self) -> None:
        existing = np.array(self.existing, dtype=np.float64)
        existing.setflags(write=False)
        object.__setattr__(self, "existing", existing)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AugmentRequest):
            return NotImplemented
        return (
            self.n_new == other.n_new
            and self.space == other.space
            and self.method == other.method
            and self.config == other.config
            and self.seed == other.seed
            and self.existing.shape == other.existing.shape
            # Bitwise, so that -0.0 and 0.0 (written differently) differ.
            and np.array_equal(
                self.existing.view(np.uint64), other.existing.view(np.uint64)
            )
        )

    __hash__ = None  # type: ignore[assignment]

    def run(self) -> api.Design:
        """Add the new points with :func:`optiseed.api.augment`.

        Returns
        -------
        Design
            The combined design, existing points first.

        Raises
        ------
        ValueError
            If :func:`optiseed.api.augment` rejects the arguments, for
            example existing points outside the bounds.
        """
        return api.augment(
            self.existing,
            self.n_new,
            self.space,
            self.method,
            config=self.config,
            seed=self.seed,
        )


@dataclass(frozen=True)
class AugmentResult:
    """The design of one Augment press, with its quality report.

    Parameters
    ----------
    design : Design
        Combined design returned by :func:`optiseed.api.augment`.
    report : QualityReport
        Report of :func:`optiseed.api.evaluate` for ``design``.

    Examples
    --------
    >>> design = api.augment([[0.5]], 1, api.Space([[0.0, 1.0]]), "gfp", seed=0)
    >>> AugmentResult(design, api.evaluate(design)).report.n_samples
    2
    """

    design: api.Design
    report: api.QualityReport


def build_augment_request(
    *,
    existing: npt.ArrayLike,
    n_new: int,
    space: api.Space,
    method: str,
    config_values: Mapping[str, object],
    seed_text: str,
) -> AugmentRequest:
    """Convert the Augment tab's inputs into an :class:`AugmentRequest`.

    Parameters
    ----------
    existing : array_like
        Existing points, for example from :func:`parse_point_rows`.
    n_new : int
        Value of the number-of-new-points widget.
    space : Space
        Search space of the sidebar.
    method : str
        Selected method; one of :func:`optiseed.api.list_augment_methods`.
    config_values : Mapping of str to object
        Values of the config widgets; see
        :func:`optiseed.gui.state.build_config`.
    seed_text : str
        Value of the seed text input; see
        :func:`optiseed.gui.state.parse_seed`.

    Returns
    -------
    AugmentRequest
        The validated arguments.

    Raises
    ------
    ValueError
        If there are no existing points or they do not have one column per
        dimension, ``n_new`` is not a positive int, the method cannot
        augment, or the config or seed is invalid.

    Examples
    --------
    >>> build_augment_request(existing=[[0.5]], n_new=1,
    ...                       space=api.Space([[0.0, 1.0]]), method="sobol",
    ...                       config_values={}, seed_text="")
    Traceback (most recent call last):
    ...
    ValueError: expected one of ['gfp', 'best-candidate', 'maxpro'] to augment existing points, got 'sobol'
    """  # noqa: E501
    if not isinstance(space, api.Space):
        raise ValueError(f"expected a Space, got {type(space).__name__}")
    points = np.asarray(existing, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != space.n_dim:
        raise ValueError(
            f"expected existing points of shape (n_existing, {space.n_dim}), "
            f"got {points.shape}"
        )
    if points.shape[0] == 0:
        raise ValueError(
            "expected at least one existing point (upload a file or enter points "
            "in the table), got none"
        )
    if isinstance(n_new, bool) or not isinstance(n_new, int):
        raise ValueError(
            f"expected the number of new points to be an int, got {n_new!r}"
        )
    if n_new < 1:
        raise ValueError(f"expected the number of new points to be >= 1, got {n_new}")
    methods = api.list_augment_methods()
    if method not in methods:
        raise ValueError(
            f"expected one of {methods} to augment existing points, got {method!r}"
        )
    parsed = state.parse_method(method)
    return AugmentRequest(
        existing=points,
        n_new=n_new,
        space=space,
        method=parsed,
        config=state.build_config(parsed, config_values),
        seed=state.parse_seed(seed_text),
    )


def run_augment(request: AugmentRequest) -> AugmentResult:
    """Run a request and evaluate the combined design.

    Parameters
    ----------
    request : AugmentRequest
        Validated request.

    Returns
    -------
    AugmentResult
        The combined design and its quality report.

    Raises
    ------
    ValueError
        If :func:`optiseed.api.augment` rejects the arguments.

    Examples
    --------
    >>> request = AugmentRequest(np.array([[0.5]]), 2, api.Space([[0.0, 1.0]]),
    ...                          "gfp", api.GFPConfig(), 4)
    >>> run_augment(request).design.seed
    4
    """
    design = request.run()
    return AugmentResult(design=design, report=api.evaluate(design))


def role_points_table(design: api.Design) -> dict[str, list[str | float]]:
    """Return the points of a design as columns, led by the role of each point.

    Parameters
    ----------
    design : Design
        Design from :func:`optiseed.api.augment` (or
        :func:`optiseed.api.sample`).

    Returns
    -------
    dict
        A ``"role"`` column (:func:`optiseed.gui.charts.design_roles`), then
        one column per dimension name. When a dimension is itself named
        ``"role"``, the role column gets trailing underscores until its name
        is unique.

    Examples
    --------
    >>> design = api.augment([[0.5]], 1, api.Space([[0.0, 1.0]], ("role",)),
    ...                      "gfp", seed=0)
    >>> table = role_points_table(design)
    >>> list(table), table["role_"]
    (['role_', 'role'], ['existing', 'new'])
    """
    role_column = "role"
    while role_column in design.space.names:
        role_column += "_"
    table: dict[str, list[str | float]] = {
        role_column: list(charts.design_roles(design))
    }
    for name, column in state.points_table(design).items():
        table[name] = list(column)
    return table


def is_current(stored: AugmentRequest | None, current: AugmentRequest | None) -> bool:
    """Return whether a stored result still belongs to the current inputs.

    A result is shown only for the inputs it was computed from: the existing
    points, the number of new points, the space, the method and config, and
    the seed entered (``None`` for a blank seed, so a blank seed stays
    current although every press draws a new one).

    Parameters
    ----------
    stored : AugmentRequest or None
        Request of the stored result, or ``None`` if there is none.
    current : AugmentRequest or None
        Request built from the current inputs, or ``None`` if they are
        invalid.

    Returns
    -------
    bool
        ``True`` if both are set and equal.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> request = AugmentRequest(np.array([[0.5]]), 2, space, "gfp",
    ...                          api.GFPConfig(), None)
    >>> is_current(request, AugmentRequest(np.array([[0.5]]), 3, space, "gfp",
    ...                                    api.GFPConfig(), None))
    False
    >>> is_current(request, request), is_current(request, None)
    (True, False)
    """
    return stored is not None and current is not None and stored == current
