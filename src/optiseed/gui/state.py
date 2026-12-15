"""Conversion of GUI widget values into :func:`optiseed.api.sample` arguments.

The Streamlit page (:mod:`optiseed.gui.app`) only collects raw widget values
and displays results; everything that can be decided without Streamlit lives
here as plain functions so that it can be tested directly. This module uses
the library only through :mod:`optiseed.api` and does not import Streamlit.

Examples
--------
>>> bounds = BoundsInput("table", rows={"name": ["width", "angle"],
...                                       "lower": [0.0, -5.0],
...                                       "upper": [10.0, 5.0]})
>>> request = build_request(
...     n_samples=4,
...     space=bounds.to_space(),
...     method="lhs",
...     config_values={"optimization": None, "scramble": True},
...     seed_text="42",
... )
>>> request.space.names, request.seed
(('width', 'angle'), 42)
>>> request.run().points.shape
(4, 2)
"""

from __future__ import annotations

import dataclasses
import json
import math
import numbers
import re
import tempfile
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from optiseed import api

SEED_LIMIT: Final[int] = 2**63
"""Exclusive upper bound of a seed accepted by :func:`optiseed.api.sample`."""

DEFAULT_N_SAMPLES: Final[int] = 16
"""Initial value of the number-of-points widget."""

DEFAULT_BOUNDS_TEXT: Final[str] = "x0, 0.0, 1.0\nx1, 0.0, 1.0"
"""Initial value of the bounds text area (one dimension per line)."""

BOUNDS_COLUMNS: Final[tuple[str, str, str]] = ("name", "lower", "upper")
"""Columns of the bounds table, in display order."""

BoundsMode = Literal["table", "text"]
"""How the bounds are entered: the table editor or the text area."""

BOUNDS_MODES: Final[tuple[BoundsMode, BoundsMode]] = ("table", "text")
"""Choices of the bounds-mode control; the first one is the default."""

BoundsRows = dict[str, list[object]]
"""Bounds table as ``{column: cells}`` with the columns of :data:`BOUNDS_COLUMNS`."""

ConfigValue = bool | int | str | None
"""Value of one config field as produced by a widget."""

FieldKind = Literal["bool", "int", "optional_int", "choice"]
"""Widget kind used for a config field."""

_DIGITS = re.compile(r"[0-9]+")


def parse_seed(text: str) -> int | None:
    """Convert the seed text input into a seed for :func:`optiseed.api.sample`.

    The seed is entered as text rather than as a number widget because the
    browser cannot represent integers above ``2**53 - 1`` exactly, while
    effective seeds go up to ``2**63 - 1``.

    Parameters
    ----------
    text : str
        Decimal digits, optionally surrounded by whitespace. Blank text means
        "draw a fresh seed".

    Returns
    -------
    int or None
        The seed, or ``None`` for blank text.

    Raises
    ------
    ValueError
        If ``text`` is not a decimal integer with ``0 <= seed < 2**63``.

    Examples
    --------
    >>> parse_seed("  ") is None
    True
    >>> parse_seed("9223372036854775807")
    9223372036854775807
    >>> parse_seed("-1")
    Traceback (most recent call last):
    ...
    ValueError: expected the seed to be blank or a decimal integer, got '-1'
    """
    stripped = text.strip()
    if not stripped:
        return None
    if _DIGITS.fullmatch(stripped) is None:
        raise ValueError(
            f"expected the seed to be blank or a decimal integer, got {text!r}"
        )
    seed = int(stripped)
    if seed >= SEED_LIMIT:
        raise ValueError(f"expected the seed to be below 2**63, got {seed}")
    return seed


def parse_space(text: str) -> api.Space:
    """Convert the bounds text area into a :class:`~optiseed.api.Space`.

    Parameters
    ----------
    text : str
        One dimension per non-blank line, either ``lower, upper`` or
        ``name, lower, upper``. Either every line has a name or none has;
        without names, ``x0, x1, ...`` are used.

    Returns
    -------
    Space
        The validated space.

    Raises
    ------
    ValueError
        If a line is malformed, a bound is not a number, names are given for
        only some lines, or the bounds or names are invalid for a space.

    Examples
    --------
    >>> parse_space("0, 1\\n-5, 5").bounds.tolist()
    [[0.0, 1.0], [-5.0, 5.0]]
    >>> parse_space("width, 0, 10\\nangle, -90, 90").names
    ('width', 'angle')
    """
    names: list[str] = []
    bounds: list[tuple[float, float]] = []
    rows = [
        (number, line)
        for number, line in enumerate(text.splitlines(), 1)
        if line.strip()
    ]
    if not rows:
        raise ValueError("expected at least one line of bounds, got none")
    for number, line in rows:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            names.append(parts[0])
            parts = parts[1:]
        elif len(parts) != 2:
            raise ValueError(
                f"line {number}: expected 'lower, upper' or 'name, lower, upper', "
                f"got {line!r}"
            )
        bounds.append((_parse_bound(parts[0], number), _parse_bound(parts[1], number)))
    if names and len(names) != len(bounds):
        raise ValueError(
            "expected a name on every line or on none, got names on "
            f"{len(names)} of {len(bounds)} lines"
        )
    return api.Space(np.array(bounds, dtype=np.float64), tuple(names))


def table_rows(value: object) -> BoundsRows:
    """Convert the value returned by ``st.data_editor`` into columns of cells.

    For the dict of column lists that the GUI passes in, Streamlit returns a
    dict of the same shape. A table object with a pandas-like
    ``to_dict("list")`` method is accepted as well, without importing pandas.

    Parameters
    ----------
    value : object
        A mapping of column name to a sequence of cells, or an object whose
        ``to_dict("list")`` method returns such a mapping.

    Returns
    -------
    dict of str to list
        ``{column: cells}`` with the cells as given.

    Raises
    ------
    ValueError
        If ``value`` is neither of the above.

    Examples
    --------
    >>> table_rows({"name": ("a",), "lower": [0.0], "upper": [1.0]})
    {'name': ['a'], 'lower': [0.0], 'upper': [1.0]}
    """
    if not isinstance(value, Mapping):
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            value = to_dict("list")
    if not isinstance(value, Mapping):
        raise ValueError(
            "expected the bounds table as a mapping of column name to cells, "
            f"got {type(value).__name__}"
        )
    rows: BoundsRows = {}
    for column, cells in value.items():
        if isinstance(cells, str) or not isinstance(cells, Sequence):
            raise ValueError(
                f"expected the cells of column {column!r} as a sequence, "
                f"got {type(cells).__name__}"
            )
        rows[str(column)] = list(cells)
    return rows


def parse_bounds_rows(rows: Mapping[str, Sequence[object]]) -> api.Space:
    """Convert the bounds table into a :class:`~optiseed.api.Space`.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Cells per column, with the columns ``"name"``, ``"lower"`` and
        ``"upper"`` (a missing column counts as empty). An empty cell is
        ``None``, NaN or blank text. Rows whose cells are all empty are
        skipped. Either every remaining row has a name or none has; without
        names, ``x0, x1, ...`` are used. Names are kept exactly as given,
        including leading or trailing whitespace; only a whitespace-only name
        counts as empty.

    Returns
    -------
    Space
        The validated space, one dimension per non-empty row.

    Raises
    ------
    ValueError
        If there is an unknown column, columns of different lengths, no
        non-empty row, an empty or non-finite bound, a lower bound that is not
        below the upper bound, names on only some rows, or duplicate names.
        Row numbers in messages start at 1 and count every row of the table.

    Examples
    --------
    >>> space = parse_bounds_rows({"name": ["width", None, "angle"],
    ...                            "lower": [0, None, -90.0],
    ...                            "upper": [10, None, 90.0]})
    >>> space.names, space.bounds.tolist()
    (('width', 'angle'), [[0.0, 10.0], [-90.0, 90.0]])
    >>> parse_bounds_rows({"lower": [0.0, 1.0], "upper": [1.0, None]})
    Traceback (most recent call last):
    ...
    ValueError: row 2: expected a finite number for upper, got an empty cell
    """
    unknown = sorted(set(rows) - set(BOUNDS_COLUMNS))
    if unknown:
        raise ValueError(
            f"expected the columns {list(BOUNDS_COLUMNS)}, got unknown columns "
            f"{unknown}"
        )
    lengths = {column: len(cells) for column, cells in rows.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"expected columns of equal length, got lengths {lengths}")
    n_rows = max(lengths.values(), default=0)
    columns = {
        column: list(rows.get(column, [None] * n_rows)) for column in BOUNDS_COLUMNS
    }
    names: list[str] = []
    named: list[int] = []
    unnamed: list[int] = []
    bounds: list[tuple[float, float]] = []
    for index in range(n_rows):
        number = index + 1
        name, lower, upper = (columns[column][index] for column in BOUNDS_COLUMNS)
        if is_empty_cell(name) and is_empty_cell(lower) and is_empty_cell(upper):
            continue
        low = cell_number(lower, number, "lower")
        high = cell_number(upper, number, "upper")
        if not low < high:
            raise ValueError(
                f"row {number}: expected lower < upper, got lower={low!r} >= "
                f"upper={high!r}"
            )
        bounds.append((low, high))
        if is_empty_cell(name):
            unnamed.append(number)
        elif isinstance(name, str):
            names.append(name)
            named.append(number)
        else:
            raise ValueError(
                f"row {number}: expected the name to be text, got {name!r}"
            )
    if not bounds:
        raise ValueError("expected at least one row of bounds, got none")
    if names and unnamed:
        raise ValueError(
            "expected a name on every row or on none, got no name on row(s) "
            + ", ".join(str(number) for number in unnamed)
        )
    _check_unique_names(names, named)
    return api.Space(np.array(bounds, dtype=np.float64), tuple(names))


def _check_unique_names(names: Sequence[str], numbers: Sequence[int]) -> None:
    rows_of: dict[str, list[int]] = {}
    for name, number in zip(names, numbers, strict=True):
        rows_of.setdefault(name, []).append(number)
    duplicates = [
        f"{name!r} on rows {', '.join(str(number) for number in rows)}"
        for name, rows in rows_of.items()
        if len(rows) > 1
    ]
    if duplicates:
        raise ValueError("expected unique names, got " + "; ".join(duplicates))


def is_empty_cell(cell: object) -> bool:
    """Return whether a table-editor cell is empty.

    Parameters
    ----------
    cell : object
        Cell value returned by the table editor.

    Returns
    -------
    bool
        ``True`` for ``None``, a blank string or a NaN float.

    Examples
    --------
    >>> is_empty_cell(None), is_empty_cell(" "), is_empty_cell(float("nan"))
    (True, True, True)
    >>> is_empty_cell(0.0)
    False
    """
    if cell is None:
        return True
    if isinstance(cell, str):
        return not cell.strip()
    return isinstance(cell, float | np.floating) and math.isnan(cell)


def cell_number(cell: object, row: int, column: str) -> float:
    """Return a numeric table-editor cell as a finite ``float``.

    Parameters
    ----------
    cell : object
        Cell value: a real number or a numeric string.
    row : int
        Row number shown in error messages, counting from 1.
    column : str
        Column name shown in error messages.

    Returns
    -------
    float
        The value of the cell.

    Raises
    ------
    ValueError
        If the cell is empty, not a number, or not finite.

    Examples
    --------
    >>> cell_number("2.5", 1, "lower")
    2.5
    >>> cell_number(None, 3, "upper")
    Traceback (most recent call last):
    ...
    ValueError: row 3: expected a finite number for upper, got an empty cell
    """
    if is_empty_cell(cell):
        raise ValueError(
            f"row {row}: expected a finite number for {column}, got an empty cell"
        )
    value: float | None = None
    if isinstance(cell, numbers.Real) and not isinstance(cell, bool | np.bool_):
        value = float(cell)
    elif isinstance(cell, str):
        try:
            value = float(cell)
        except ValueError:
            value = None
    if value is None or not math.isfinite(value):
        raise ValueError(
            f"row {row}: expected a finite number for {column}, got {cell!r}"
        )
    return value


def space_rows(space: api.Space) -> BoundsRows:
    """Return the bounds table that describes ``space``.

    Parameters
    ----------
    space : Space
        Space to show in the table.

    Returns
    -------
    dict of str to list
        ``{"name": [...], "lower": [...], "upper": [...]}``, one row per
        dimension; :func:`parse_bounds_rows` turns it back into ``space``.

    Examples
    --------
    >>> space_rows(api.Space([[0.0, 1.0], [-5.0, 5.0]], ("a", "b")))
    {'name': ['a', 'b'], 'lower': [0.0, -5.0], 'upper': [1.0, 5.0]}
    """
    _check_gui_space(space)
    return {
        "name": list(space.names),
        "lower": space.bounds[:, 0].tolist(),
        "upper": space.bounds[:, 1].tolist(),
    }


def uniform_rows(n_dim: int, lower: float, upper: float) -> BoundsRows:
    """Return a bounds table of ``n_dim`` dimensions with the same bounds.

    Parameters
    ----------
    n_dim : int
        Number of dimensions (rows), at least 1.
    lower, upper : float
        Bounds of every dimension. They are checked when the table is parsed
        by :func:`parse_bounds_rows`, so the table can be edited first.

    Returns
    -------
    dict of str to list
        Rows named ``x0, x1, ...``.

    Raises
    ------
    ValueError
        If ``n_dim`` is not a positive integer.

    Examples
    --------
    >>> uniform_rows(2, -1.0, 1.0)
    {'name': ['x0', 'x1'], 'lower': [-1.0, -1.0], 'upper': [1.0, 1.0]}
    """
    if isinstance(n_dim, bool) or not isinstance(n_dim, int) or n_dim < 1:
        raise ValueError(
            f"expected the number of dimensions to be an int >= 1, got {n_dim!r}"
        )
    return {
        "name": [f"x{dim}" for dim in range(n_dim)],
        "lower": [float(lower)] * n_dim,
        "upper": [float(upper)] * n_dim,
    }


def editor_rows(rows: Mapping[str, Sequence[object]]) -> BoundsRows:
    """Return ``rows`` in the form shown by the table editor.

    The editor infers column types from the cells, so a ``"name"`` column
    without any text would become numeric and could no longer hold names.
    Empty name cells are therefore given as ``""``, and a table without rows
    gets one blank row. For the same reason numeric bound cells are given as
    ``float``: a column of integers only would be inferred as an integer
    column and would truncate fractional values entered later.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Cells per column, as for :func:`parse_bounds_rows`; missing columns
        count as empty.

    Returns
    -------
    dict of str to list
        The columns of :data:`BOUNDS_COLUMNS` with at least one row; the
        table still parses to the same space as ``rows``.

    Raises
    ------
    ValueError
        If the columns have different lengths.

    Examples
    --------
    >>> editor_rows({"name": [], "lower": [], "upper": []})
    {'name': [''], 'lower': [None], 'upper': [None]}
    >>> editor_rows({"lower": [0.0], "upper": [1.0]})
    {'name': [''], 'lower': [0.0], 'upper': [1.0]}
    >>> editor_rows({"name": ["a"], "lower": [0], "upper": [2]})
    {'name': ['a'], 'lower': [0.0], 'upper': [2.0]}
    """
    lengths = {column: len(cells) for column, cells in rows.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"expected columns of equal length, got lengths {lengths}")
    n_rows = max(lengths.values(), default=0)
    if n_rows == 0:
        return {"name": [""], "lower": [None], "upper": [None]}
    names = list(rows.get("name", [None] * n_rows))
    return {
        "name": [name if isinstance(name, str) else "" for name in names],
        "lower": [_float_cell(cell) for cell in rows.get("lower", [None] * n_rows)],
        "upper": [_float_cell(cell) for cell in rows.get("upper", [None] * n_rows)],
    }


def _float_cell(cell: object) -> object:
    """Return a numeric bound cell as ``float``; leave other cells unchanged."""
    if isinstance(cell, int | float) and not isinstance(cell, bool):
        return float(cell)
    return cell


def apply_table_edits(
    rows: Mapping[str, Sequence[object]], edits: object
) -> BoundsRows:
    """Apply the pending edits of the table editor to its base rows.

    ``st.data_editor`` keeps its edits in session state relative to the rows
    it was given. This computes the edited table without rendering the
    editor, in the order Streamlit uses: cell edits, then row deletions, then
    added rows.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Base rows of the editor; they are passed through :func:`editor_rows`
        first, as the GUI does before showing them.
    edits : object
        The editor's session-state value: a mapping with the optional keys
        ``"edited_rows"`` (row position to ``{column: cell}``),
        ``"added_rows"`` (list of ``{column: cell}``) and ``"deleted_rows"``
        (list of row positions). ``None`` means no edits.

    Returns
    -------
    dict of str to list
        The edited table with the columns of :data:`BOUNDS_COLUMNS`. Cells of
        other columns, such as the index, are ignored.

    Raises
    ------
    ValueError
        If ``edits`` is malformed or refers to a row that does not exist.

    Examples
    --------
    >>> apply_table_edits(
    ...     {"name": ["a", "b"], "lower": [0.0, 0.0], "upper": [1.0, 1.0]},
    ...     {"edited_rows": {0: {"upper": 2.0}},
    ...      "added_rows": [{"name": "c", "lower": 5.0}],
    ...      "deleted_rows": [1]},
    ... )
    {'name': ['a', 'c'], 'lower': [0.0, 5.0], 'upper': [2.0, None]}
    """
    return apply_column_edits(editor_rows(rows), edits, BOUNDS_COLUMNS)


def apply_column_edits(
    table: Mapping[str, Sequence[object]],
    edits: object,
    columns: Sequence[str],
) -> dict[str, list[object]]:
    """Apply the pending edits of a table editor to a table of ``columns``.

    The generic part of :func:`apply_table_edits`, for any editor whose base
    rows are a dict of column lists: cell edits, then row deletions, then
    added rows, in the order Streamlit uses.

    Parameters
    ----------
    table : Mapping of str to sequence
        Base rows of the editor, with every column of ``columns`` and columns
        of equal length.
    edits : object
        The editor's session-state value (see :func:`apply_table_edits`), or
        ``None`` for no edits.
    columns : sequence of str
        Columns of the result; cells of other columns are ignored, and an
        added row leaves a missing column empty (``None``).

    Returns
    -------
    dict of str to list
        The edited table with exactly ``columns``.

    Raises
    ------
    ValueError
        If ``edits`` is malformed or refers to a row that does not exist.

    Examples
    --------
    >>> apply_column_edits({"d0": [1.0, 2.0]},
    ...                    {"deleted_rows": [0], "added_rows": [{}]}, ["d0"])
    {'d0': [2.0, None]}
    """
    n_rows = len(table[columns[0]]) if columns else 0
    result: dict[str, list[object]] = {
        column: list(table[column]) for column in columns
    }
    if edits is None:
        return result
    if not isinstance(edits, Mapping):
        raise ValueError(
            f"expected the table edits as a mapping, got {type(edits).__name__}"
        )
    edited = edits.get("edited_rows") or {}
    added = edits.get("added_rows") or []
    deleted = edits.get("deleted_rows") or []
    if not isinstance(edited, Mapping):
        raise ValueError(
            f"expected 'edited_rows' as a mapping, got {type(edited).__name__}"
        )
    for position, changes in edited.items():
        index = _row_position(position, n_rows)
        if not isinstance(changes, Mapping):
            raise ValueError(
                f"expected the edits of row {index + 1} as a mapping, "
                f"got {type(changes).__name__}"
            )
        for column, cell in changes.items():
            if column in result:
                result[column][index] = cell
    if not isinstance(deleted, Sequence) or isinstance(deleted, str):
        raise ValueError(
            f"expected 'deleted_rows' as a list, got {type(deleted).__name__}"
        )
    removed = {_row_position(position, n_rows) for position in deleted}
    result = {
        column: [cell for index, cell in enumerate(cells) if index not in removed]
        for column, cells in result.items()
    }
    if not isinstance(added, Sequence) or isinstance(added, str):
        raise ValueError(f"expected 'added_rows' as a list, got {type(added).__name__}")
    for row in added:
        if not isinstance(row, Mapping):
            raise ValueError(
                f"expected every added row as a mapping, got {type(row).__name__}"
            )
        for column in columns:
            result[column].append(row.get(column))
    return result


def _row_position(position: object, n_rows: int) -> int:
    # Positions are ints; Streamlit may deliver them as decimal strings.
    index = -1
    if isinstance(position, int) and not isinstance(position, bool):
        index = position
    elif isinstance(position, str) and position.isdecimal():
        index = int(position)
    if not 0 <= index < n_rows:
        raise ValueError(f"expected a row position in [0, {n_rows}), got {position!r}")
    return index


def space_from_file(name: str, data: bytes) -> api.Space:
    """Read the space of an uploaded space file or design file.

    Parameters
    ----------
    name : str
        File name shown in error messages.
    data : bytes
        File content: either a space file as read by
        :func:`optiseed.api.load_space` or a
        design file written by :func:`optiseed.api.save_design`, recognized by
        a schema version without a top-level ``"parameters"`` key.

    Returns
    -------
    Space
        The space of the file.

    Raises
    ------
    ValueError
        If the content is not a valid space file or design file, or a name
        is whitespace only (the table would treat it as missing).

    Examples
    --------
    >>> space_from_file("space.json", b'{"bounds": [[0, 1]], "names": ["a"]}')
    Space(bounds=array([[0., 1.]]), names=('a',))
    >>> design = api.sample(2, api.Space([[0.0, 2.0]]), "sobol", seed=0)
    >>> space_from_file("design.json", design_json(design)) == design.space
    True
    """
    with tempfile.TemporaryDirectory(prefix="optiseed-gui-") as directory:
        path = Path(directory) / "upload.json"
        path.write_bytes(data)
        try:
            if _is_design_file(data):
                space = api.load_design(path).space
            else:
                space = api.load_space(path)
        except ValueError as error:
            message = str(error).replace(repr(str(path)), repr(name))
            raise ValueError(message) from None
    _check_gui_space(space)
    blank = [dim for dim, text in enumerate(space.names) if not text.strip()]
    if blank:
        raise ValueError(
            f"expected names with visible characters in {name!r} (the table "
            f"treats blank names as missing), got blank names in dimension(s) "
            + ", ".join(str(dim) for dim in blank)
        )
    return space


def _check_gui_space(space: api.Space) -> None:
    if any(not isinstance(p, api.Continuous) for p in space.parameters):
        raise ValueError("the GUI expects continuous parameters, got a mixed space")


def _is_design_file(data: bytes) -> bool:
    try:
        content = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        # Unreadable files are reported by the API reader that runs next.
        return False
    return (
        isinstance(content, dict)
        and "schema_version" in content
        and "parameters" not in content
    )


@dataclass(frozen=True)
class BoundsInput:
    """Bounds as entered in the GUI, in the mode the user selected.

    Parameters
    ----------
    mode : {"table", "text"}
        Which input is used.
    text : str, optional
        Value of the text area; used when ``mode`` is ``"text"``. See
        :func:`parse_space`.
    rows : Mapping of str to sequence, optional
        Value of the table editor; used when ``mode`` is ``"table"``. See
        :func:`parse_bounds_rows`.

    Raises
    ------
    ValueError
        If ``mode`` is not one of :data:`BOUNDS_MODES`.

    Examples
    --------
    >>> BoundsInput("text", text="0, 1\\n2, 3").to_space().names
    ('x0', 'x1')
    >>> BoundsInput("table", text="ignored",
    ...             rows={"lower": [0.0], "upper": [1.0]}).to_space().n_dim
    1
    """

    mode: BoundsMode
    text: str = ""
    rows: Mapping[str, Sequence[object]] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in BOUNDS_MODES:
            raise ValueError(
                f"expected the bounds mode to be one of {list(BOUNDS_MODES)}, "
                f"got {self.mode!r}"
            )

    def to_space(self) -> api.Space:
        """Parse the input of the selected mode.

        Returns
        -------
        Space
            The validated space.

        Raises
        ------
        ValueError
            If the selected input is invalid.
        """
        if self.mode == "text":
            return parse_space(self.text)
        return parse_bounds_rows(self.rows)


def _parse_bound(text: str, line: int) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"line {line}: expected a number, got {text!r}") from None


def parse_method(method: str) -> api.Method:
    """Return ``method`` if it is a method name of :func:`optiseed.api.list_methods`.

    Parameters
    ----------
    method : str
        Selected method name.

    Returns
    -------
    Method
        The validated method name.

    Raises
    ------
    ValueError
        If ``method`` is unknown.

    Examples
    --------
    >>> parse_method("maxpro")
    'maxpro'
    """
    for known in api.list_methods():
        if known == method:
            return known
    raise ValueError(f"unknown method {method!r}; expected one of {api.list_methods()}")


CONFIG_FIELD_HELP: Final[Mapping[tuple[str, str], str]] = {
    ("sobol", "scramble"): (
        "Randomize the Sobol' sequence while keeping its even coverage. "
        "Turn off for the deterministic base sequence."
    ),
    ("lhs", "optimization"): (
        "Choose 'random-cd' to improve uniformity by swapping coordinates, "
        "or 'None' for a basic Latin hypercube."
    ),
    ("lhs", "scramble"): (
        "Place each point randomly within its interval. "
        "Turn off to place points at interval centers."
    ),
    ("gfp", "candidate_ratio"): (
        "Number of random candidates generated per design point. "
        "Higher values can increase spacing at higher cost."
    ),
    ("best-candidate", "candidates_per_point"): (
        "Multiplier for fresh candidates evaluated per new point. "
        "Higher values can improve spacing but slow down large designs."
    ),
    ("maxpro", "swap_iterations"): (
        "Number of coordinate-swap steps in stage 1. "
        "Leave Auto checked to scale automatically with problem size."
    ),
    ("maxpro", "continuous"): (
        "Run continuous L-BFGS-B refinement after stage 1. "
        "Turn off to speed up large designs."
    ),
    ("maxpro", "max_iterations"): (
        "Maximum number of L-BFGS-B iterations when continuous refinement is enabled."
    ),
}
"""Tooltip help text for each ``(method, field_name)`` config widget."""


@dataclass(frozen=True)
class ConfigField:
    """Description of one config field and the widget that edits it.

    Parameters
    ----------
    name : str
        Field name of the config dataclass.
    kind : {"bool", "int", "optional_int", "choice"}
        ``"bool"`` for a checkbox, ``"int"`` for a positive integer input,
        ``"optional_int"`` for a positive integer input with an Auto checkbox,
        and ``"choice"`` for a selection among :attr:`choices`.
    default : bool, int, str or None
        Default value of the field.
    choices : tuple, optional
        Allowed values of a ``"choice"`` field; empty for other kinds.
    help : str, default ""
        Short user-facing description shown as the widget tooltip.

    Examples
    --------
    >>> field = config_fields("lhs")[0]
    >>> field.name, field.kind, field.choices
    ('optimization', 'choice', ('random-cd', None))
    >>> field.labels
    ('random-cd', 'None')
    >>> field.choice_from_label("None") is None
    True
    """

    name: str
    kind: FieldKind
    default: ConfigValue
    choices: tuple[ConfigValue, ...] = ()
    help: str = ""

    @property
    def labels(self) -> tuple[str, ...]:
        """Display labels of :attr:`choices`.

        Returns
        -------
        tuple of str
            ``str(choice)`` for each choice, in order.
        """
        return tuple(str(choice) for choice in self.choices)

    @property
    def default_label(self) -> str:
        """Display label of :attr:`default` for a ``"choice"`` field.

        Returns
        -------
        str
            ``str(default)``.
        """
        return str(self.default)

    def choice_from_label(self, label: str) -> ConfigValue:
        """Return the choice displayed as ``label``.

        Parameters
        ----------
        label : str
            One of :attr:`labels`.

        Returns
        -------
        bool, int, str or None
            The corresponding entry of :attr:`choices`.

        Raises
        ------
        ValueError
            If ``label`` is not one of :attr:`labels`.
        """
        for choice, known in zip(self.choices, self.labels, strict=True):
            if known == label:
                return choice
        raise ValueError(
            f"unknown choice {label!r} for {self.name!r}; expected one of "
            f"{list(self.labels)}"
        )


def config_fields(method: str) -> tuple[ConfigField, ...]:
    """Describe the config fields of ``method`` from its default config.

    Parameters
    ----------
    method : str
        Method name.

    Returns
    -------
    tuple of ConfigField
        One entry per field of the method's config dataclass, in field order,
        with the defaults of :func:`optiseed.api.make_config`.

    Raises
    ------
    ValueError
        If ``method`` is unknown.

    Examples
    --------
    >>> [(f.name, f.kind, f.default) for f in config_fields("maxpro")]
    [('swap_iterations', 'optional_int', None), ('continuous', 'bool', True), ('max_iterations', 'int', 200)]
    """  # noqa: E501
    parsed = parse_method(method)
    default = api.make_config(parsed)
    hints = typing.get_type_hints(type(default))
    fields: list[ConfigField] = []
    for field in dataclasses.fields(default):
        value = getattr(default, field.name)
        hint = hints[field.name]
        help_text = CONFIG_FIELD_HELP.get((parsed, field.name), "")
        if hint is bool:
            fields.append(ConfigField(field.name, "bool", value, help=help_text))
        elif hint is int:
            fields.append(ConfigField(field.name, "int", value, help=help_text))
        elif hint == int | None:
            fields.append(
                ConfigField(field.name, "optional_int", value, help=help_text)
            )
        else:
            fields.append(
                ConfigField(
                    field.name,
                    "choice",
                    value,
                    _literal_choices(hint),
                    help=help_text,
                )
            )
    return tuple(fields)


def _literal_choices(hint: object) -> tuple[ConfigValue, ...]:
    """Return the values allowed by a ``Literal[...]`` or ``Literal[...] | None``."""
    if typing.get_origin(hint) is Literal:
        return tuple(typing.get_args(hint))
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        choices: list[ConfigValue] = []
        for arg in typing.get_args(hint):
            if arg is type(None):
                choices.append(None)
            else:
                choices.extend(_literal_choices(arg))
        return tuple(choices)
    raise RuntimeError(f"unsupported config field type {hint!r} in the GUI")


def build_config(method: str, values: Mapping[str, object]) -> api.Config:
    """Build the config of ``method`` from widget values.

    Parameters
    ----------
    method : str
        Method name.
    values : Mapping of str to object
        Field values. Optional integer widgets supply ``None`` when Auto is
        checked. Omitted fields keep their defaults.

    Returns
    -------
    Config
        The validated config dataclass of ``method``.

    Raises
    ------
    ValueError
        If the method is unknown, a field does not belong to the method's
        config, or a value is invalid.

    Examples
    --------
    >>> build_config("gfp", {"candidate_ratio": 3})
    GFPConfig(candidate_ratio=3)
    """
    return api.make_config(parse_method(method), **values)


@dataclass(frozen=True)
class SampleRequest:
    """Validated arguments of one :func:`optiseed.api.sample` call.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Search space.
    method : Method
        Sampling method.
    config : Config
        Config of ``method``.
    seed : int or None
        Seed, or ``None`` to draw one.

    Examples
    --------
    >>> request = SampleRequest(2, api.Space([[0.0, 1.0]]), "sobol",
    ...                         api.SobolConfig(), 0)
    >>> request.run() == api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    True
    """

    n_samples: int
    space: api.Space
    method: api.Method
    config: api.Config
    seed: int | None

    def run(self) -> api.Design:
        """Generate the design with :func:`optiseed.api.sample`.

        Returns
        -------
        Design
            The generated design.

        Raises
        ------
        ValueError
            If :func:`optiseed.api.sample` rejects the arguments.
        """
        return api.sample(
            self.n_samples,
            self.space,
            self.method,
            config=self.config,
            seed=self.seed,
        )


def build_request(
    *,
    n_samples: int,
    space: api.Space,
    method: str,
    config_values: Mapping[str, object],
    seed_text: str,
) -> SampleRequest:
    """Convert all widget values into a :class:`SampleRequest`.

    Parameters
    ----------
    n_samples : int
        Value of the number-of-points widget.
    space : Space
        Search space, for example from :meth:`BoundsInput.to_space`.
    method : str
        Selected method name.
    config_values : Mapping of str to object
        Values of the config widgets; see :func:`build_config`.
    seed_text : str
        Value of the seed text input; see :func:`parse_seed`.

    Returns
    -------
    SampleRequest
        The validated arguments.

    Raises
    ------
    ValueError
        If any value is invalid.

    Examples
    --------
    >>> request = build_request(n_samples=8, space=parse_space("0, 1"),
    ...                         method="sobol", config_values={}, seed_text="")
    >>> request.config, request.seed is None
    (SobolConfig(scramble=True), True)
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise ValueError(
            f"expected the number of points to be an int, got {n_samples!r}"
        )
    if n_samples < 1:
        raise ValueError(f"expected the number of points to be >= 1, got {n_samples}")
    if not isinstance(space, api.Space):
        raise ValueError(f"expected a Space, got {type(space).__name__}")
    _check_gui_space(space)
    return SampleRequest(
        n_samples=n_samples,
        space=space,
        method=parse_method(method),
        config=build_config(method, config_values),
        seed=parse_seed(seed_text),
    )


def points_table(design: api.Design) -> dict[str, list[float]]:
    """Return the points as columns keyed by dimension name, for display.

    Parameters
    ----------
    design : Design
        Generated design.

    Returns
    -------
    dict of str to list of float
        ``{name: column}`` in dimension order.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]], ("a",)), "lhs",
    ...                     config=api.LHSConfig(scramble=False), seed=0)
    >>> sorted(points_table(design)["a"])
    [0.25, 0.75]
    """
    _check_gui_space(design.space)
    return {
        name: design.points[:, column].tolist()
        for column, name in enumerate(design.space.names)
    }


def report_table(report: api.QualityReport) -> dict[str, list[str]]:
    """Return the quality report as two columns of text, for display.

    Parameters
    ----------
    report : QualityReport
        Report from :func:`optiseed.api.evaluate`.

    Returns
    -------
    dict of str to list of str
        ``{"metric": [...], "value": [...]}``; values are formatted with
        ``repr`` and undefined metrics are shown as ``None``.

    Examples
    --------
    >>> report = api.evaluate_points([[0.0], [1.0]], space=api.Space([[0.0, 1.0]]))
    >>> table = report_table(report)
    >>> table["metric"][3], table["value"][3]
    ('min_distance', '1.0')
    """
    names = [field.name for field in dataclasses.fields(report)]
    return {
        "metric": names,
        "value": [repr(getattr(report, name)) for name in names],
    }


def rename_columns[T](table: Mapping[str, T], names: Mapping[str, str]) -> dict[str, T]:
    """Return a table of columns with some columns renamed, for display.

    Parameters
    ----------
    table : Mapping of str to column
        Columns by name, in display order.
    names : Mapping of str to str
        New name of each column to rename; other columns keep their names.

    Returns
    -------
    dict
        The same columns in the same order, under their new names.

    Raises
    ------
    ValueError
        If two columns would get the same name.

    Examples
    --------
    >>> rename_columns({"metric": ["a"], "value": ["1"]}, {"metric": "指標"})
    {'指標': ['a'], 'value': ['1']}
    """
    renamed = {names.get(column, column): values for column, values in table.items()}
    if len(renamed) != len(table):
        raise ValueError(
            f"expected distinct column names, got {list(renamed)} for "
            f"columns {list(table)}"
        )
    return renamed


def design_json(design: api.Design) -> bytes:
    """Serialize a design exactly as :func:`optiseed.api.save_design` writes it.

    Parameters
    ----------
    design : Design
        Design to serialize.

    Returns
    -------
    bytes
        UTF-8 JSON (schema version 1), for a download button.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> design_json(design).startswith(b"{")
    True
    """
    return _via_file(lambda path: api.save_design(design, path), "design.json")


def points_csv(design: api.Design, *, start: int = 0) -> bytes:
    """Serialize the points exactly as :func:`optiseed.api.save_points` writes them.

    Parameters
    ----------
    design : Design
        Design whose points to serialize.
    start : int, default 0
        Index of the first point to write; ``design.n_existing`` writes only
        the points added by :func:`optiseed.api.augment`.

    Returns
    -------
    bytes
        UTF-8 CSV with a header row of dimension names, for a download button.

    Raises
    ------
    ValueError
        If ``start`` is not in ``[0, n_samples)``.

    Examples
    --------
    >>> design = api.sample(1, api.Space([[0.0, 1.0]], ("a",)), "lhs",
    ...                     config=api.LHSConfig(scramble=False), seed=0)
    >>> points_csv(design)
    b'a\\n0.5\\n'
    >>> design = api.augment([[0.0]], 1, api.Space([[0.0, 1.0]], ("a",)), "gfp",
    ...                      seed=0)
    >>> points_csv(design, start=design.n_existing).count(b"\\n")
    2
    """
    if isinstance(start, bool) or not 0 <= start < design.n_samples:
        raise ValueError(f"expected start in [0, {design.n_samples}), got {start!r}")
    return array_csv(design.points[start:], design.space)


def array_csv(points: npt.ArrayLike, space: api.Space) -> bytes:
    """Serialize points exactly as :func:`optiseed.api.save_points` writes them.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_points, space.n_dim)`` within the bounds.
    space : Space
        Space of the points; its names form the header row.

    Returns
    -------
    bytes
        UTF-8 CSV with a header row of dimension names, for a download button.

    Raises
    ------
    ValueError
        If :func:`optiseed.api.save_points` rejects the points.

    Examples
    --------
    >>> array_csv([[0.25], [0.5]], api.Space([[0.0, 1.0]], ("a",)))
    b'a\\n0.25\\n0.5\\n'
    """
    return _via_file(
        lambda path: api.save_points(points, path, space=space), "points.csv"
    )


def _via_file(write: Callable[[Path], None], name: str) -> bytes:
    """Run a path-based ``api`` writer in a temporary directory and return bytes.

    The public API writes files by path only; reusing it keeps the downloads
    byte-identical to the library's files without adding in-memory variants to
    the public API.
    """
    with tempfile.TemporaryDirectory(prefix="optiseed-gui-") as directory:
        path = Path(directory) / name
        write(path)
        return path.read_bytes()
