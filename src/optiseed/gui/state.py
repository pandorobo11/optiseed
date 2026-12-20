"""Conversion of GUI widget values into :func:`optiseed.api.sample` arguments.

The Streamlit page (:mod:`optiseed.gui.app`) only collects raw widget values
and displays results; everything that can be decided without Streamlit lives
here as plain functions so that it can be tested directly. This module uses
the library only through :mod:`optiseed.api` and does not import Streamlit.

Examples
--------
>>> bounds = BoundsInput({"name": ["width", "angle"],
...                       "lower": [0.0, -5.0],
...                       "upper": [10.0, 5.0]})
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
from collections.abc import Callable, Collection, Mapping, Sequence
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

DEFAULT_AUGMENT_METHOD: Final[api.Method] = "maxpro"
"""Method selected first on the **Add points** tab."""

DEFAULT_N_DIM: Final[int] = 2
"""Number of rows of the initial bounds table, each continuous from 0 to 1."""

BOUNDS_COLUMNS: Final[tuple[str, ...]] = ("name", "kind", "lower", "upper", "levels")
"""Columns of the bounds table, in display order."""

ParameterKind = Literal[
    "continuous", "continuous-log", "integer", "discrete", "categorical", "boolean"
]
"""Kind of a parameter in the bounds table.

These ids are the same in every language of the page. ``"continuous-log"``
is a continuous parameter on a log scale (``Continuous(..., scale="log")``).
"""

PARAMETER_KINDS: Final[tuple[ParameterKind, ...]] = typing.get_args(ParameterKind)
"""Choices of the ``kind`` column of the bounds table; the first one is the default."""

KIND_COLUMNS: Final[Mapping[ParameterKind, tuple[str, ...]]] = {
    "continuous": ("lower", "upper"),
    "continuous-log": ("lower", "upper"),
    "integer": ("lower", "upper"),
    "discrete": ("levels",),
    "categorical": ("levels",),
    "boolean": (),
}
"""Value columns of the bounds table that each kind uses.

Interval kinds use ``lower`` and ``upper``. Enumerated kinds use ``levels``,
comma-separated values such as ``0, 1, 3`` or ``"a, b", c`` (see
:func:`cell_levels`). A boolean parameter needs only its name.
"""

_VALUE_COLUMNS: Final[tuple[str, ...]] = ("lower", "upper", "levels")

_LEVEL_EXAMPLES: Final[Mapping[str, str]] = {
    "discrete": "0, 0.5, 2",
    "categorical": "a, b, c",
}

Parameter = api.Continuous | api.Integer | api.Discrete | api.Categorical | api.Boolean
"""A parameter of :meth:`optiseed.api.Space.from_parameters`."""

RecordValue = float | int | str | bool
"""Value of one coordinate in :meth:`optiseed.api.Space.to_records`."""

BoundsRows = dict[str, list[object]]
"""Bounds table as ``{column: cells}`` with the columns of :data:`BOUNDS_COLUMNS`."""

ConfigValue = bool | int | str | None
"""Value of one config field as produced by a widget."""

FieldKind = Literal["bool", "int", "optional_int", "choice"]
"""Widget kind used for a config field."""

_DIGITS = re.compile(r"[0-9]+")

# An ASCII decimal number, such as "0", "-1.5" or "1e3": the syntax of a
# discrete level, and of a name that looks like a misaligned number. Text
# such as "x1", "1st", "inf", "nan" or full-width digits does not match.
_ASCII_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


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
        Cells per column, with the columns of :data:`BOUNDS_COLUMNS` (a
        missing column counts as empty). An empty cell is ``None``, NaN or
        blank text. Rows whose cells other than ``kind`` are all empty are
        skipped unless their kind is another than ``"continuous"``. An
        empty ``kind`` means ``"continuous"``. Continuous, continuous-log
        and integer rows use ``lower`` and ``upper`` (integral values for
        integer rows, a positive lower bound for continuous-log rows);
        discrete and categorical rows use ``levels``,
        comma-separated numbers or text labels (see :func:`cell_levels`);
        boolean rows use only the name.
        Either every remaining row has a name or none has; without names,
        ``x0, x1, ...`` are used. Names are kept exactly as given, including
        leading or trailing whitespace; only a whitespace-only name counts
        as empty.

    Returns
    -------
    Space
        The validated space, one dimension per non-empty row. Without
        other kinds than ``"continuous"``, it is the space of the bounds;
        a ``"continuous-log"`` row gives ``Continuous(..., scale="log")``;
        otherwise :meth:`optiseed.api.Space.from_parameters` builds and
        validates it.

    Raises
    ------
    ValueError
        If there is an unknown column or kind, columns of different lengths,
        no non-empty row, an empty, non-finite or (for an integer row)
        fractional bound, a lower bound that is not below the upper bound
        or (for a continuous-log row) not positive,
        invalid levels, a value in a column that the row's kind does not
        use, names on only some rows, duplicate names, or a parameter that
        :mod:`optiseed.api` rejects. Row numbers in messages start at 1 and
        count every row of the table.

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
    >>> space = parse_bounds_rows({"name": ["n", "solver", "on"],
    ...                            "kind": ["integer", "categorical", "boolean"],
    ...                            "lower": [1, None, None],
    ...                            "upper": [4, None, None],
    ...                            "levels": [None, "a, b", None]})
    >>> space.parameters  # doctest: +NORMALIZE_WHITESPACE
    (Integer(name='n', lower=1, upper=4),
     Categorical(name='solver', levels=('a', 'b')), Boolean(name='on'))
    >>> parse_bounds_rows({"kind": ["integer"], "lower": [0.5], "upper": [3]})
    Traceback (most recent call last):
    ...
    ValueError: row 1: expected an integer for lower, got 0.5
    >>> parse_bounds_rows({"name": ["Re"], "kind": ["continuous-log"],
    ...                    "lower": [1e4], "upper": [1e8]}).parameters
    (Continuous(name='Re', lower=10000.0, upper=100000000.0, scale='log'),)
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
    entries: list[tuple[int, ParameterKind, object]] = []
    for index in range(n_rows):
        number = index + 1
        cells = {column: columns[column][index] for column in BOUNDS_COLUMNS}
        name = cells["name"]
        kind = cell_kind(cells["kind"], number)
        if (
            kind == PARAMETER_KINDS[0]
            and is_empty_cell(name)
            and all(is_empty_cell(cells[column]) for column in _VALUE_COLUMNS)
        ):
            continue
        for column in _VALUE_COLUMNS:
            if column not in KIND_COLUMNS[kind] and not is_empty_cell(cells[column]):
                raise ValueError(
                    f"row {number}: expected {column} to be empty for a {kind} "
                    f"parameter, got {cells[column]!r}"
                )
        value: object = None
        if kind in ("continuous", "continuous-log", "integer"):
            low = cell_number(cells["lower"], number, "lower")
            high = cell_number(cells["upper"], number, "upper")
            if kind == "continuous-log" and not low > 0:
                raise ValueError(
                    f"row {number}: expected a positive lower bound for a "
                    f"continuous-log parameter, got lower={low!r}"
                )
            if not low < high:
                raise ValueError(
                    f"row {number}: expected lower < upper, got lower={low!r} >= "
                    f"upper={high!r}"
                )
            if kind == "integer":
                value = (
                    _integral(low, cells["lower"], number, "lower"),
                    _integral(high, cells["upper"], number, "upper"),
                )
            else:
                value = (low, high)
        elif kind in ("discrete", "categorical"):
            value = cell_levels(cells["levels"], number, kind)
        entries.append((number, kind, value))
        if is_empty_cell(name):
            unnamed.append(number)
        elif isinstance(name, str):
            names.append(name)
            named.append(number)
        else:
            raise ValueError(
                f"row {number}: expected the name to be text, got {name!r}"
            )
    if not entries:
        raise ValueError("expected at least one row of bounds, got none")
    if names and unnamed:
        raise ValueError(
            "expected a name on every row or on none, got no name on row(s) "
            + ", ".join(str(number) for number in unnamed)
        )
    _check_unique_names(names, named)
    if all(kind == "continuous" for _, kind, _ in entries):
        bounds = [value for _, _, value in entries]
        return api.Space(np.array(bounds, dtype=np.float64), tuple(names))
    if not names:
        names = [f"x{dim}" for dim in range(len(entries))]
    parameters: list[Parameter] = []
    for (number, kind, value), name in zip(entries, names, strict=True):
        try:
            parameters.append(_parameter(kind, name, value))
        except ValueError as error:
            raise ValueError(f"row {number}: {error}") from None
    return api.Space.from_parameters(parameters)


def _parameter(kind: ParameterKind, name: str, value: object) -> Parameter:
    """Build the parameter of one bounds-table row from its parsed value."""
    if kind == "boolean":
        return api.Boolean(name)
    if kind == "categorical":
        return api.Categorical(name, typing.cast(tuple[str, ...], value))
    if kind == "discrete":
        return api.Discrete(name, typing.cast(tuple[float, ...], value))
    if kind == "integer":
        low, high = typing.cast(tuple[int, int], value)
        return api.Integer(name, low, high)
    lower, upper = typing.cast(tuple[float, float], value)
    if kind == "continuous-log":
        return api.Continuous(name, lower, upper, scale="log")
    return api.Continuous(name, lower, upper)


def _integral(value: float, cell: object, row: int, column: str) -> int:
    if not value.is_integer():
        raise ValueError(f"row {row}: expected an integer for {column}, got {cell!r}")
    return int(value)


def cell_kind(cell: object, row: int) -> ParameterKind:
    """Return the kind of a bounds-table row.

    Parameters
    ----------
    cell : object
        Cell of the ``kind`` column; an empty cell means ``"continuous"``.
    row : int
        Row number shown in error messages, counting from 1.

    Returns
    -------
    str
        One of :data:`PARAMETER_KINDS`.

    Raises
    ------
    ValueError
        If the cell holds another value.

    Examples
    --------
    >>> cell_kind(None, 1), cell_kind("boolean", 2)
    ('continuous', 'boolean')
    >>> cell_kind("Integer", 3)
    Traceback (most recent call last):
    ...
    ValueError: row 3: expected kind to be one of ['continuous', 'continuous-log', \
'integer', 'discrete', 'categorical', 'boolean'], got 'Integer'
    """
    if is_empty_cell(cell):
        return PARAMETER_KINDS[0]
    for kind in PARAMETER_KINDS:
        if cell == kind:
            return kind
    raise ValueError(
        f"row {row}: expected kind to be one of {list(PARAMETER_KINDS)}, got {cell!r}"
    )


def cell_levels(
    cell: object, row: int, kind: ParameterKind
) -> tuple[float, ...] | tuple[str, ...]:
    """Return the levels of a discrete or categorical bounds-table row.

    The cell holds comma-separated fields, and the row's kind decides their
    type: discrete fields are ASCII decimal numbers such as ``0``, ``-1.5``
    or ``1e3`` (not ``nan`` or ``inf``); categorical fields are text labels,
    so ``1`` is the label ``"1"``.

    The fields follow CSV-style quoting:

    - An unquoted field is stripped of leading and trailing whitespace and
      must not contain ``"``.
    - A quoted field (``"..."``) is kept verbatim, including commas and
      leading or trailing whitespace; ``""`` inside it is a literal ``"``.
      Whitespace around the quotes is ignored, and any other text after the
      closing quote is an error, as in ``"a"b``.
    - Every field must be non-empty, so ``a,,b``, a leading or trailing
      comma and the quoted label ``""`` are errors.
    - A cell that starts with ``[`` and ends with ``]`` is rejected as a
      JSON-style array when it holds more than one field or is not valid,
      such as ``[0, 1]`` or ``["a"]``. A single unquoted label such as
      ``[a]`` is accepted, and a quoted first label such as ``"[a", b]``
      keeps its bracket.

    :func:`levels_text` writes levels in this format.

    Parameters
    ----------
    cell : object
        Cell of the ``levels`` column, such as ``"0, 1, 3"`` (discrete) or
        ``'"a, b", c'`` (categorical).
    row : int
        Row number shown in error messages, counting from 1.
    kind : {"discrete", "categorical"}
        Kind of the row.

    Returns
    -------
    tuple
        The levels in the order given; numbers as ``float``. Their order
        and distinctness, and the rules for labels, are checked by the
        parameter.

    Raises
    ------
    ValueError
        If the cell is empty or not text, has an empty field, a ``"`` in an
        unquoted field, an unclosed quote or text after a closing quote, is
        a JSON-style array such as ``[0, 1]`` or ``["a", "b"]``, or (for a
        discrete row) holds a field that is not a number.

    Examples
    --------
    >>> cell_levels("0, 1, 3", 1, "discrete")
    (0.0, 1.0, 3.0)
    >>> cell_levels('低, 高, "a, b", "12"" pipe"', 2, "categorical")
    ('低', '高', 'a, b', '12" pipe')
    >>> cell_levels('["a", "b"]', 3, "categorical")
    Traceback (most recent call last):
    ...
    ValueError: row 3: expected levels as comma-separated values such as \
a, b, c, not a JSON array, got '["a", "b"]' (to keep the brackets in labels, \
quote the first one, such as "[low", high])
    >>> cell_levels("0, , 2", 4, "discrete")
    Traceback (most recent call last):
    ...
    ValueError: row 4: expected levels as comma-separated values such as \
0, 0.5, 2, got '0, , 2' (field 2 is empty)
    """
    example = _LEVEL_EXAMPLES[kind]
    expected = f"row {row}: expected levels as comma-separated values such as {example}"
    if is_empty_cell(cell):
        raise ValueError(f"{expected}, got an empty cell")
    if not isinstance(cell, str):
        raise ValueError(f"{expected}, got {cell!r}")
    text = cell.strip()
    fields: list[str] | None = None
    problem = ""
    try:
        fields = _level_fields(cell)
    except ValueError as error:
        problem = str(error)
    if (
        text.startswith("[")
        and text.endswith("]")
        and (fields is None or len(fields) > 1)
    ):
        hint = (
            ' (to keep the brackets in labels, quote the first one, such as "[low", '
            "high])"
            if kind == "categorical"
            else ""
        )
        raise ValueError(f"{expected}, not a JSON array, got {cell!r}{hint}")
    if fields is None:
        raise ValueError(f"{expected}, got {cell!r} ({problem})")
    if kind == "categorical":
        return tuple(fields)
    values: list[float] = []
    for number, field in enumerate(fields, start=1):
        if _ASCII_NUMBER.fullmatch(field) is None:
            raise ValueError(
                f"{expected}, got {cell!r} (field {number}, {field!r}, is not a number)"
            )
        value = float(field)
        if not math.isfinite(value):
            raise ValueError(
                f"{expected}, got {cell!r} (field {number}, {field!r}, is not finite)"
            )
        values.append(value)
    return tuple(values)


def _level_fields(text: str) -> list[str]:
    """Split a levels cell into its fields, as described in :func:`cell_levels`."""
    fields: list[str] = []
    position = 0
    end = len(text)
    while True:
        number = len(fields) + 1
        while position < end and text[position].isspace():
            position += 1
        if position < end and text[position] == '"':
            parts: list[str] = []
            position += 1
            while True:
                close = text.find('"', position)
                if close < 0:
                    raise ValueError(f'field {number} has no closing "')
                parts.append(text[position:close])
                position = close + 1
                if text.startswith('"', position):
                    parts.append('"')
                    position += 1
                    continue
                break
            field = "".join(parts)
            while position < end and text[position].isspace():
                position += 1
            if position < end and text[position] != ",":
                raise ValueError(f'field {number} has text after its closing "')
        else:
            comma = text.find(",", position)
            stop = end if comma < 0 else comma
            field = text[position:stop].strip()
            if '"' in field:
                raise ValueError(
                    f'field {number} has a " but is not quoted; write a quoted '
                    'field such as "12"" pipe"'
                )
            position = stop
        if not field:
            raise ValueError(f"field {number} is empty")
        fields.append(field)
        if position >= end:
            return fields
        position += 1  # the comma


def levels_text(levels: Sequence[float] | Sequence[str]) -> str:
    """Return the ``levels`` cell that shows ``levels`` in the bounds table.

    The inverse of :func:`cell_levels`: parsing the text gives back the
    same levels. Numbers use the shortest text that parses back to the
    same ``float``, without a trailing ``.0``. A label is quoted only when
    it contains ``,``, ``"`` or a line break, has leading or trailing
    whitespace, or would otherwise be empty or read as a JSON-style array;
    a ``"`` inside quotes is doubled. Other text, Japanese included, is
    written as is.

    Parameters
    ----------
    levels : sequence of float or sequence of str
        Levels of a discrete or a categorical parameter.

    Returns
    -------
    str
        The levels separated by ``", "``.

    Examples
    --------
    >>> levels_text((0.0, 0.5, 1e-07, 3.0))
    '0, 0.5, 1e-07, 3'
    >>> levels_text(("低", "a, b", '12" pipe', " x"))
    '低, "a, b", "12"" pipe", " x"'
    """
    fields: list[str] = []
    for level in levels:
        if isinstance(level, str):
            fields.append(_label_field(level))
        else:
            text = repr(float(level))
            fields.append(text.removesuffix(".0"))
    text = ", ".join(fields)
    if (
        len(fields) > 1
        and text.startswith("[")
        and text.endswith("]")
        and isinstance(levels[0], str)
    ):
        # Quote the first label so that the cell is not read as a JSON array.
        fields[0] = _quoted(str(levels[0]))
        text = ", ".join(fields)
    return text


def _label_field(label: str) -> str:
    if (
        not label
        or label != label.strip()
        or any(character in label for character in ',"\r\n')
    ):
        return _quoted(label)
    return label


def _quoted(label: str) -> str:
    return '"' + label.replace('"', '""') + '"'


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
        The columns of :data:`BOUNDS_COLUMNS`, one row per dimension;
        :func:`parse_bounds_rows` turns it back into ``space``. Cells that a
        row's kind does not use are ``None`` (``""`` for ``levels``), and
        levels are written by :func:`levels_text`.

    Examples
    --------
    >>> space_rows(api.Space([[0.0, 1.0], [-5.0, 5.0]], ("a", "b")))
    ... # doctest: +NORMALIZE_WHITESPACE
    {'name': ['a', 'b'], 'kind': ['continuous', 'continuous'],
     'lower': [0.0, -5.0], 'upper': [1.0, 5.0], 'levels': ['', '']}
    >>> space_rows(api.Space.from_parameters(
    ...     (api.Discrete("d", (0, 1, 3)), api.Boolean("on"))))
    ... # doctest: +NORMALIZE_WHITESPACE
    {'name': ['d', 'on'], 'kind': ['discrete', 'boolean'],
     'lower': [None, None], 'upper': [None, None],
     'levels': ['0, 1, 3', '']}
    """
    rows: BoundsRows = {column: [] for column in BOUNDS_COLUMNS}
    for parameter in space.parameters:
        lower: object = None
        upper: object = None
        levels = ""
        if isinstance(parameter, api.Continuous | api.Integer):
            lower, upper = parameter.lower, parameter.upper
        elif isinstance(parameter, api.Discrete | api.Categorical):
            levels = levels_text(parameter.levels)
        rows["name"].append(parameter.name)
        rows["kind"].append(parameter_kind(parameter))
        rows["lower"].append(lower)
        rows["upper"].append(upper)
        rows["levels"].append(levels)
    return rows


def parameter_kind(parameter: Parameter) -> ParameterKind:
    """Return the kind of a parameter, as shown in the bounds table.

    Parameters
    ----------
    parameter : Continuous, Integer, Discrete, Categorical or Boolean
        A parameter of a space.

    Returns
    -------
    str
        One of :data:`PARAMETER_KINDS`.

    Examples
    --------
    >>> parameter_kind(api.Integer("n", 1, 3))
    'integer'
    >>> parameter_kind(api.Continuous("Re", 1e4, 1e8, scale="log"))
    'continuous-log'
    """
    if isinstance(parameter, api.Integer):
        return "integer"
    if isinstance(parameter, api.Discrete):
        return "discrete"
    if isinstance(parameter, api.Categorical):
        return "categorical"
    if isinstance(parameter, api.Boolean):
        return "boolean"
    if parameter.scale == "log":
        return "continuous-log"
    return "continuous"


def is_mixed(space: api.Space) -> bool:
    """Return whether a space has parameters other than continuous ones.

    Parameters
    ----------
    space : Space
        A search space.

    Returns
    -------
    bool
        ``True`` if any parameter is integer, discrete, categorical or
        boolean.

    Examples
    --------
    >>> is_mixed(api.Space([[0.0, 1.0]]))
    False
    >>> is_mixed(api.Space.from_parameters((api.Boolean("on"),)))
    True
    """
    return any(not isinstance(p, api.Continuous) for p in space.parameters)


def has_log_scale(space: api.Space) -> bool:
    """Return whether a space has a continuous parameter on a log scale.

    Parameters
    ----------
    space : Space
        A search space.

    Returns
    -------
    bool
        ``True`` if any parameter is ``Continuous(..., scale="log")``.

    Examples
    --------
    >>> has_log_scale(api.Space([[1.0, 10.0]]))
    False
    >>> has_log_scale(api.Space.from_parameters(
    ...     (api.Continuous("Re", 1e4, 1e8, scale="log"),)))
    True
    """
    return any(
        isinstance(p, api.Continuous) and p.scale == "log" for p in space.parameters
    )


def is_design_current(
    design: api.Design, space: api.Space | None, *, mixed_input: bool = False
) -> bool:
    """Return whether a generated design still matches the current space.

    A design of a linear continuous-only space stays current while the
    space stays linear and continuous-only (or invalid with continuous rows
    only), as the Generate tab always did. A design of a mixed space or of a
    space with a log scale, or such a current space, must equal the design's
    space parameter for parameter: a changed kind, scale or level order
    makes the design stale. Invalid inputs that declare a kind other than
    ``continuous`` (``mixed_input``) make every design stale.

    Parameters
    ----------
    design : Design
        The last generated design.
    space : Space or None
        The space of the current inputs, or ``None`` if they are invalid.
    mixed_input : bool, default False
        Whether the current inputs declare a kind other than ``continuous`` (see
        :meth:`BoundsInput.declares_mixed`). It matters only while ``space``
        is ``None``.

    Returns
    -------
    bool
        ``True`` if the design can be shown for the current inputs.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> is_design_current(design, api.Space([[0.0, 2.0]]))
    True
    >>> mixed = api.Space.from_parameters((api.Categorical("c", ("a", "b")),))
    >>> is_design_current(design, mixed)
    False
    >>> is_design_current(design, None)
    True
    >>> is_design_current(design, None, mixed_input=True)
    False
    >>> log = api.Space.from_parameters((api.Continuous("x0", 1, 2, scale="log"),))
    >>> is_design_current(design, log)
    False
    """
    if space is not None and space == design.space:
        return True
    if _needs_parameters(design.space):
        return False
    if space is None:
        return not mixed_input
    return not _needs_parameters(space)


def _needs_parameters(space: api.Space) -> bool:
    """Whether names and bounds alone do not describe ``space``."""
    return is_mixed(space) or has_log_scale(space)


def is_nominal(parameter: Parameter) -> bool:
    """Return whether a parameter is categorical or boolean.

    The values of such a parameter are labels without an order of
    magnitude: charts show them as categories in declaration order, and
    constraints compare them only for equality.

    Parameters
    ----------
    parameter : Continuous, Integer, Discrete, Categorical or Boolean
        A parameter of a space.

    Returns
    -------
    bool
        ``True`` for :class:`~optiseed.api.Categorical` and
        :class:`~optiseed.api.Boolean`.

    Examples
    --------
    >>> is_nominal(api.Boolean("on")), is_nominal(api.Integer("n", 0, 2))
    (True, False)
    """
    return isinstance(parameter, api.Categorical | api.Boolean)


def uniform_rows(n_dim: int, lower: float, upper: float) -> BoundsRows:
    """Return a bounds table of ``n_dim`` continuous dimensions with the same bounds.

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
    >>> uniform_rows(2, -1.0, 1.0)  # doctest: +NORMALIZE_WHITESPACE
    {'name': ['x0', 'x1'], 'kind': ['continuous', 'continuous'],
     'lower': [-1.0, -1.0], 'upper': [1.0, 1.0], 'levels': ['', '']}
    """
    if isinstance(n_dim, bool) or not isinstance(n_dim, int) or n_dim < 1:
        raise ValueError(
            f"expected the number of dimensions to be an int >= 1, got {n_dim!r}"
        )
    return {
        "name": [f"x{dim}" for dim in range(n_dim)],
        "kind": [PARAMETER_KINDS[0]] * n_dim,
        "lower": [float(lower)] * n_dim,
        "upper": [float(upper)] * n_dim,
        "levels": [""] * n_dim,
    }


def editor_rows(rows: Mapping[str, Sequence[object]]) -> BoundsRows:
    """Return ``rows`` in the form shown by the table editor.

    The editor infers column types from the cells, so a ``"name"`` column
    without any text would become numeric and could no longer hold names.
    Empty name and level cells are therefore given as ``""``, an empty kind
    as ``"continuous"``, and a table without rows gets one blank row. For
    the same reason numeric bound cells are given as ``float``: a column of
    integers only would be inferred as an integer column and would truncate
    fractional values entered later.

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
    ... # doctest: +NORMALIZE_WHITESPACE
    {'name': [''], 'kind': ['continuous'], 'lower': [None], 'upper': [None],
     'levels': ['']}
    >>> editor_rows({"name": ["a"], "lower": [0], "upper": [2]})
    ... # doctest: +NORMALIZE_WHITESPACE
    {'name': ['a'], 'kind': ['continuous'], 'lower': [0.0], 'upper': [2.0],
     'levels': ['']}
    """
    lengths = {column: len(cells) for column, cells in rows.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"expected columns of equal length, got lengths {lengths}")
    n_rows = max(lengths.values(), default=0)
    if n_rows == 0:
        return editor_rows({column: [None] for column in BOUNDS_COLUMNS})
    empty: list[object] = [None] * n_rows
    return {
        "name": [_text_cell(cell) for cell in rows.get("name", empty)],
        "kind": [
            PARAMETER_KINDS[0] if is_empty_cell(cell) else cell
            for cell in rows.get("kind", empty)
        ],
        "lower": [_float_cell(cell) for cell in rows.get("lower", empty)],
        "upper": [_float_cell(cell) for cell in rows.get("upper", empty)],
        "levels": [_text_cell(cell) for cell in rows.get("levels", empty)],
    }


def _text_cell(cell: object) -> object:
    """Return a text cell, ``""`` for an empty cell; leave other cells unchanged."""
    if isinstance(cell, str):
        return cell
    return "" if is_empty_cell(cell) else cell


def _float_cell(cell: object) -> object:
    """Return a numeric bound cell as ``float``; leave other cells unchanged."""
    if isinstance(cell, int | float) and not isinstance(cell, bool):
        return float(cell)
    return cell


def clear_switched_cells(
    rows: Mapping[str, Sequence[object]],
    edits: object,
    previous: object = None,
) -> BoundsRows | None:
    """Apply the table editor's edits when a kind switch leaves stale values.

    When the ``kind`` of a row changes, its values in the columns that the
    new kind does not use (:data:`KIND_COLUMNS`) no longer apply. This
    clears them, both in the edited cells and in the base rows, and returns
    the edited table as new base rows. Without such values it returns
    ``None`` and the editor keeps its edits.

    A row counts as switched only when its kind differs from its kind before
    the current edit: the kind in ``previous`` edits if they set it, else
    the base row's kind (``continuous`` for a row added since). A value
    entered in an unused column on a later edit is therefore kept, and
    reported when the table is parsed.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Base rows of the editor (see :func:`apply_table_edits`).
    edits : object
        The editor's session-state value, or ``None`` for no edits.
    previous : object, default None
        The editor's session-state value as last seen, before the current
        edit; ``None`` if there was none.

    Returns
    -------
    dict of str to list or None
        The edited table with the stale values cleared, or ``None``.

    Raises
    ------
    ValueError
        If ``edits`` is malformed or refers to a row that does not exist.

    Examples
    --------
    >>> rows = {"name": ["a"], "kind": ["continuous"], "lower": [0.0],
    ...         "upper": [1.0], "levels": [""]}
    >>> clear_switched_cells(rows, {"edited_rows": {0: {"kind": "boolean"}}})
    ... # doctest: +NORMALIZE_WHITESPACE
    {'name': ['a'], 'kind': ['boolean'], 'lower': [None], 'upper': [None],
     'levels': ['']}
    >>> print(clear_switched_cells(rows, {"edited_rows": {0: {"upper": 2.0}}}))
    None

    A value entered after the switch is not cleared:

    >>> switched = {"edited_rows": {0: {"kind": "integer"}}}
    >>> later = {"edited_rows": {0: {"kind": "integer", "levels": "1"}}}
    >>> print(clear_switched_cells(rows, later, switched))
    None
    """
    base = editor_rows(rows)
    if not isinstance(edits, Mapping):
        return None
    edited = edits.get("edited_rows") or {}
    added = edits.get("added_rows") or []
    if not isinstance(edited, Mapping) or isinstance(added, str | bytes):
        # Reported by apply_table_edits when the edits are folded.
        return None
    previous_edited, previous_added = _previous_kinds(previous)
    cleared = dict(edits)
    new_edited: dict[object, object] = {}
    stale = False
    n_rows = len(base["name"])
    for position, changes in edited.items():
        if isinstance(changes, Mapping) and "kind" in changes:
            index = _row_position(position, n_rows)
            before = previous_edited.get(position, base["kind"][index])
            kind = changes["kind"]
            if _same_kind(kind, before):
                new_edited[position] = changes
                continue
            changes = dict(changes)
            for column in _stale_columns(kind):
                value = changes.get(column, base[column][index])
                if not is_empty_cell(value):
                    stale = True
                    changes[column] = "" if column == "levels" else None
        new_edited[position] = changes
    new_added: list[object] = []
    for number, row in enumerate(added if isinstance(added, Sequence) else []):
        before = (
            previous_added[number]
            if number < len(previous_added)
            else PARAMETER_KINDS[0]
        )
        if isinstance(row, Mapping) and not _same_kind(row.get("kind"), before):
            row = dict(row)
            for column in _stale_columns(row.get("kind")):
                if not is_empty_cell(row.get(column)):
                    stale = True
                    row[column] = None
        new_added.append(row)
    if not stale:
        return None
    cleared["edited_rows"] = new_edited
    cleared["added_rows"] = new_added
    return apply_table_edits(base, cleared)


def fold_table_edits(
    rows: Mapping[str, Sequence[object]],
    edits: object,
    previous: object = None,
) -> BoundsRows:
    """Return the table editor's edits applied to its base rows.

    As :func:`apply_table_edits`, but the values that a kind switch in the
    edits left without use are cleared as by :func:`clear_switched_cells`.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Base rows of the editor.
    edits : object
        The editor's session-state value, or ``None`` for no edits.
    previous : object, default None
        The editor's session-state value as last seen (see
        :func:`clear_switched_cells`).

    Returns
    -------
    dict of str to list
        The edited table with the columns of :data:`BOUNDS_COLUMNS`.

    Raises
    ------
    ValueError
        If ``edits`` is malformed or refers to a row that does not exist.

    Examples
    --------
    >>> rows = {"name": ["a"], "kind": ["continuous"], "lower": [0.0],
    ...         "upper": [1.0], "levels": [""]}
    >>> fold_table_edits(rows, {"edited_rows": {0: {"kind": "boolean"}}})
    ... # doctest: +NORMALIZE_WHITESPACE
    {'name': ['a'], 'kind': ['boolean'], 'lower': [None], 'upper': [None],
     'levels': ['']}
    """
    cleared = clear_switched_cells(rows, edits, previous)
    return apply_table_edits(rows, edits) if cleared is None else cleared


def _previous_kinds(previous: object) -> tuple[dict[object, object], list[object]]:
    """Return the kinds that earlier edits set, per edited and per added row."""
    edited: dict[object, object] = {}
    added: list[object] = []
    if not isinstance(previous, Mapping):
        return edited, added
    previous_edited = previous.get("edited_rows")
    if isinstance(previous_edited, Mapping):
        for position, changes in previous_edited.items():
            if isinstance(changes, Mapping) and "kind" in changes:
                edited[position] = changes["kind"]
    previous_added = previous.get("added_rows")
    if isinstance(previous_added, Sequence) and not isinstance(
        previous_added, str | bytes
    ):
        for row in previous_added:
            added.append(row.get("kind") if isinstance(row, Mapping) else None)
    return edited, added


def _same_kind(kind: object, before: object) -> bool:
    """Return whether two kind cells name the same kind (empty is continuous)."""

    def normal(cell: object) -> object:
        return PARAMETER_KINDS[0] if is_empty_cell(cell) else cell

    return bool(normal(kind) == normal(before))


def _stale_columns(kind: object) -> tuple[str, ...]:
    """Return the value columns that ``kind`` does not use (none if unknown)."""
    if is_empty_cell(kind):
        kind = PARAMETER_KINDS[0]
    for known in PARAMETER_KINDS:
        if kind == known:
            return tuple(c for c in _VALUE_COLUMNS if c not in KIND_COLUMNS[known])
    return ()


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
    ... )  # doctest: +NORMALIZE_WHITESPACE
    {'name': ['a', 'c'], 'kind': ['continuous', None], 'lower': [0.0, 5.0],
     'upper': [2.0, None], 'levels': ['', None]}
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
    blank = [dim for dim, text in enumerate(space.names) if not text.strip()]
    if blank:
        raise ValueError(
            f"expected names with visible characters in {name!r} (the table "
            f"treats blank names as missing), got blank names in dimension(s) "
            + ", ".join(str(dim) for dim in blank)
        )
    return space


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
    """Bounds as entered in the GUI's bounds table.

    Parameters
    ----------
    rows : Mapping of str to sequence, optional
        Value of the table editor; see :func:`parse_bounds_rows`.

    Examples
    --------
    >>> BoundsInput({"lower": [0.0], "upper": [1.0]}).to_space().n_dim
    1
    """

    rows: Mapping[str, Sequence[object]] = dataclasses.field(default_factory=dict)

    def to_space(self) -> api.Space:
        """Parse the table.

        Returns
        -------
        Space
            The validated space.

        Raises
        ------
        ValueError
            If the table is invalid.
        """
        return parse_bounds_rows(self.rows)

    def declares_mixed(self) -> bool:
        """Return whether a row of the table declares a kind other than continuous.

        The kinds are read even while the table is invalid, so that the GUI
        can tell an invalid mixed or log-scale space from an invalid linear
        continuous one.

        Returns
        -------
        bool
            ``True`` if a row's ``kind`` cell is neither empty nor
            ``"continuous"`` (``"continuous-log"`` counts).

        Examples
        --------
        >>> BoundsInput({"kind": ["continuous", "integer"]}).declares_mixed()
        True
        >>> BoundsInput({"lower": [0.0]}).declares_mixed()
        False
        """
        return any(
            not is_empty_cell(cell) and cell != PARAMETER_KINDS[0]
            for cell in self.rows.get("kind", ())
        )


def misaligned_rows(rows: Mapping[str, Sequence[object]]) -> list[int]:
    """Return the rows of the bounds table whose name suggests a misaligned paste.

    The table editor drops pasted cells that do not fit their column (a
    number in ``kind``, text in ``lower``) before the GUI sees them, so a
    paste that started in the wrong column or with too few columns can only
    be recognized by what is left. A name that is a plain ASCII number, such
    as ``"0"`` or ``"-1.5e3"``, is the typical trace of bounds pasted into the
    ``name`` column; the name ``"name"`` (in any case) is the trace of a
    pasted header row. Other names, such as ``"x1"``, ``"1st"`` or ``"inf"``,
    never match.

    Parameters
    ----------
    rows : Mapping of str to sequence
        Cells per column, as for :func:`parse_bounds_rows`.

    Returns
    -------
    list of int
        Row numbers, counting from 1, in table order; empty if no name
        matches.

    Examples
    --------
    >>> misaligned_rows({"name": ["width", "0", " 2.5 ", "x1", "Name", None]})
    [2, 3, 5]
    """
    return [
        number
        for number, name in enumerate(rows.get("name", ()), 1)
        if isinstance(name, str)
        and (
            _ASCII_NUMBER.fullmatch(name.strip()) is not None
            or name.strip().casefold() == "name"
        )
    ]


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
        "Number of random candidates generated per point. "
        "Higher values can increase spacing at higher cost."
    ),
    ("best-candidate", "candidates_per_point"): (
        "Multiplier for fresh candidates tested per new point. "
        "Higher values can improve spacing but take longer for many points."
    ),
    ("maxpro", "swap_iterations"): (
        "Number of coordinate-swap steps in stage 1. "
        "Leave Auto checked to scale automatically with problem size."
    ),
    ("maxpro", "continuous"): (
        "Run continuous L-BFGS-B refinement after stage 1. "
        "Turn off to run faster with many points."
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
    >>> request = build_request(n_samples=8, space=api.Space([[0.0, 1.0]]),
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
    return SampleRequest(
        n_samples=n_samples,
        space=space,
        method=parse_method(method),
        config=build_config(method, config_values),
        seed=parse_seed(seed_text),
    )


def points_table(design: api.Design) -> dict[str, list[RecordValue]]:
    """Return the points as columns keyed by dimension name, for display.

    Parameters
    ----------
    design : Design
        Generated design.

    Returns
    -------
    dict of str to list
        ``{name: column}`` in dimension order. Continuous columns hold
        floats; in a mixed space every column holds the values of
        :meth:`optiseed.api.Space.to_records`, so that categories show as
        their labels and booleans as ``True`` or ``False``.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]], ("a",)), "lhs",
    ...                     config=api.LHSConfig(scramble=False), seed=0)
    >>> sorted(points_table(design)["a"])
    [0.25, 0.75]
    >>> space = api.Space.from_parameters((api.Categorical("c", ("x", "y")),))
    >>> points_table(api.sample(2, space, "sobol", seed=0))["c"] in (
    ...     ["x", "y"], ["y", "x"])
    True
    """
    return records_table(design.points, design.space)


def records_table(
    points: npt.ArrayLike, space: api.Space
) -> dict[str, list[RecordValue]]:
    """Return points of a space as columns keyed by dimension name, for display.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_points, space.n_dim)``; ``n_points`` may be 0.
    space : Space
        Space of the points.

    Returns
    -------
    dict of str to list
        ``{name: column}`` in dimension order: floats for a continuous
        space, the values of :meth:`optiseed.api.Space.to_records` for a
        mixed one.

    Examples
    --------
    >>> space = api.Space.from_parameters((api.Integer("n", 0, 3), api.Boolean("on")))
    >>> records_table([[2.0, 1.0], [0.0, 0.0]], space)
    {'n': [2, 0], 'on': [True, False]}
    """
    array = np.asarray(points, dtype=np.float64).reshape(-1, space.n_dim)
    if not is_mixed(space) or array.shape[0] == 0:
        return {
            name: array[:, column].tolist() for column, name in enumerate(space.names)
        }
    records = space.to_records(array)
    return {name: [record[name] for record in records] for name in space.names}


NOT_APPLICABLE: Final[str] = "not applicable"
"""Value shown for a metric that is not defined for the kinds of a space."""


NOT_APPLICABLE_REASONS = ("kinds", "columns", "region", "dimensions", "samples")
"""Reasons why a metric is not applicable, as returned by :func:`inapplicable_metrics`.

``"kinds"``: the metric needs all-continuous dimensions; ``"columns"``: it
needs both numeric and categorical or boolean dimensions; ``"region"``: it
compares with the whole search space, so an evaluation inside a constrained
region or over candidates leaves it out; ``"dimensions"``: it needs at least
two dimensions; ``"samples"``: it needs at least two points.
"""

REGION_FIELDS: Final[tuple[str, ...]] = ("n_infeasible", "region_fraction")
"""Fields of :class:`~optiseed.api.QualityReport` that describe the evaluated
region rather than the points: they are not quality metrics and are left out
of :func:`report_table` and of the comparison."""


def hidden_metrics(space: api.Space) -> tuple[str, ...]:
    """Return the quality metrics that a space never shows.

    ``numeric_min_distance`` complements ``min_distance`` when numeric and
    categorical or boolean dimensions are mixed. Without any categorical or
    boolean dimension it would only repeat ``min_distance``, so it is hidden
    rather than shown as not applicable.

    Parameters
    ----------
    space : Space
        Space of the evaluated points.

    Returns
    -------
    tuple of str
        Metrics to leave out of the tables, in report order.

    Examples
    --------
    >>> hidden_metrics(api.Space([[0.0, 1.0]]))
    ('numeric_min_distance',)
    >>> hidden_metrics(api.Space.from_parameters((api.Boolean("on"),)))
    ()
    """
    if any(is_nominal(parameter) for parameter in space.parameters):
        return ()
    return ("numeric_min_distance",)


def inapplicable_metrics(
    space: api.Space, n_samples: int = 2, *, region: bool = False
) -> dict[str, str]:
    """Return the quality metrics of a space that are not applicable.

    A mixed space never has ``centered_discrepancy``. With fewer than two
    dimensions it has no ``projection_2d_min_distance``; without a numeric
    dimension, no ``numeric_min_distance``; and with fewer than two points
    no distance-based metric (``min_distance``,
    ``projection_2d_min_distance``, ``maxpro_criterion``,
    ``numeric_min_distance``). With ``region``, ``centered_discrepancy`` is
    never applicable. Otherwise a continuous space reports none, so that its
    undefined metrics show as ``None``, as they always did. Metrics of
    :func:`hidden_metrics` are never listed.

    Parameters
    ----------
    space : Space
        Space of the evaluated points.
    n_samples : int, default 2
        Number of evaluated points.
    region : bool, default False
        Whether the points were evaluated inside a constrained region or over
        reference candidates rather than over the whole space.

    Returns
    -------
    dict of str to str
        The reason (one of :data:`NOT_APPLICABLE_REASONS`) of each metric
        that is not applicable, in the order of the quality report; empty
        for a continuous space evaluated over the whole space.

    Examples
    --------
    >>> inapplicable_metrics(api.Space([[0.0, 1.0]]), 1)
    {}
    >>> inapplicable_metrics(api.Space([[0.0, 1.0]]), region=True)
    {'centered_discrepancy': 'region'}
    >>> flag = api.Space.from_parameters((api.Boolean("on"),))
    >>> list(inapplicable_metrics(flag).items())[1:]
    [('projection_2d_min_distance', 'dimensions'), ('numeric_min_distance', 'columns')]
    """
    reasons: dict[str, str] = {}
    if is_mixed(space):
        reasons["centered_discrepancy"] = "kinds"
        if space.n_dim < 2:
            reasons["projection_2d_min_distance"] = "dimensions"
        if all(is_nominal(parameter) for parameter in space.parameters):
            reasons["numeric_min_distance"] = "columns"
        if n_samples < 2:
            for metric in (
                "min_distance",
                "projection_2d_min_distance",
                "maxpro_criterion",
                "numeric_min_distance",
            ):
                reasons.setdefault(metric, "samples")
    if region:
        reasons.setdefault("centered_discrepancy", "region")
    hidden = hidden_metrics(space)
    order = [field.name for field in dataclasses.fields(api.QualityReport)]
    return {
        metric: reasons[metric]
        for metric in order
        if metric in reasons and metric not in hidden
    }


def report_table(
    report: api.QualityReport,
    *,
    inapplicable: Collection[str] = (),
    not_applicable: str = NOT_APPLICABLE,
    hidden: Collection[str] = (),
) -> dict[str, list[str]]:
    """Return the quality report as two columns of text, for display.

    The region fields (:data:`REGION_FIELDS`) are not metrics and are left
    out.

    Parameters
    ----------
    report : QualityReport
        Report from :func:`optiseed.api.evaluate`.
    inapplicable : collection of str, default ()
        Metrics not defined for the space (see :func:`inapplicable_metrics`).
    not_applicable : str, default NOT_APPLICABLE
        Text shown as the value of those metrics, in the page's language.
    hidden : collection of str, default ()
        Metrics left out (see :func:`hidden_metrics`).

    Returns
    -------
    dict of str to list of str
        ``{"metric": [...], "value": [...]}``; values are formatted with
        ``repr``, inapplicable metrics are shown as ``not_applicable`` and
        other undefined metrics as ``None``.

    Examples
    --------
    >>> report = api.evaluate_points([[0.0], [1.0]], space=api.Space([[0.0, 1.0]]))
    >>> table = report_table(report, hidden=("numeric_min_distance",))
    >>> table["metric"][3], table["value"][3]
    ('min_distance', '1.0')
    >>> table["metric"][-1]
    'maxpro_criterion'
    >>> report_table(report, inapplicable={"centered_discrepancy": "kinds"})["value"][2]
    'not applicable'
    """
    names = [
        field.name
        for field in dataclasses.fields(report)
        if field.name not in REGION_FIELDS and field.name not in hidden
    ]
    return {
        "metric": names,
        "value": [
            not_applicable if name in inapplicable else repr(getattr(report, name))
            for name in names
        ],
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


def space_json(space: api.Space) -> bytes:
    """Serialize a space exactly as :func:`optiseed.api.save_space` writes it.

    Parameters
    ----------
    space : Space
        Space to serialize.

    Returns
    -------
    bytes
        UTF-8 JSON in the format read by :func:`optiseed.api.load_space`
        (schema version 2 for a space with other kinds than continuous or
        with a log scale), for a download button.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]], ("a",))
    >>> space_from_file("space.json", space_json(space)) == space
    True
    """
    return _via_file(lambda path: api.save_space(space, path), "space.json")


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
