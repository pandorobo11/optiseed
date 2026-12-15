"""CSV files holding a point set.

The first row is the header with :attr:`Space.names
<optiseed.core.space.Space.names>`; every following row is one point. Values
are separated by commas, there is no index column, and floats are written with
``repr(float)`` so that reading restores them bit for bit.
"""

from __future__ import annotations

import csv
import math
import re
from os import PathLike

import numpy as np
import numpy.typing as npt

from optiseed.core.space import (
    Boolean,
    Categorical,
    Integer,
    Parameter,
    RecordValue,
    Space,
)
from optiseed.core.validation import validate_points


def write_points(
    points: npt.ArrayLike, path: str | PathLike[str], space: Space
) -> None:
    """Write ``points`` of ``space`` to ``path`` as CSV.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    path : str or os.PathLike
        Destination file; it is overwritten if it exists.
    space : Space
        Space of the points; its names form the header row.

    Raises
    ------
    ValueError
        If ``space`` is not a :class:`~optiseed.core.space.Space` or the
        points are invalid for it.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> space = Space([[0.0, 1.0], [-5.0, 5.0]], ("a", "b"))
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "points.csv"
    ...     write_points([[0.1, -3.0]], path, space)
    ...     print(path.read_text(), end="")
    ...     read_points(path, space).tolist()
    a,b
    0.1,-3.0
    [[0.1, -3.0]]
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    if space._mixed:
        records = space.to_records(points)
    else:
        array = validate_points(points, space.bounds)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        # The reader strips a leading UTF-8 BOM (utf-8-sig); quote the header
        # when the first name itself starts with U+FEFF so it survives.
        if space.names[0].startswith("\ufeff"):
            csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_ALL).writerow(
                space.names
            )
        else:
            writer.writerow(space.names)
        if space._mixed:
            for record in records:
                cells = [
                    str(v).lower() if isinstance(v, bool) else str(v)
                    for v in record.values()
                ]
                # A lone CR is a reader line break even with an LF writer.
                if any("\r" in cell for cell in cells):
                    csv.writer(
                        stream, lineterminator="\n", quoting=csv.QUOTE_ALL
                    ).writerow(cells)
                else:
                    writer.writerow(cells)
            return
        for row in array:
            writer.writerow([repr(float(value)) for value in row])


def read_points(path: str | PathLike[str], space: Space) -> npt.NDArray[np.float64]:
    """Read points of ``space`` from a CSV file.

    Parameters
    ----------
    path : str or os.PathLike
        CSV file whose header row equals ``space.names`` (a UTF-8 byte order
        mark is tolerated) followed by at least one data row.
    space : Space
        Space the points must belong to.

    Returns
    -------
    numpy.ndarray
        New ``float64`` array of shape ``(n_samples, space.n_dim)``.

    Raises
    ------
    ValueError
        If the header does not match, a row has the wrong number of columns,
        a value is not a finite number or lies outside the bounds, or there
        are no data rows. The message names the offending line.
    OSError
        If the file cannot be read.

    Examples
    --------
    See :func:`write_points`.
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    names = list(space.names)
    rows: list[list[float]] = []
    with open(path, encoding="utf-8-sig", newline="") as stream:
        # strict=True rejects malformed quoting such as '"0".5' instead of
        # silently reading it as 0.5.
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, None)
            if header is None:
                raise ValueError(
                    f"line 1: expected a header row {names}, got an empty file"
                )
            if header != names:
                raise ValueError(
                    f"line {reader.line_num}: expected header {names}, got {header}"
                )
            for record in reader:
                rows.append(_parse_row(record, reader.line_num, space))
        except csv.Error as error:
            raise ValueError(
                f"line {reader.line_num}: malformed CSV: {error}"
            ) from error
        if not rows:
            raise ValueError(
                f"line {reader.line_num + 1}: expected at least one data row "
                "after the header, got none"
            )
    return np.array(rows, dtype=np.float64)


def _parse_row(record: list[str], line: int, space: Space) -> list[float]:
    if len(record) != space.n_dim:
        raise ValueError(
            f"line {line}: expected {space.n_dim} columns, got {len(record)}"
        )
    if space._mixed:
        try:
            row = {
                p.name: _parse_cell(p, text)
                for p, text in zip(space.parameters, record, strict=True)
            }
            return list(space.from_records([row])[0])
        except ValueError as error:
            raise ValueError(f"line {line}: {error}") from error
    values: list[float] = []
    for column, text in enumerate(record):
        name = space.names[column]
        try:
            value = float(text)
        except ValueError:
            raise ValueError(
                f"line {line}, column {name!r}: expected a number, got {text!r}"
            ) from None
        if not math.isfinite(value):
            raise ValueError(
                f"line {line}, column {name!r}: expected a finite number, got {text!r}"
            )
        lower, upper = (float(bound) for bound in space.bounds[column])
        if not lower <= value <= upper:
            raise ValueError(
                f"line {line}, column {name!r}: expected a value within "
                f"[{lower!r}, {upper!r}], got {value!r}"
            )
        values.append(value)
    return values


def _parse_cell(parameter: Parameter, text: str) -> RecordValue:
    if isinstance(parameter, Categorical):
        return text
    if isinstance(parameter, Boolean):
        if text in ("true", "false"):
            return text == "true"
        expected = "true or false"
    elif isinstance(parameter, Integer):
        if re.fullmatch(r"[+-]?[0-9]+", text):
            return int(text)
        expected = "a decimal integer"
    else:
        try:
            return float(text)
        except ValueError:
            expected = "a number"
    raise ValueError(f"expected {expected} for {parameter.name!r}, got {text!r}")
