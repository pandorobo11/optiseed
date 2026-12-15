"""Box-shaped search spaces and conversion to and from the unit cube."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Rational, Real

import numpy as np
import numpy.typing as npt

from optiseed.core.validation import (
    as_float_array,
    unit_bounds,
    validate_points,
)

# Spreadsheet applications can interpret CSV cells as formulas.
_FORMULA_PREFIXES = ("=", "+", "-", "@")
# Characters that can start a new cell or row when a spreadsheet imports a
# CSV file with another separator than the comma.
_CELL_BREAKS = re.compile(r"[;\t\r\n]")
# Whitespace and double quotes that imports may trim or CSV quoting may add.
_CELL_PADDING = re.compile(r'^[\s"]+')


def _could_be_csv_formula(text: str) -> bool:
    """Return whether a spreadsheet could read ``text`` in a CSV as a formula.

    ``text`` is unsafe when it starts with a tab or a carriage return, or
    when it, or any part of it after a semicolon, a tab or a line break,
    starts with ``=``, ``+``, ``-`` or ``@`` after optional whitespace and
    double quotes (which imports may trim or CSV quoting may double).
    """
    return text.startswith(("\t", "\r")) or any(
        _CELL_PADDING.sub("", part).startswith(_FORMULA_PREFIXES)
        for part in _CELL_BREAKS.split(text)
    )


@dataclass(frozen=True, eq=False)
class Space:
    """A box-shaped continuous search space.

    Parameters
    ----------
    bounds : numpy.ndarray
        Array of shape ``(n_dim, 2)`` whose rows are ``(lower, upper)`` with
        finite ``lower < upper``. Array-like input is accepted and copied to a
        read-only ``float64`` array.
    names : tuple of str, optional
        One unique, non-empty UTF-8 name per dimension. When omitted or empty,
        defaults to ``("x0", "x1", ...)``. Names appear in CSV headers, so they
        must not start with a tab or a carriage return, and neither the name
        nor any part of it after a ``;``, a tab or a line break may start
        with ``=``, ``+``, ``-`` or ``@`` after optional whitespace and double
        quotes (spreadsheets may import CSV files with other separators).

    Raises
    ------
    ValueError
        If the bounds or names are invalid.

    Notes
    -----
    Instances are immutable: ``bounds`` is a private read-only copy, so
    neither assignment to its elements nor changes to the caller's array
    affect the space. Two spaces are equal when their bounds (compared with
    :func:`numpy.array_equal`) and names are equal. Spaces are unhashable.

    Examples
    --------
    >>> space = Space([[0.0, 10.0], [-1.0, 1.0]])
    >>> space.n_dim
    2
    >>> space.names
    ('x0', 'x1')
    >>> space.from_unit_cube([[0.5, 0.5]]).tolist()
    [[5.0, 0.0]]
    """

    bounds: npt.NDArray[np.float64]
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        bounds = as_float_array(self.bounds, "bounds")
        if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] < 1:
            raise ValueError(
                f"expected bounds of shape (n_dim, 2) with n_dim >= 1, "
                f"got {bounds.shape}"
            )
        if not np.all(np.isfinite(bounds)):
            raise ValueError("expected finite bounds, got inf or nan")
        invalid = np.flatnonzero(bounds[:, 0] >= bounds[:, 1])
        if invalid.size > 0:
            dim = int(invalid[0])
            raise ValueError(
                f"expected lower < upper in every dimension, got lower="
                f"{bounds[dim, 0]!r} >= upper={bounds[dim, 1]!r} in dimension {dim}"
            )
        with np.errstate(over="ignore"):
            widths = bounds[:, 1] - bounds[:, 0]
        if not np.all(np.isfinite(widths)):
            raise ValueError(
                "expected upper - lower to be finite in every dimension, "
                "got an overflowing width"
            )
        bounds.setflags(write=False)
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "names", _validate_names(self.names, len(bounds)))

    @property
    def n_dim(self) -> int:
        """Number of dimensions.

        Returns
        -------
        int
            ``bounds.shape[0]``.

        Examples
        --------
        >>> Space([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]]).n_dim
        3
        """
        return int(self.bounds.shape[0])

    def to_records(self, points: npt.ArrayLike) -> list[dict[str, float]]:
        """Convert points to named parameters in dimension order.

        Parameters
        ----------
        points : array_like
            Non-empty array of shape ``(n_samples, n_dim)`` within the bounds.

        Returns
        -------
        list of dict
            One dictionary per row, with keys in ``space.names`` order and
            Python ``float`` values in the original coordinates.

        Raises
        ------
        ValueError
            If the shape is invalid or a coordinate is non-finite or out of bounds.

        Examples
        --------
        >>> space = Space([[0, 10], [-1, 1]], ("width", "offset"))
        >>> space.to_records([[5, 0.25]])
        [{'width': 5.0, 'offset': 0.25}]
        """
        array = validate_points(points, self.bounds)
        return [dict(zip(self.names, row.tolist(), strict=True)) for row in array]

    def from_records(
        self, records: Sequence[Mapping[str, float]]
    ) -> npt.NDArray[np.float64]:
        """Convert named parameters to points in this space.

        Parameters
        ----------
        records : sequence of mappings
            One mapping per point, with exactly the names of this space
            in any order and finite real values within the bounds.

        Returns
        -------
        numpy.ndarray
            New ``float64`` array of shape ``(n_samples, n_dim)`` in record
            order, with columns in ``space.names`` order.

        Raises
        ------
        ValueError
            If the sequence is empty or a record has invalid keys or values.

        Examples
        --------
        >>> space = Space([[0, 10], [-1, 1]], ("width", "offset"))
        >>> space.from_records([{"offset": 0.25, "width": 5}]).tolist()
        [[5.0, 0.25]]
        """
        if not isinstance(records, Sequence) or isinstance(records, str | bytes):
            raise ValueError(
                f"expected a sequence of records, got {type(records).__name__}"
            )
        expected = set(self.names)
        rows = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"expected a mapping at record {index}, got {type(record).__name__}"
                )
            for key in record:
                if not isinstance(key, str):
                    raise ValueError(
                        f"expected str keys at record {index}, got "
                        f"{type(key).__name__} key {key!r}"
                    )
            keys = set(record)
            if keys != expected:
                missing = sorted(expected - keys)
                unexpected = sorted(map(str, keys - expected))
                raise ValueError(
                    f"expected space names at record {index}, got "
                    f"missing keys {missing} and unexpected keys {unexpected}"
                )
            row: list[float] = []
            for column, name in enumerate(self.names):
                value = record[name]
                # timedelta64 is registered as an integer type but is no number.
                if isinstance(value, bool | np.timedelta64) or not isinstance(
                    value, Real
                ):
                    raise ValueError(
                        f"expected a real number for {name!r} at record {index}, "
                        f"got {type(value).__name__}"
                    )
                _check_exact_bounds(value, self.bounds[column], index, column)
                row.append(value)
            rows.append(row)
        return validate_points(rows, self.bounds)

    def to_unit_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Map points from this space to the unit cube ``[0, 1]^n_dim``.

        Parameters
        ----------
        points : array_like
            Points of shape ``(n_samples, n_dim)`` within ``bounds``.

        Returns
        -------
        numpy.ndarray
            New ``float64`` array of the same shape with values in ``[0, 1]``.

        Raises
        ------
        ValueError
            If the shape is wrong or a value is not finite or out of bounds.

        Examples
        --------
        >>> Space([[-5.0, 5.0]]).to_unit_cube([[0.0], [5.0]]).tolist()
        [[0.5], [1.0]]
        """
        array = validate_points(points, self.bounds)
        lower = self.bounds[:, 0]
        unit = (array - lower) / (self.bounds[:, 1] - lower)
        return np.clip(unit, 0.0, 1.0)

    def from_unit_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Map points from the unit cube ``[0, 1]^n_dim`` to this space.

        Parameters
        ----------
        points : array_like
            Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray
            New ``float64`` array of the same shape within ``bounds``.
            Results are clipped to the bounds so that rounding never produces
            a value outside them.

        Raises
        ------
        ValueError
            If the shape is wrong or a value is not finite or outside
            ``[0, 1]``.

        Examples
        --------
        >>> Space([[100.0, 200.0]]).from_unit_cube([[0.25]]).tolist()
        [[125.0]]
        """
        array = validate_points(points, unit_bounds(self.n_dim))
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        scaled = np.clip(lower + array * (upper - lower), lower, upper)
        # lower + 1 * (upper - lower) can lose the upper endpoint to
        # cancellation (e.g. bounds [-1e16, 1]); map 1 to upper exactly.
        return np.where(array == 1.0, upper, scaled)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Space):
            return NotImplemented
        return self.names == other.names and np.array_equal(self.bounds, other.bounds)


def _validate_names(names: object, n_dim: int) -> tuple[str, ...]:
    if isinstance(names, str) or not isinstance(names, tuple | list):
        raise ValueError(
            f"expected names to be a tuple of str, got {type(names).__name__}"
        )
    if len(names) == 0:
        return tuple(f"x{index}" for index in range(n_dim))
    if len(names) != n_dim:
        raise ValueError(
            f"expected {n_dim} names (one per dimension), got {len(names)}"
        )
    for name in names:
        if not isinstance(name, str) or name == "":
            raise ValueError(f"expected every name to be a non-empty str, got {name!r}")
        if _could_be_csv_formula(name):
            raise ValueError(
                "expected names not starting with '=', '+', '-', '@', tab or "
                "carriage return, and no '=', '+', '-' or '@' after leading "
                "whitespace, quotes, ';', tab or a line break, got "
                f"{name!r}"
            )
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                f"expected every name to be encodable as UTF-8, got {name!r}"
            ) from None
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"expected unique names, got duplicates {duplicates}")
    return tuple(names)


def _check_exact_bounds(
    value: Real, bounds: npt.NDArray[np.float64], row: int, column: int
) -> None:
    """Check ``value`` against ``bounds`` before float64 rounding.

    Rounding could otherwise move a value just outside onto a bound, such as
    ``2**53 + 1`` onto ``2**53``. Integers and fractions are compared exactly
    as Python numbers (NumPy integers would compare in float64), and wider
    NumPy floats in their own precision.
    """
    lower, upper = bounds.tolist()
    exact: object
    if isinstance(value, Integral):
        exact = int(value)
    elif isinstance(value, Rational):
        exact = Fraction(int(value.numerator), int(value.denominator))
    elif isinstance(value, np.floating) and np.finfo(value.dtype).nmant > 52:
        wide = value.dtype.type
        # Non-finite values are reported by the shared point validation.
        if not np.isfinite(value) or wide(lower) <= value <= wide(upper):
            return
        exact = value
    else:
        return
    if isinstance(exact, int | Fraction) and lower <= exact <= upper:
        return
    raise ValueError(
        f"expected points within bounds, got {exact!r} at row {row}, "
        f"dimension {column} outside [{lower!r}, {upper!r}]"
    )
