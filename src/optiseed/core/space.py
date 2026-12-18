"""Box-shaped search spaces and conversion to and from the unit cube."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import pairwise
from numbers import Integral, Rational, Real
from typing import Literal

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


def _number(name: str, value: object) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.timedelta64)
    ):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if np.isfinite(number):
                return number
    raise ValueError(f"expected a finite number for {name!r}, got {value!r}")


@dataclass(frozen=True)
class Continuous:
    """A real-valued parameter on a closed interval.

    Parameters
    ----------
    name : str
        Dimension name, subject to the CSV rules of Space.
    lower, upper : float
        Increasing finite endpoints with finite difference.
    scale : {"linear", "log"}, optional
        Sampling and distance scale. The default is linear. A log scale
        requires a positive lower bound and gives equal weight to each decade.
        Bounds and returned values stay in the original units.

    Examples
    --------
    >>> Continuous("rate", 0, 1).upper
    1.0
    >>> Continuous("Re", 1e4, 1e8, scale="log").scale
    'log'
    """

    name: str
    lower: float
    upper: float
    scale: Literal["linear", "log"] = "linear"

    def __post_init__(self) -> None:
        _validate_names((self.name,), 1)
        lower, upper = _number(self.name, self.lower), _number(self.name, self.upper)
        if not isinstance(self.scale, str) or self.scale not in ("linear", "log"):
            raise ValueError(f"expected scale 'linear' or 'log', got {self.scale!r}")
        if self.scale == "log" and lower <= 0:
            raise ValueError(
                f"expected a positive lower bound for log scale on "
                f"{self.name!r}, got {lower}"
            )
        if not 0 < upper - lower < float("inf"):
            raise ValueError(
                f"expected positive finite width for {self.name!r}, "
                f"got {lower}, {upper}"
            )
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)


@dataclass(frozen=True)
class Integer:
    """An inclusive range of consecutive integers.

    Parameters
    ----------
    name : str
        Dimension name.
    lower, upper : int
        Increasing endpoints of magnitude below 2**53, with at most
        2**51 levels including both endpoints.

    Examples
    --------
    >>> Integer("depth", 1, 5).lower
    1
    """

    name: str
    lower: int
    upper: int

    def __post_init__(self) -> None:
        _validate_names((self.name,), 1)
        for key in ("lower", "upper"):
            value = getattr(self, key)
            if (
                not isinstance(value, int | np.integer)
                or isinstance(value, bool | np.timedelta64)
                or abs(int(value)) >= 2**53
            ):
                raise ValueError(
                    f"expected integer {key} with magnitude < 2**53 for {self.name!r}, "
                    f"got {value!r}"
                )
            object.__setattr__(self, key, int(value))
        if not 2 <= self.upper - self.lower + 1 <= 2**51:
            raise ValueError(
                f"expected 2 to 2**51 levels for {self.name!r}, "
                f"got [{self.lower}, {self.upper}]"
            )


def _check_levels(name: str, levels: object) -> None:
    _validate_names((name,), 1)
    if not isinstance(levels, list | tuple) or len(levels) < 2:
        raise ValueError(f"expected at least two levels for {name!r}, got {levels!r}")


@dataclass(frozen=True)
class Discrete:
    """A parameter with ordered numeric levels.

    Parameters
    ----------
    name : str
        Dimension name.
    levels : tuple of float
        At least two finite values, strictly increasing both in float64
        and after linear normalization to the unit interval.

    Examples
    --------
    >>> Discrete("step", (0.1, 0.2, 1.0)).levels
    (0.1, 0.2, 1.0)
    """

    name: str
    levels: tuple[float, ...]

    def __post_init__(self) -> None:
        _check_levels(self.name, self.levels)
        levels = tuple(_number(self.name, v) for v in self.levels)
        width = levels[-1] - levels[0]
        if not 0 < width < float("inf") or any(
            a >= b or (a - levels[0]) / width >= (b - levels[0]) / width
            for a, b in pairwise(levels)
        ):
            raise ValueError(
                f"expected strictly increasing normalized levels for {self.name!r}, "
                f"got {levels!r}"
            )
        object.__setattr__(self, "levels", levels)


@dataclass(frozen=True)
class Categorical:
    """A parameter encoded by zero-based indices in declaration order.

    Parameters
    ----------
    name : str
        Dimension name.
    levels : tuple of str
        At least two distinct non-empty UTF-8 labels. The CSV formula
        restrictions on dimension names also apply to labels.

    Examples
    --------
    >>> Categorical("solver", ("a", "b")).levels[1]
    'b'
    """

    name: str
    levels: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_levels(self.name, self.levels)
        try:
            labels = _validate_names(
                tuple(str.__str__(v) if isinstance(v, str) else v for v in self.levels),
                len(self.levels),
            )
        except ValueError as error:
            raise ValueError(f"invalid labels for {self.name!r}: {error}") from error
        object.__setattr__(self, "levels", labels)


@dataclass(frozen=True)
class Boolean:
    """A truth value encoded as zero for false and one for true.

    Parameters
    ----------
    name : str
        Dimension name.

    Examples
    --------
    >>> Boolean("enabled").name
    'enabled'
    """

    name: str

    def __post_init__(self) -> None:
        _validate_names((self.name,), 1)


Parameter = Continuous | Integer | Discrete | Categorical | Boolean
RecordValue = float | int | str | bool


def _log_unit(p: Continuous, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Normalize original values along a logarithmic axis."""
    lo, hi = p.lower, p.upper
    # Nearby endpoints can have identical rounded logarithms.
    unit: npt.NDArray[np.float64]
    if hi - lo <= lo:
        unit = np.log1p((x - lo) / lo) / np.log1p((hi - lo) / lo)
    else:
        unit = (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo))
    unit[x == hi] = 1.0
    unit[x == lo] = 0.0
    return unit


def _bounds(parameter: Parameter) -> tuple[float, float]:
    if isinstance(parameter, Continuous | Integer):
        return parameter.lower, parameter.upper
    if isinstance(parameter, Discrete):
        return parameter.levels[0], parameter.levels[-1]
    if isinstance(parameter, Categorical):
        return 0, len(parameter.levels) - 1
    return 0, 1


def _count(parameter: Integer | Discrete | Categorical | Boolean) -> int:
    if isinstance(parameter, Integer):
        return parameter.upper - parameter.lower + 1
    if isinstance(parameter, Boolean):
        return 2
    return len(parameter.levels)


def _decode(parameter: Parameter, value: float) -> RecordValue:
    if isinstance(parameter, Categorical):
        return parameter.levels[int(value)]
    if isinstance(parameter, Boolean):
        return bool(value)
    if isinstance(parameter, Integer):
        return int(value)
    return float(value)


def _encode(
    parameter: Integer | Discrete | Categorical | Boolean, value: object, index: int
) -> float:
    if isinstance(parameter, Categorical):
        if isinstance(value, str) and value in parameter.levels:
            return float(parameter.levels.index(value))
        expected = f"one of {parameter.levels!r}"
    elif isinstance(parameter, Boolean):
        if isinstance(value, bool):
            return float(value)
        expected = "a bool"
    elif isinstance(parameter, Integer):
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and parameter.lower <= value <= parameter.upper
        ):
            return float(value)
        expected = f"an integer in [{parameter.lower}, {parameter.upper}]"
    else:
        if (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and value in parameter.levels
        ):
            return float(value)
        expected = f"one of {parameter.levels!r}"
    raise ValueError(
        f"expected {expected} for {parameter.name!r} at record {index}, got {value!r}"
    )


@dataclass(frozen=True, eq=False)
class Space:
    """A search space with continuous bounds or explicitly typed parameters.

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

    Attributes
    ----------
    parameters : tuple
        Columns in declaration order. The bounds constructor creates a
        linear Continuous parameter for every column. Use ``from_parameters`` for
        log scales or other kinds. Integer and Discrete coordinates are actual values,
        Categorical coordinates are zero-based indices and Boolean uses 0/1.

    Raises
    ------
    ValueError
        If the bounds or names are invalid.

    Notes
    -----
    Instances are immutable: ``bounds`` is a private read-only copy, so
    neither assignment to its elements nor changes to the caller's array
    affect the space. Two spaces are equal when their ordered parameters,
    including kinds, scales and levels, are equal. Spaces are unhashable.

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
    parameters: tuple[Parameter, ...] = field(init=False)
    # Keep the original field name for pickles. dataclasses.replace forwards
    # these declarations whenever bounds alone lose a kind or a log scale.
    _mixed_parameters: tuple[Parameter, ...] = field(
        default=(), kw_only=True, repr=False
    )

    @classmethod
    def from_parameters(cls, parameters: Sequence[Parameter]) -> Space:
        """Build a space from parameters in column order.

        Parameters
        ----------
        parameters : sequence
            One or more Continuous, Integer, Discrete, Categorical or
            Boolean parameters with unique names.

        Returns
        -------
        Space
            A space whose immutable parameters tuple defines its columns.

        Examples
        --------
        >>> space = Space.from_parameters((Integer("n", 1, 4), Boolean("on")))
        >>> space.to_records([[2, 1]])
        [{'n': 2, 'on': True}]
        """
        if (
            not isinstance(parameters, Sequence)
            or not parameters
            or not all(isinstance(p, Parameter) for p in parameters)
        ):
            raise ValueError(
                f"expected a non-empty sequence of parameters, got {parameters!r}"
            )
        params = tuple(parameters)
        return cls(
            np.array([_bounds(p) for p in params], dtype=np.float64),
            tuple(p.name for p in params),
            _mixed_parameters=params
            if any(not isinstance(p, Continuous) or p.scale == "log" for p in params)
            else (),
        )

    @property
    def _uses_parameters(self) -> bool:
        """Whether bounds and names alone would lose parameter information."""
        return bool(self._mixed_parameters)

    @property
    def _mixed(self) -> bool:
        return any(not isinstance(p, Continuous) for p in self._mixed_parameters)

    def _validate_points(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        array = validate_points(
            points, self.bounds, names=self.names if self._mixed else ()
        )
        if self._mixed:
            for i, p in enumerate(self.parameters):
                if isinstance(p, Continuous):
                    continue
                values = array[:, i]
                if isinstance(p, Discrete):
                    valid = np.isin(values, p.levels)
                    expected = f"one of {p.levels!r}"
                else:
                    valid = values == np.floor(values)
                    expected = "an integral value or code"
                if not valid.all():
                    row = int(np.flatnonzero(~valid)[0])
                    raise ValueError(
                        f"expected {expected} for {p.name!r} at row {row}, "
                        f"got {values[row]!r}"
                    )
        return array

    def __post_init__(self) -> None:
        bounds = as_float_array(self.bounds, "bounds")
        if self._uses_parameters and not np.array_equal(
            bounds, [_bounds(p) for p in self._mixed_parameters]
        ):
            raise ValueError(
                "expected bounds matching the space parameters, got different "
                "bounds. Use Space.from_parameters to change them"
            )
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
        if self._uses_parameters:
            parameters = tuple(
                p if p.name == name else replace(p, name=name)
                for p, name in zip(self._mixed_parameters, self.names, strict=True)
            )
            object.__setattr__(self, "_mixed_parameters", parameters)
        else:
            parameters = tuple(
                Continuous(name, lo, hi)
                for name, (lo, hi) in zip(self.names, bounds.tolist(), strict=True)
            )
        object.__setattr__(self, "parameters", parameters)

    def __setstate__(self, state: dict[str, object]) -> None:
        # copy.deepcopy and pickle restore a writable bounds array; keep the
        # space immutable like a freshly constructed one.
        bounds = np.array(state["bounds"], dtype=np.float64)
        bounds.setflags(write=False)
        self.__dict__.update(state)
        object.__setattr__(self, "bounds", bounds)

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

    def to_records(self, points: npt.ArrayLike) -> list[dict[str, RecordValue]]:
        """Convert points to named parameters in dimension order.

        Parameters
        ----------
        points : array_like
            Non-empty array of shape ``(n_samples, n_dim)`` within the bounds.

        Returns
        -------
        list of dict
            One dictionary per row, with keys in ``space.names`` order and
            Python float, int, str or bool values according to column type.
            Continuous and discrete numeric columns return floats.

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
        array = self._validate_points(points)
        if self._mixed:
            return [
                {
                    p.name: _decode(p, v)
                    for p, v in zip(self.parameters, row, strict=True)
                }
                for row in array
            ]
        return [dict(zip(self.names, row.tolist(), strict=True)) for row in array]

    def from_records(
        self, records: Sequence[Mapping[str, RecordValue]]
    ) -> npt.NDArray[np.float64]:
        """Convert named parameters to points in this space.

        Parameters
        ----------
        records : sequence of mappings
            One mapping per point, with exactly the names of this space
            in any order. Use int for Integer, str for Categorical, bool for
            Boolean and finite numbers for Continuous and Discrete.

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
                parameter = self.parameters[column]
                if not isinstance(parameter, Continuous):
                    row.append(_encode(parameter, value, index))
                    continue
                # timedelta64 is registered as an integer type but is no number.
                if isinstance(value, bool | np.timedelta64) or not isinstance(
                    value, Real
                ):
                    raise ValueError(
                        f"expected a real number for {name!r} at record {index}, "
                        f"got {type(value).__name__}"
                    )
                _check_exact_bounds(
                    value,
                    self.bounds[column],
                    index,
                    column,
                    name if self._mixed else None,
                )
                row.append(value)
            rows.append(row)
        return self._validate_points(rows)

    def _normalize_numeric(
        self, array: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Scale numeric gaps before applying generation bins or nominal codes."""
        lower, upper = self.bounds.T
        if not self._uses_parameters:
            unit: npt.NDArray[np.float64] = (array - lower) / (upper - lower)
            return unit
        unit = np.empty_like(array)
        for i, p in enumerate(self._mixed_parameters):
            if isinstance(p, Continuous) and p.scale == "log":
                unit[:, i] = _log_unit(p, array[:, i])
            else:
                unit[:, i] = (array[:, i] - lower[i]) / (upper[i] - lower[i])
        return unit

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
            Log columns use the fraction of the logarithmic interval.
            Non-continuous levels map to equal-width bin centers.

        Raises
        ------
        ValueError
            If the shape is wrong or a value is not finite or out of bounds.

        Examples
        --------
        >>> Space([[-5.0, 5.0]]).to_unit_cube([[0.0], [5.0]]).tolist()
        [[0.5], [1.0]]
        >>> space = Space.from_parameters([Continuous("Re", 1e4, 1e8, scale="log")])
        >>> space.to_unit_cube([[1e6]]).round(12).tolist()
        [[0.5]]
        """
        return self._to_unit_cube(self._validate_points(points))

    def _to_unit_cube(self, array: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Normalize already validated values and codes."""
        lower = self.bounds[:, 0]
        unit = self._normalize_numeric(array)
        if self._mixed:
            for i, p in enumerate(self.parameters):
                if not isinstance(p, Continuous):
                    j = (
                        np.searchsorted(p.levels, array[:, i])
                        if isinstance(p, Discrete)
                        else array[:, i] - lower[i]
                    )
                    unit[:, i] = (j + 0.5) / _count(p)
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
            Log columns interpolate geometrically.
            Results are clipped to the bounds so that rounding never produces
            a value outside them. Non-continuous columns use equal-width
            bins in level order, with 1 in the final bin.

        Raises
        ------
        ValueError
            If the shape is wrong or a value is not finite or outside
            ``[0, 1]``.

        Examples
        --------
        >>> Space([[100.0, 200.0]]).from_unit_cube([[0.25]]).tolist()
        [[125.0]]
        >>> space = Space.from_parameters([Continuous("Re", 1e4, 1e8, scale="log")])
        >>> space.from_unit_cube([[0.5]]).round().tolist()
        [[1000000.0]]
        """
        array = validate_points(points, unit_bounds(self.n_dim))
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        # Map 1 exactly even when lower + (upper - lower) loses the
        # upper endpoint to cancellation (e.g. bounds [-1e16, 1]).
        if not self._uses_parameters:
            scaled = np.clip(lower + array * (upper - lower), lower, upper)
            return np.where(array == 1.0, upper, scaled)
        result = np.empty_like(array)
        for i, p in enumerate(self.parameters):
            if isinstance(p, Continuous) and p.scale == "log":
                u = array[:, i]
                lo, hi = p.lower, p.upper
                with np.errstate(over="ignore", under="ignore"):
                    if hi - lo <= lo:
                        x = lo + lo * np.expm1(u * np.log1p((hi - lo) / lo))
                    else:
                        x = np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
                result[:, i] = np.clip(x, lo, hi)
                result[u == 0, i] = lo
                result[u == 1, i] = hi
            elif not isinstance(p, Continuous):
                m = _count(p)
                j = np.minimum(np.floor(m * array[:, i]).astype(np.int64), m - 1)
                result[:, i] = (
                    np.asarray(p.levels)[j] if isinstance(p, Discrete) else lower[i] + j
                )
            else:
                u = array[:, i]
                lo, hi = p.lower, p.upper
                result[:, i] = np.clip(lo + u * (hi - lo), lo, hi)
                result[u == 1, i] = hi
        return result

    def __repr__(self) -> str:
        if any(isinstance(p, Continuous) and p.scale == "log" for p in self.parameters):
            return f"Space.from_parameters({self.parameters!r})"
        return f"Space(bounds={self.bounds!r}, names={self.names!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Space):
            return NotImplemented
        return self.parameters == other.parameters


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
    value: Real,
    bounds: npt.NDArray[np.float64],
    row: int,
    column: int,
    name: str | None,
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
        + (f" ({name!r})" if name else "")
    )
