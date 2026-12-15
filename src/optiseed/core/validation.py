"""Shared validation helpers for user-supplied values.

Every function raises :class:`ValueError` with an actionable message when the
input is invalid and returns a normalized value otherwise. Point sets are
validated exactly once, at the boundary where they enter the library.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

SEED_UPPER_BOUND: Final[int] = 2**63
"""Exclusive upper bound of a valid seed (seeds satisfy ``0 <= seed < 2**63``)."""


def validate_positive_int(value: object, name: str) -> int:
    """Return ``value`` as an ``int`` if it is a positive integer.

    Parameters
    ----------
    value : object
        Candidate value. Python ``int`` and NumPy integers are accepted;
        ``bool`` is rejected even though it is an ``int`` subclass.
    name : str
        Name of the argument, used in the error message.

    Returns
    -------
    int
        The validated value.

    Raises
    ------
    ValueError
        If ``value`` is not an integer or is not positive.

    Examples
    --------
    >>> validate_positive_int(3, "n_samples")
    3
    """
    number = _as_int(value, name)
    if number < 1:
        raise ValueError(f"expected {name} to be a positive integer, got {number}")
    return number


def validate_non_negative_int(value: object, name: str) -> int:
    """Return ``value`` as an ``int`` if it is a non-negative integer.

    Parameters
    ----------
    value : object
        Candidate value. Python ``int`` and NumPy integers are accepted;
        ``bool`` is rejected.
    name : str
        Name of the argument, used in the error message.

    Returns
    -------
    int
        The validated value.

    Raises
    ------
    ValueError
        If ``value`` is not an integer or is negative.

    Examples
    --------
    >>> validate_non_negative_int(0, "n_existing")
    0
    """
    number = _as_int(value, name)
    if number < 0:
        raise ValueError(f"expected {name} to be a non-negative integer, got {number}")
    return number


def validate_bool(value: object, name: str) -> bool:
    """Return ``value`` if it is a ``bool``.

    Parameters
    ----------
    value : object
        Candidate value. Only ``True`` and ``False`` are accepted (not ``0`` or
        ``1``).
    name : str
        Name of the argument, used in the error message.

    Returns
    -------
    bool
        The validated value.

    Raises
    ------
    ValueError
        If ``value`` is not a ``bool``.

    Examples
    --------
    >>> validate_bool(True, "scramble")
    True
    """
    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"expected {name} to be a bool, got {type(value).__name__}")
    return bool(value)


def validate_seed(value: object) -> int:
    """Return ``value`` as an ``int`` if it is a valid seed.

    Parameters
    ----------
    value : object
        Candidate seed. It must be an integer (not ``bool``) with
        ``0 <= value < 2**63``.

    Returns
    -------
    int
        The validated seed.

    Raises
    ------
    ValueError
        If ``value`` is not an integer or is out of range.

    Examples
    --------
    >>> validate_seed(0)
    0
    """
    number = _as_int(value, "seed")
    if not 0 <= number < SEED_UPPER_BOUND:
        raise ValueError(f"expected seed with 0 <= seed < 2**63, got {number}")
    return number


def as_float_array(value: object, name: str) -> npt.NDArray[np.float64]:
    """Convert nested numeric data to a new ``float64`` array.

    Parameters
    ----------
    value : object
        Array-like data such as nested lists of numbers. Booleans and strings
        are rejected so that malformed serialized data is not silently coerced.
    name : str
        Name of the value, used in the error message.

    Returns
    -------
    numpy.ndarray
        A freshly allocated ``float64`` array (never a view of ``value``).

    Raises
    ------
    ValueError
        If ``value`` cannot be converted to a rectangular numeric array.

    Examples
    --------
    >>> as_float_array([[1, 2], [3, 4]], "bounds").dtype
    dtype('float64')
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            raise ValueError(
                f"expected {name} to contain real numbers, got dtype {value.dtype}"
            )
        return np.array(value, dtype=np.float64)
    _reject_non_numeric(value, name)
    try:
        return np.array(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"expected {name} to be a rectangular array of numbers: {error}"
        ) from error


def unit_bounds(n_dim: int) -> npt.NDArray[np.float64]:
    """Return the bounds of the unit cube ``[0, 1]^n_dim``.

    Parameters
    ----------
    n_dim : int
        Number of dimensions.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_dim, 2)`` whose rows are ``(0.0, 1.0)``.

    Examples
    --------
    >>> unit_bounds(2).tolist()
    [[0.0, 1.0], [0.0, 1.0]]
    """
    bounds = np.zeros((n_dim, 2), dtype=np.float64)
    bounds[:, 1] = 1.0
    return bounds


def validate_points(
    points: npt.ArrayLike,
    bounds: npt.NDArray[np.float64],
    *,
    names: tuple[str, ...] = (),
) -> npt.NDArray[np.float64]:
    """Validate a point set against box bounds and return a ``float64`` copy.

    Parameters
    ----------
    points : array_like
        Point set of shape ``(n_samples, n_dim)`` with ``n_samples >= 1``.
    bounds : numpy.ndarray
        Already validated bounds of shape ``(n_dim, 2)``.
    names : tuple of str, optional
        Column names for diagnostics.

    Returns
    -------
    numpy.ndarray
        A new writable ``float64`` array of shape ``(n_samples, n_dim)``.

    Raises
    ------
    ValueError
        If the shape is wrong, a value is not finite, or a value lies outside
        ``bounds`` (bounds are inclusive).

    Examples
    --------
    >>> validate_points([[0.5, 0.25]], unit_bounds(2)).shape
    (1, 2)
    """
    array = as_float_array(points, "points")
    n_dim = bounds.shape[0]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != n_dim:
        raise ValueError(
            f"expected points of shape (n_samples, {n_dim}) with n_samples >= 1, "
            f"got {array.shape}"
        )
    return _check_point_values(array, bounds, names)


def _check_point_values(
    array: npt.NDArray[np.float64],
    bounds: npt.NDArray[np.float64],
    names: tuple[str, ...] = (),
) -> npt.NDArray[np.float64]:
    """Check a shape-validated copy in place and return it."""
    finite = np.isfinite(array)
    if not np.all(finite):
        row, column = np.argwhere(~finite)[0]
        raise ValueError(
            f"expected finite points, got {array[row, column]} "
            f"at row {row}, dimension {column}"
            + (f" ({names[column]!r})" if names else "")
        )
    outside = (array < bounds[:, 0]) | (array > bounds[:, 1])
    if np.any(outside):
        row, column = np.argwhere(outside)[0]
        raise ValueError(
            f"expected points within bounds, got {array[row, column]!r} at row {row}, "
            f"dimension {column} outside [{bounds[column, 0]!r}, "
            f"{bounds[column, 1]!r}]" + (f" ({names[column]!r})" if names else "")
        )
    return array


def validate_unit_points(points: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Validate a point set in the unit cube and return a ``float64`` copy.

    Parameters
    ----------
    points : array_like
        Point set of shape ``(n_samples, n_dim)`` with every value in
        ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        A new writable ``float64`` array of shape ``(n_samples, n_dim)``.

    Raises
    ------
    ValueError
        If the array is not two-dimensional with at least one row and one
        column, or a value is not finite or lies outside ``[0, 1]``.

    Examples
    --------
    >>> validate_unit_points([[0.0, 1.0]]).tolist()
    [[0.0, 1.0]]
    """
    array = as_float_array(points, "points")
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(
            "expected points of shape (n_samples, n_dim) with n_samples >= 1 and "
            f"n_dim >= 1, got {array.shape}"
        )
    return _check_point_values(array, unit_bounds(array.shape[1]))


def _as_int(value: object, name: str) -> int:
    # np.timedelta64 subclasses np.signedinteger, so check the dtype kind too.
    if (
        isinstance(value, bool | np.bool_)
        or not isinstance(value, int | np.integer)
        or (isinstance(value, np.integer) and value.dtype.kind not in "iu")
    ):
        raise ValueError(
            f"expected {name} to be an integer, got {type(value).__name__}"
        )
    return int(value)


def _reject_non_numeric(value: object, name: str) -> None:
    if isinstance(value, np.ndarray | np.generic):
        if value.dtype.kind not in "iuf":
            raise ValueError(
                f"expected {name} to contain real numbers, got dtype {value.dtype}"
            )
        return
    if isinstance(value, bool | str | bytes | complex):
        raise ValueError(
            f"expected {name} to contain only numbers, got {type(value).__name__}"
        )
    if isinstance(value, Sequence):
        for item in value:
            _reject_non_numeric(item, name)
