"""Tests for optiseed.core.validation."""

import numpy as np
import pytest

from optiseed.core.validation import (
    as_float_array,
    unit_bounds,
    validate_bool,
    validate_points,
    validate_positive_int,
    validate_seed,
    validate_unit_points,
)


@pytest.mark.parametrize("value", [1, 7, np.int64(3)])
def test_validate_positive_int_accepts_integers(value: object) -> None:
    result = validate_positive_int(value, "n")
    assert result == value
    assert type(result) is int


@pytest.mark.parametrize("value", [True, False, 2.0, "3", None, np.bool_(True)])
def test_validate_positive_int_rejects_non_integers(value: object) -> None:
    with pytest.raises(ValueError, match="expected n to be an integer"):
        validate_positive_int(value, "n")


@pytest.mark.parametrize("value", [0, -1])
def test_validate_positive_int_rejects_non_positive(value: int) -> None:
    with pytest.raises(ValueError, match="expected n to be a positive integer"):
        validate_positive_int(value, "n")


@pytest.mark.parametrize("value", [True, False, np.bool_(False)])
def test_validate_bool_accepts_bools(value: object) -> None:
    result = validate_bool(value, "flag")
    assert result == bool(value)
    assert type(result) is bool


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_validate_bool_rejects_non_bools(value: object) -> None:
    with pytest.raises(ValueError, match="expected flag to be a bool"):
        validate_bool(value, "flag")


def test_validate_seed_bounds() -> None:
    assert validate_seed(0) == 0
    assert validate_seed(2**63 - 1) == 2**63 - 1
    with pytest.raises(ValueError, match="0 <= seed < 2\\*\\*63"):
        validate_seed(2**63)
    with pytest.raises(ValueError, match="0 <= seed < 2\\*\\*63"):
        validate_seed(-1)
    with pytest.raises(ValueError, match="integer"):
        validate_seed(True)


def test_as_float_array_copies_and_converts() -> None:
    source = np.array([[1, 2]], dtype=np.int64)
    result = as_float_array(source, "x")
    assert result.dtype == np.float64
    result[0, 0] = 5.0
    assert source[0, 0] == 1
    assert as_float_array(((1, 2.5),), "x").tolist() == [[1.0, 2.5]]


@pytest.mark.parametrize(
    "value",
    [
        [[True, 1.0]],
        ["1.0"],
        [[b"1"]],
        np.array([True, False]),
        np.array(["a"]),
        np.array([1.0], dtype=object),
        [1j],
        [np.complex128(1.0)],
        [np.array([True, False])],
        [np.array([1 + 2j])],
        [np.timedelta64(1, "ns")],
    ],
)
def test_as_float_array_rejects_non_numeric(value: object) -> None:
    with pytest.raises(ValueError, match="expected x to"):
        as_float_array(value, "x")


@pytest.mark.parametrize("value", [[[1.0, 2.0], [3.0]], [[10**400]], {"a": 1}])
def test_as_float_array_rejects_unconvertible(value: object) -> None:
    with pytest.raises(ValueError, match="rectangular array of numbers"):
        as_float_array(value, "x")


def test_unit_bounds() -> None:
    assert unit_bounds(3).tolist() == [[0.0, 1.0]] * 3


@pytest.mark.parametrize(
    "points", [[0.5, 0.5], [[0.5]], np.empty((0, 2)), [[[0.5, 0.5]]]]
)
def test_validate_points_rejects_wrong_shape(points: object) -> None:
    with pytest.raises(ValueError, match="expected points of shape \\(n_samples, 2\\)"):
        validate_points(points, unit_bounds(2))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_validate_points_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="row 1, dimension 0"):
        validate_points([[0.5, 0.5], [bad, 0.5]], unit_bounds(2))


def test_validate_points_rejects_out_of_bounds() -> None:
    with pytest.raises(ValueError, match="row 0, dimension 1 outside"):
        validate_points([[0.5, 1.5]], unit_bounds(2))


def test_validate_points_accepts_inclusive_bounds_and_copies() -> None:
    source = np.array([[0.0, 1.0]])
    result = validate_points(source, unit_bounds(2))
    assert np.array_equal(result, source)
    assert result is not source
    assert result.flags.writeable


@pytest.mark.parametrize("points", [[0.5], np.empty((1, 0)), np.empty((0, 1))])
def test_validate_unit_points_rejects_wrong_shape(points: object) -> None:
    with pytest.raises(ValueError, match="n_samples >= 1 and n_dim >= 1"):
        validate_unit_points(points)  # type: ignore[arg-type]


def test_validate_unit_points_rejects_outside_unit_cube() -> None:
    with pytest.raises(ValueError, match="outside"):
        validate_unit_points([[-0.1]])


@pytest.mark.parametrize("value", [np.timedelta64(1, "ns"), np.timedelta64(1, "D")])
def test_integers_reject_timedelta(value: object) -> None:
    with pytest.raises(ValueError, match="integer"):
        validate_seed(value)
    with pytest.raises(ValueError, match="integer"):
        validate_positive_int(value, "n")


def test_as_float_array_accepts_nested_real_arrays() -> None:
    result = as_float_array([np.array([1, 2]), np.array([3.0, 4.0])], "x")
    assert result.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_unit_points_own_a_writable_copy() -> None:
    points = np.array([[0.25, 0.5]])
    points.flags.writeable = False
    validated = validate_unit_points(points)
    validated[0, 0] = 1.0
    assert points[0, 0] == 0.25
