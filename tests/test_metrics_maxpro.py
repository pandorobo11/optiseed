"""Tests for optiseed.metrics.maxpro."""

import math

import numpy as np
import numpy.typing as npt
import pytest
from scipy.optimize import approx_fprime

from optiseed.metrics.maxpro import (
    log_maxpro_criterion,
    log_maxpro_value_and_gradient,
    maxpro_criterion,
)


def _psi(points: npt.ArrayLike) -> float:
    value = maxpro_criterion(points)
    assert value is not None
    return value


def _direct_psi(points: np.ndarray) -> float:
    """Paper eq. (5) evaluated literally."""
    n, p = points.shape
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1.0 / float(np.prod((points[i] - points[j]) ** 2))
    return float((total / math.comb(n, 2)) ** (1.0 / p))


def test_hand_computed_two_points() -> None:
    # One pair, product of squared differences 0.25 * 0.25 -> 1 / 0.0625 = 16.
    np.testing.assert_allclose(_psi([[0.0, 0.0], [0.5, 0.5]]), 4.0, rtol=1e-12)


def test_hand_computed_three_points_one_dimension() -> None:
    # (4 + 1 + 4) / 3 = 3.
    np.testing.assert_allclose(_psi([[0.0], [0.5], [1.0]]), 3.0, rtol=1e-12)


def test_matches_literal_formula() -> None:
    points = np.random.default_rng(3).random((7, 3))
    np.testing.assert_allclose(_psi(points), _direct_psi(points), rtol=1e-12)


def test_shared_coordinate_gives_inf() -> None:
    assert maxpro_criterion([[0.1, 0.2], [0.3, 0.2], [0.9, 0.7]]) == math.inf


def test_overflowing_psi_gives_inf() -> None:
    assert maxpro_criterion([[0.0], [1e-200]]) == math.inf


def test_one_point_is_none() -> None:
    assert maxpro_criterion([[0.5, 0.5]]) is None


def test_permutation_invariance() -> None:
    rng = np.random.default_rng(4)
    points = rng.random((10, 4))
    permuted = points[rng.permutation(10)]
    np.testing.assert_allclose(_psi(permuted), _psi(points), rtol=1e-12)


def test_log_domain_handles_tiny_differences() -> None:
    # The first pair contributes 1 / 1e-400, which underflows outside the log
    # domain; the other two pairs contribute about 1 each (negligible).
    points = np.array([[0.0, 0.0], [1e-100, 1e-100], [1.0, 1.0]])
    value = log_maxpro_criterion(points)
    expected = (400 * math.log(10) - math.log(3)) / 2
    np.testing.assert_allclose(value, expected, rtol=1e-12)


def test_log_domain_avoids_squared_underflow() -> None:
    # (1e-200)**2 underflows to 0, but psi = (1 / (1e-200**2 * 1))**(1/2) = 1e200.
    points = np.array([[0.0, 0.0], [1e-200, 1.0]])
    value = log_maxpro_criterion(points)
    np.testing.assert_allclose(value, 200 * math.log(10), rtol=1e-12)
    gradient_value, gradient = log_maxpro_value_and_gradient(points)
    np.testing.assert_allclose(gradient_value, value, rtol=1e-12)
    assert np.all(np.isfinite(gradient))


def test_value_and_gradient() -> None:
    points = np.random.default_rng(5).random((6, 3))
    value, gradient = log_maxpro_value_and_gradient(points)
    np.testing.assert_allclose(value, log_maxpro_criterion(points), rtol=1e-12)

    def objective(flat: np.ndarray) -> float:
        return log_maxpro_criterion(flat.reshape(6, 3))

    numeric = approx_fprime(points.ravel(), objective, 1e-7)
    np.testing.assert_allclose(gradient.ravel(), numeric, rtol=1e-4, atol=1e-4)


def test_value_and_gradient_with_shared_coordinate() -> None:
    points = np.array([[0.1, 0.2], [0.3, 0.2]])
    value, gradient = log_maxpro_value_and_gradient(points)
    assert value == math.inf
    assert np.array_equal(gradient, np.zeros((2, 2)))


def test_rejects_invalid_points() -> None:
    with pytest.raises(ValueError, match="outside"):
        maxpro_criterion([[2.0]])
