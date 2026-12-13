"""Tests for optiseed.metrics.distance."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from optiseed.metrics.distance import min_distance


def test_duplicate_points_give_zero() -> None:
    assert min_distance([[0.1, 0.2], [0.5, 0.5], [0.1, 0.2]]) == 0.0


def test_known_three_points() -> None:
    points = [[0.0, 0.0], [0.6, 0.8], [0.0, 1.0]]
    value = min_distance(points)
    assert value is not None
    np.testing.assert_allclose(value, np.sqrt(0.6**2 + 0.2**2), rtol=1e-12)


def test_one_point_is_none() -> None:
    assert min_distance([[0.3, 0.3]]) is None


def test_rejects_invalid_points() -> None:
    with pytest.raises(ValueError, match="shape"):
        min_distance([0.1, 0.2])


@pytest.mark.parametrize("n_dim", [2, 6, 7, 20])
def test_large_design_matches_full_triangle(n_dim: int) -> None:
    # A one-row final tile has no within-tile pairs.
    points = np.random.default_rng(4).random((2049, n_dim))
    assert min_distance(points) == pytest.approx(pdist(points).min(), rel=1e-15)
    points[-1] = points[0]
    assert min_distance(points) == 0.0


@pytest.mark.parametrize("n_dim", [2, 10])
def test_large_tied_and_underflowing_distances(n_dim: int) -> None:
    points = np.zeros((2048, n_dim))
    points[:, 0] = np.arange(len(points)) / 2048
    assert min_distance(points) == 1 / 2048
    points[-1, 0] = 1e-150
    assert min_distance(points) == 1e-150
    # Match pdist when squaring a subnormal separation rounds to zero.
    points[-1, 0] = np.finfo(float).smallest_subnormal
    assert min_distance(points) == 0.0
    points[-1, 0] = np.finfo(float).max
    with pytest.raises(ValueError, match="within bounds"):
        min_distance(points)
