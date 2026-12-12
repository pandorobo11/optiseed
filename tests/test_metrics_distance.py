"""Tests for optiseed.metrics.distance."""

import numpy as np
import pytest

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
