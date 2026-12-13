"""Tests for optiseed.metrics.projection."""

import numpy as np
import pytest

from optiseed.metrics.projection import projection_2d_min_distance


def test_one_dimension_is_none() -> None:
    assert projection_2d_min_distance([[0.1], [0.9]]) is None


def test_one_point_is_none() -> None:
    assert projection_2d_min_distance([[0.1, 0.2, 0.3]]) is None


def test_known_example() -> None:
    # Per-projection minima: (x0, x1) -> 0.5, (x0, x2) -> |(0, 0.2)| = 0.2,
    # (x1, x2) -> |(0.4, 0.1)| = 0.412...; the overall minimum is 0.2.
    points = [[0.0, 0.0, 0.0], [0.3, 0.4, 0.1], [0.3, 1.0, 0.3]]
    value = projection_2d_min_distance(points)
    assert value is not None
    np.testing.assert_allclose(value, 0.2, rtol=1e-12)


def test_two_dimensions_equals_full_distance() -> None:
    points = [[0.0, 0.0], [0.6, 0.8], [1.0, 1.0]]
    value = projection_2d_min_distance(points)
    assert value is not None
    np.testing.assert_allclose(value, np.hypot(0.4, 0.2), rtol=1e-12)


def test_rejects_invalid_points() -> None:
    with pytest.raises(ValueError, match="finite"):
        projection_2d_min_distance([[0.1, np.nan]])


def test_large_design_with_duplicate_only_in_projection() -> None:
    points = np.random.default_rng(8).random((2048, 3))
    points[-1, 1:] = points[0, 1:]
    assert points[-1, 0] != points[0, 0]
    assert projection_2d_min_distance(points) == 0.0
