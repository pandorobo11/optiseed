"""Tests for optiseed.metrics.covering."""

import math
import time

import numpy as np
import pytest

from optiseed.metrics.covering import (
    MAX_CORNER_DIM,
    PROBE_LOG2_COUNT,
    _probes,
    covering_radius,
)


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        ([[0.5]], 0.5),
        ([[0.25], [0.75]], 0.25),
        ([[0.0], [1.0]], 0.5),
        ([[0.5, 0.5]], math.sqrt(2.0) / 2.0),
        ([[0.5, 0.5, 0.5]], math.sqrt(3.0) / 2.0),
    ],
)
def test_analytic_values(points: list[list[float]], expected: float) -> None:
    # The farthest point of the cube is a corner (or 0.5 in [0, 1]), which is
    # probed, so the estimate is exact.
    np.testing.assert_allclose(covering_radius(points), expected, rtol=1e-15)


def test_interior_maximum_in_one_dimension() -> None:
    # The widest gap is between 0.0 and 0.6; its midpoint 0.3 lies on the
    # Sobol' probe grid of spacing 2**-14 to within 2**-15.
    value = covering_radius([[0.0], [0.6], [1.0]])
    assert 0.3 - 2.0**-15 <= value <= 0.3


def test_bounded_by_dense_grid_in_two_dimensions() -> None:
    points = np.random.default_rng(0).random((30, 2))
    estimate = covering_radius(points)
    size = 1001
    axis = np.linspace(0.0, 1.0, size)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    nearest = np.min(
        np.linalg.norm(grid[:, np.newaxis, :] - points[np.newaxis, :, :], axis=2),
        axis=1,
    )
    grid_value = float(np.max(nearest))
    # Every point of the cube is within half a grid diagonal of the grid, so
    # grid_value + half_diagonal bounds the true covering radius from above.
    half_diagonal = math.sqrt(2.0) / (2.0 * (size - 1))
    assert estimate <= grid_value + half_diagonal
    assert estimate >= grid_value - 0.01


def test_lower_bound_of_true_value_for_any_probe() -> None:
    points = np.random.default_rng(1).random((50, 4))
    probes = np.random.default_rng(2).random((5000, 4))
    nearest = np.min(
        np.linalg.norm(probes[:, np.newaxis, :] - points[np.newaxis, :, :], axis=2),
        axis=1,
    )
    # Any point of the cube gives a lower bound; the estimate should be at
    # least as good as 5000 random probes in four dimensions.
    assert covering_radius(points) >= float(np.max(nearest)) - 1e-12


def test_deterministic() -> None:
    points = np.random.default_rng(3).random((40, 5))
    assert covering_radius(points) == covering_radius(points.copy())


def test_more_points_do_not_increase_value() -> None:
    points = np.random.default_rng(4).random((40, 3))
    extra = np.vstack([points, np.random.default_rng(5).random((40, 3))])
    assert covering_radius(extra) <= covering_radius(points)


@pytest.mark.parametrize("n_dim", [1, 2, MAX_CORNER_DIM, MAX_CORNER_DIM + 1])
def test_probe_set(n_dim: int) -> None:
    probes = _probes(n_dim)
    n_corners = 2**n_dim if n_dim <= MAX_CORNER_DIM else 0
    assert probes.shape == (2**PROBE_LOG2_COUNT + n_corners, n_dim)
    assert np.all((probes >= 0.0) & (probes <= 1.0))
    if n_corners:
        corners = probes[-n_corners:]
        assert np.all((corners == 0.0) | (corners == 1.0))
        assert len({tuple(row) for row in corners}) == n_corners


def test_runtime_is_reasonable_in_high_dimensions() -> None:
    points = np.random.default_rng(6).random((2000, 20))
    start = time.perf_counter()
    value = covering_radius(points)
    assert time.perf_counter() - start < 10.0
    assert 0.0 < value <= math.sqrt(20.0)


@pytest.mark.parametrize(
    ("points", "match"),
    [
        ([0.1, 0.2], "shape"),
        (np.empty((0, 2)), "shape"),
        ([[0.1, 1.5]], "within bounds"),
        ([[0.1, float("nan")]], "finite"),
    ],
)
def test_rejects_invalid_points(points: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        covering_radius(points)  # type: ignore[arg-type]
