"""Tests for optiseed.metrics.discrepancy."""

import numpy as np
import pytest
from scipy.stats import qmc

from optiseed.core.space import Space
from optiseed.metrics.discrepancy import centered_discrepancy


def test_matches_scipy_on_known_points() -> None:
    points = np.array([[0.1, 0.2], [0.4, 0.9], [0.7, 0.5], [0.95, 0.05]])
    assert centered_discrepancy(points) == float(qmc.discrepancy(points, method="CD"))


def test_single_point() -> None:
    points = np.array([[0.5, 0.5, 0.5]])
    assert centered_discrepancy(points) == float(qmc.discrepancy(points, method="CD"))


def test_non_unit_bounds_use_normalized_points() -> None:
    space = Space(np.array([[-5.0, 5.0], [100.0, 200.0]]))
    unit = np.random.default_rng(0).random((16, 2))
    points = space.from_unit_cube(unit)
    expected = float(qmc.discrepancy(unit, method="CD"))
    np.testing.assert_allclose(
        centered_discrepancy(space.to_unit_cube(points)), expected, rtol=1e-12
    )


def test_uniform_grid_beats_clustered_points() -> None:
    grid = (np.arange(8)[:, np.newaxis] + 0.5) / 8
    clustered = np.full((8, 1), 0.1) + np.arange(8)[:, np.newaxis] * 0.01
    assert centered_discrepancy(grid) < centered_discrepancy(clustered)


def test_rejects_points_outside_unit_cube() -> None:
    with pytest.raises(ValueError, match="outside"):
        centered_discrepancy([[0.5, 1.5]])
