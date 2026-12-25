"""Tests for optiseed.metrics.discrepancy."""

import numpy as np
import pytest
from scipy.stats import qmc

from optiseed.metrics.discrepancy import centered_discrepancy


def test_matches_scipy_on_known_points() -> None:
    points = np.array([[0.1, 0.2], [0.4, 0.9], [0.7, 0.5], [0.95, 0.05]])
    assert centered_discrepancy(points) == float(qmc.discrepancy(points, method="CD"))


def test_single_point() -> None:
    points = np.array([[0.5, 0.5, 0.5]])
    assert centered_discrepancy(points) == float(qmc.discrepancy(points, method="CD"))


def test_rejects_points_outside_unit_cube() -> None:
    with pytest.raises(ValueError, match="outside"):
        centered_discrepancy([[0.5, 1.5]])
