"""Tests of :func:`optiseed.api.evaluate` and :func:`evaluate_points`."""

import math
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from optiseed import api
from optiseed.core import validation
from optiseed.metrics import covering
from optiseed.metrics.covering import covering_radius
from optiseed.metrics.discrepancy import centered_discrepancy
from optiseed.metrics.distance import min_distance
from optiseed.metrics.maxpro import maxpro_criterion
from optiseed.metrics.projection import projection_2d_min_distance

SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0], [0.0, 1e-3]]))


@pytest.mark.parametrize("method", api.list_methods())
def test_evaluate_matches_evaluate_points_and_metrics(method: Any) -> None:
    design = api.sample(9, SPACE, method, seed=4)
    report = api.evaluate(design)
    assert report == api.evaluate_points(design.points, space=design.space)

    unit = SPACE.to_unit_cube(design.points)
    assert report == api.QualityReport(
        n_samples=9,
        n_dim=3,
        centered_discrepancy=centered_discrepancy(unit),
        min_distance=min_distance(unit),
        covering_radius=covering_radius(unit),
        projection_2d_min_distance=projection_2d_min_distance(unit),
        maxpro_criterion=maxpro_criterion(unit),
    )


def test_metrics_use_normalized_points() -> None:
    space = api.Space(np.array([[0.0, 10.0], [10.0, 30.0]]))
    report = api.evaluate_points([[0.0, 10.0], [5.0, 20.0]], space=space)
    assert report.n_samples == 2
    assert report.n_dim == 2
    assert report.min_distance is not None
    assert report.maxpro_criterion is not None
    np.testing.assert_allclose(report.min_distance, math.sqrt(0.5), rtol=1e-15)
    np.testing.assert_allclose(report.maxpro_criterion, 4.0, rtol=1e-12)
    # The farthest point of the unit square is the corner (1, 1) or (1, 0).
    np.testing.assert_allclose(report.covering_radius, math.sqrt(0.5), rtol=1e-15)


def test_single_point_and_dimension_give_none() -> None:
    one_point = api.evaluate_points(
        [[0.5, 0.5]], space=api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
    )
    assert one_point.min_distance is None
    assert one_point.projection_2d_min_distance is None
    assert one_point.maxpro_criterion is None
    np.testing.assert_allclose(one_point.covering_radius, math.sqrt(0.5), rtol=1e-15)
    one_dim = api.evaluate_points(
        [[0.0], [1.0]], space=api.Space(np.array([[0.0, 1.0]]))
    )
    assert one_dim.min_distance == 1.0
    assert one_dim.projection_2d_min_distance is None


@pytest.mark.parametrize(
    "points",
    [
        [[0.0, 0.0, 0.0]],  # out of bounds in dimension 1
        [[0.0, 150.0]],  # wrong number of columns
        [[0.0, 150.0, math.nan]],
    ],
)
def test_invalid_points_are_rejected(points: Any) -> None:
    with pytest.raises(ValueError, match="points"):
        api.evaluate_points(points, space=SPACE)


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="expected a Design"):
        api.evaluate("design.json")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected space to be a Space"):
        api.evaluate_points([[0.5]], space=[[0.0, 1.0]])  # type: ignore[arg-type]


def test_covering_radius_above_sobol_dimension_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: SciPy's Sobol' engine supports at most 21201 dimensions;
    # above that the covering radius falls back to uniform probes. A small
    # probe count keeps the test fast.
    monkeypatch.setattr(covering, "PROBE_COUNT", 16)
    n_dim = covering.SOBOL_MAX_DIM + 1
    space = api.Space(np.array([[0.0, 1.0]] * n_dim))
    report = api.evaluate_points(np.full((1, n_dim), 0.5), space=space)
    assert report.n_dim == n_dim
    # Every probe lies in the cube, so its distance to the centre is at most
    # half the cube diagonal.
    assert 0.0 < report.covering_radius <= math.sqrt(n_dim) / 2.0


def test_two_dimensional_report_validates_and_measures_once() -> None:
    space = api.Space(np.array([[0.0, 1.0]] * 2))
    points = np.array([[0.0, 0.0], [0.3, 0.4]])
    with (
        patch.object(
            validation, "as_float_array", wraps=validation.as_float_array
        ) as convert,
        patch.object(api, "_projection_2d_min_distance") as project,
    ):
        report = api.evaluate_points(points, space=space)
    convert.assert_called_once()
    project.assert_not_called()
    assert report.min_distance == report.projection_2d_min_distance == 0.5
