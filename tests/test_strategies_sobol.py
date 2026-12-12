"""Tests for optiseed.strategies.sobol."""

import warnings

import numpy as np
from scipy.stats import qmc

from optiseed.core.config import SobolConfig
from optiseed.strategies.sobol import sample_unit


def test_unscrambled_prefix_matches_scipy() -> None:
    points = sample_unit(8, 2, SobolConfig(scramble=False), np.random.default_rng(0))
    expected = qmc.Sobol(2, scramble=False).random(8)
    assert np.array_equal(points, expected)
    assert np.array_equal(points[0], [0.0, 0.0])


def test_scrambled_matches_scipy_with_same_generator() -> None:
    points = sample_unit(8, 3, SobolConfig(), np.random.default_rng(5))
    expected = qmc.Sobol(3, scramble=True, rng=np.random.default_rng(5)).random(8)
    assert np.array_equal(points, expected)


def test_non_power_of_two_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        points = sample_unit(5, 2, SobolConfig(), np.random.default_rng(0))
    assert points.shape == (5, 2)


def test_first_points_are_prefix_of_longer_run() -> None:
    config = SobolConfig()
    short = sample_unit(3, 2, config, np.random.default_rng(1))
    long = sample_unit(8, 2, config, np.random.default_rng(1))
    assert np.array_equal(short, long[:3])
