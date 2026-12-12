"""Tests for optiseed.strategies.maxpro."""

import itertools

import numpy as np
import pytest

from optiseed.core.config import MaxProConfig
from optiseed.metrics.maxpro import log_maxpro_criterion
from optiseed.strategies import maxpro
from optiseed.strategies.maxpro import (
    FINAL_TEMPERATURE,
    INITIAL_TEMPERATURE,
    anneal_swaps,
    annealing_temperature,
    initial_design,
    refine_continuous,
    sample_unit,
)


def _is_latin_hypercube(points: np.ndarray) -> bool:
    n_samples = points.shape[0]
    cells = np.floor(points * n_samples).astype(int)
    return all(sorted(column) == list(range(n_samples)) for column in cells.T.tolist())


def test_annealing_schedule_is_geometric_and_decreasing() -> None:
    temperatures = [annealing_temperature(i, 5) for i in range(5)]
    assert temperatures[0] == INITIAL_TEMPERATURE
    np.testing.assert_allclose(temperatures[-1], FINAL_TEMPERATURE, rtol=1e-12)
    assert all(a > b for a, b in itertools.pairwise(temperatures))
    np.testing.assert_allclose(
        np.diff(np.log(temperatures)), np.log(0.01) / 4, rtol=1e-12
    )
    assert annealing_temperature(0, 1) == INITIAL_TEMPERATURE


@pytest.mark.parametrize(
    ("n_samples", "n_dim", "seed"), [(8, 2, 0), (15, 4, 1), (5, 1, 2)]
)
def test_stage_one_does_not_worsen_and_keeps_latin_hypercube(
    n_samples: int, n_dim: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    start = initial_design(n_samples, n_dim, rng)
    annealed = anneal_swaps(start, 300, rng)
    assert log_maxpro_criterion(annealed) <= log_maxpro_criterion(start)
    assert _is_latin_hypercube(annealed)
    assert np.array_equal(np.sort(annealed, axis=0), np.sort(start, axis=0))


def test_stage_one_improves_a_poor_design() -> None:
    start = (np.arange(10)[:, np.newaxis] + 0.5) / 10 * np.ones((1, 3))
    annealed = anneal_swaps(start, 500, np.random.default_rng(0))
    assert log_maxpro_criterion(annealed) < log_maxpro_criterion(start)


def test_stage_one_does_not_modify_input() -> None:
    start = initial_design(6, 2, np.random.default_rng(0))
    copy = start.copy()
    anneal_swaps(start, 100, np.random.default_rng(1))
    assert np.array_equal(start, copy)


@pytest.mark.parametrize(
    ("n_samples", "n_dim", "seed"), [(8, 2, 0), (15, 4, 1), (5, 1, 2)]
)
def test_stage_two_does_not_worsen(n_samples: int, n_dim: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    start = anneal_swaps(initial_design(n_samples, n_dim, rng), 200, rng)
    refined = refine_continuous(start, 100)
    assert log_maxpro_criterion(refined) <= log_maxpro_criterion(start)
    assert np.all((refined >= 0.0) & (refined <= 1.0))


def test_stage_two_improves_typical_design() -> None:
    rng = np.random.default_rng(0)
    start = anneal_swaps(initial_design(10, 2, rng), 200, rng)
    refined = refine_continuous(start, 200)
    assert log_maxpro_criterion(refined) < log_maxpro_criterion(start)


def test_stage_two_keeps_input_when_no_improvement() -> None:
    # Two points at opposite corners are already optimal.
    start = np.array([[0.0, 0.0], [1.0, 1.0]])
    refined = refine_continuous(start, 50)
    assert np.array_equal(refined, start)
    assert refined is not start


def test_continuous_false_skips_stage_two(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(points: np.ndarray, max_iterations: int) -> np.ndarray:
        raise AssertionError("stage 2 must not run")

    monkeypatch.setattr(maxpro, "refine_continuous", fail)
    config = MaxProConfig(swap_iterations=200, continuous=False)
    points = sample_unit(9, 3, config, np.random.default_rng(0))
    assert _is_latin_hypercube(points)

    rng = np.random.default_rng(0)
    expected = anneal_swaps(initial_design(9, 3, rng), 200, rng)
    assert np.array_equal(points, expected)


def test_continuous_true_runs_both_stages() -> None:
    config = MaxProConfig(swap_iterations=200, max_iterations=50)
    points = sample_unit(9, 3, config, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    stage_one = anneal_swaps(initial_design(9, 3, rng), 200, rng)
    assert np.array_equal(points, refine_continuous(stage_one, 50))


def test_single_sample_returns_initial_point(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> np.ndarray:
        raise AssertionError("no optimization for n_samples = 1")

    monkeypatch.setattr(maxpro, "anneal_swaps", fail)
    monkeypatch.setattr(maxpro, "refine_continuous", fail)
    points = sample_unit(1, 3, MaxProConfig(), np.random.default_rng(4))
    expected = initial_design(1, 3, np.random.default_rng(4))
    assert np.array_equal(points, expected)
