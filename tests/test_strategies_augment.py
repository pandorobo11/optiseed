"""Tests of augmentation in the strategies layer and of the shared greedy helpers."""

import itertools
import math

import numpy as np
import pytest

from optiseed.core.config import (
    AUGMENT_METHODS,
    BestCandidateConfig,
    GFPConfig,
    MaxProConfig,
)
from optiseed.metrics.maxpro import log_maxpro_criterion, log_maxpro_value_and_gradient
from optiseed.strategies import _greedy, best_candidate, gfp, maxpro, registry
from optiseed.strategies._greedy import (
    farthest_first_continue,
    farthest_first_from_fixed,
    maxpro_greedy_select,
    nearest_squared_distances,
)


class _RecordingSampler:
    def __init__(self) -> None:
        self.requests: list[tuple[int, int]] = []

    def __call__(self, count: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
        self.requests.append((count, n_dim))
        return rng.random((count, n_dim))


def _brute_log_psi(points: np.ndarray, n_fixed: int) -> float:
    n_samples, n_dim = points.shape
    total = 0.0
    count = 0
    for i, j in itertools.combinations(range(n_samples), 2):
        if j < n_fixed:
            continue
        total += 1.0 / float(np.prod((points[i] - points[j]) ** 2))
        count += 1
    return float(math.log(total / count) / n_dim)


# --- registry ---------------------------------------------------------------


def test_registry_augment_methods_match_core_table() -> None:
    assert tuple(registry.list_augment_methods()) == AUGMENT_METHODS
    for name in registry.list_methods():
        spec = registry.get_method(name)
        assert (spec.augment is None) == bool(spec.augment_unsupported)


# --- metrics with fixed rows --------------------------------------------------


@pytest.mark.parametrize("n_fixed", [0, 1, 3, 4])
def test_restricted_criterion_matches_brute_force(n_fixed: int) -> None:
    points = np.random.default_rng(n_fixed).random((5, 3))
    np.testing.assert_allclose(
        log_maxpro_criterion(points, n_fixed), _brute_log_psi(points, n_fixed)
    )
    value, _ = log_maxpro_value_and_gradient(points, n_fixed)
    np.testing.assert_allclose(value, _brute_log_psi(points, n_fixed))


def test_restricted_criterion_ignores_coincident_fixed_rows() -> None:
    points = np.array([[0.2, 0.2], [0.2, 0.8], [0.6, 0.5]])
    assert log_maxpro_criterion(points) == math.inf
    assert math.isfinite(log_maxpro_criterion(points, 2))
    value, gradient = log_maxpro_value_and_gradient(points, 2)
    assert math.isfinite(value)
    assert np.all(np.isfinite(gradient))
    infinite, zero = log_maxpro_value_and_gradient(points)
    assert infinite == math.inf
    assert not np.any(zero)


def test_restricted_gradient_matches_finite_differences() -> None:
    points = np.random.default_rng(3).random((6, 2))
    _, gradient = log_maxpro_value_and_gradient(points, 3)
    step = 1e-7
    for row, column in itertools.product(range(3, 6), range(2)):
        shifted = points.copy()
        shifted[row, column] += step
        numeric = (
            log_maxpro_criterion(shifted, 3) - log_maxpro_criterion(points, 3)
        ) / step
        np.testing.assert_allclose(gradient[row, column], numeric, rtol=1e-4, atol=1e-6)


# --- greedy helpers -----------------------------------------------------------


def test_nearest_squared_distances_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    candidates, fixed = rng.random((10, 2)), rng.random((3, 2))
    expected = nearest_squared_distances(candidates, fixed)
    monkeypatch.setattr(_greedy, "_CHUNK_SIZE", 3)
    np.testing.assert_array_equal(
        nearest_squared_distances(candidates, fixed), expected
    )
    brute = ((candidates[:, None, :] - fixed[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    np.testing.assert_allclose(expected, brute)


def test_farthest_first_from_fixed_starts_farthest_from_fixed() -> None:
    # Binary-exact values, so that the ties below are exact.
    candidates = np.array([[0.0], [0.375], [1.0], [0.625]])
    order = farthest_first_from_fixed(candidates, 3, np.array([[0.0625], [0.9375]]))
    # 0.375 and 0.625 tie, then 0.0 and 1.0 tie: smallest index first.
    assert order.tolist() == [1, 3, 0]


def test_farthest_first_continue_zero_selects_nothing() -> None:
    order = farthest_first_continue(np.zeros((2, 1)), 0, np.array([1.0, 2.0]))
    assert order.tolist() == []


def test_farthest_first_selects_distinct_candidates_even_when_coincident() -> None:
    candidates = np.zeros((4, 2))
    order = farthest_first_from_fixed(candidates, 4, np.zeros((1, 2)))
    assert sorted(order.tolist()) == [0, 1, 2, 3]


def test_maxpro_greedy_select_matches_brute_force() -> None:
    rng = np.random.default_rng(5)
    candidates, fixed = rng.random((30, 3)), rng.random((4, 3))
    order = maxpro_greedy_select(candidates, 5, fixed)
    chosen = list(fixed)
    expected = []
    for _ in range(5):
        scores = [
            math.inf
            if index in expected
            else sum(1.0 / float(np.prod((c - x) ** 2)) for x in chosen)
            for index, c in enumerate(candidates)
        ]
        best = int(np.argmin(scores))
        expected.append(best)
        chosen.append(candidates[best])
    assert order.tolist() == expected


def test_maxpro_greedy_select_falls_back_when_every_score_is_infinite() -> None:
    candidates = np.array([[0.5, 0.1], [0.5, 0.2], [0.5, 0.3]])
    order = maxpro_greedy_select(candidates, 3, np.array([[0.5, 0.9]]))
    assert order.tolist() == [0, 1, 2]


# --- GFP ----------------------------------------------------------------------


@pytest.mark.parametrize(("ratio", "n_new"), [(1, 4), (3, 2), (10, 1)])
def test_gfp_augment_requests_ratio_times_n_new(ratio: int, n_new: int) -> None:
    sampler = _RecordingSampler()
    new = gfp.augment_unit(
        np.array([[0.5, 0.5]]),
        n_new,
        GFPConfig(candidate_ratio=ratio),
        np.random.default_rng(0),
        candidate_sampler=sampler,
    )
    assert sampler.requests == [(ratio * n_new, 2)]
    assert new.shape == (n_new, 2)


def test_gfp_augment_uses_fixed_candidates_in_farthest_first_order() -> None:
    candidates = np.array([[0.0], [0.375], [1.0], [0.625], [0.9375], [0.5]])
    new = gfp.augment_unit(
        np.array([[0.0625], [0.9375]]),
        2,
        GFPConfig(candidate_ratio=3),
        np.random.default_rng(0),
        candidate_sampler=lambda count, n_dim, rng: candidates,
    )
    assert new.ravel().tolist() == [0.5, 0.375]


# --- best candidate -------------------------------------------------------------


def test_best_candidate_augment_candidate_counts() -> None:
    sampler = _RecordingSampler()
    best_candidate.augment_unit(
        np.random.default_rng(1).random((3, 2)),
        4,
        BestCandidateConfig(candidates_per_point=5),
        np.random.default_rng(0),
        candidate_sampler=sampler,
    )
    assert sampler.requests == [(5 * 3, 2), (5 * 4, 2), (5 * 5, 2), (5 * 6, 2)]


def test_best_candidate_augment_measures_against_existing_and_added() -> None:
    draws = iter([np.array([[0.1], [0.5], [0.9]]), np.array([[0.2], [0.75], [0.3]])])
    new = best_candidate.augment_unit(
        np.array([[0.0], [1.0]]),
        2,
        BestCandidateConfig(candidates_per_point=1),
        np.random.default_rng(0),
        candidate_sampler=lambda count, n_dim, rng: next(draws)[:count],
    )
    assert new.ravel().tolist() == [0.5, 0.75]


# --- MaxPro -----------------------------------------------------------------------


def test_maxpro_augment_requests_greedy_candidates() -> None:
    sampler = _RecordingSampler()
    new = maxpro.augment_unit(
        np.array([[0.3, 0.7]]),
        3,
        MaxProConfig(swap_iterations=10, max_iterations=5),
        np.random.default_rng(0),
        candidate_sampler=sampler,
    )
    assert sampler.requests == [(maxpro.AUGMENT_CANDIDATE_RATIO * 3, 2)]
    assert new.shape == (3, 2)


@pytest.mark.parametrize("n_new", [1, 2, 6])
@pytest.mark.parametrize("continuous", [False, True])
def test_maxpro_augment_is_no_worse_than_its_greedy_start(
    n_new: int, continuous: bool
) -> None:
    existing = np.random.default_rng(10).random((4, 3))
    config = MaxProConfig(swap_iterations=200, continuous=continuous, max_iterations=50)
    new = maxpro.augment_unit(existing, n_new, config, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    candidates = rng.random((maxpro.AUGMENT_CANDIDATE_RATIO * n_new, 3))
    start = candidates[maxpro_greedy_select(candidates, n_new, existing)]
    combined = np.concatenate((existing, new))
    assert log_maxpro_criterion(combined, 4) <= log_maxpro_criterion(
        np.concatenate((existing, start)), 4
    )
    assert np.all((new >= 0.0) & (new <= 1.0))


def test_maxpro_augment_without_stages_returns_greedy_start() -> None:
    existing = np.random.default_rng(10).random((4, 2))
    config = MaxProConfig(continuous=False)
    new = maxpro.augment_unit(existing, 1, config, np.random.default_rng(2))
    rng = np.random.default_rng(2)
    candidates = rng.random((maxpro.AUGMENT_CANDIDATE_RATIO, 2))
    assert np.array_equal(
        new, candidates[maxpro_greedy_select(candidates, 1, existing)]
    )


def test_maxpro_augment_handles_existing_points_sharing_coordinates() -> None:
    grid = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    config = MaxProConfig(swap_iterations=100, max_iterations=50)
    new = maxpro.augment_unit(grid, 4, config, np.random.default_rng(0))
    assert math.isfinite(log_maxpro_criterion(np.concatenate((grid, new)), 5))


def test_stages_keep_fixed_rows() -> None:
    rng = np.random.default_rng(4)
    fixed = rng.random((3, 2))
    design = np.concatenate((fixed, maxpro.initial_design(5, 2, rng)))
    annealed = maxpro.anneal_swaps(design, 300, rng, n_fixed=3)
    assert np.array_equal(annealed[:3], fixed)
    assert np.array_equal(np.sort(annealed[3:], axis=0), np.sort(design[3:], axis=0))
    assert log_maxpro_criterion(annealed, 3) <= log_maxpro_criterion(design, 3)
    refined = maxpro.refine_continuous(annealed, 50, n_fixed=3)
    assert np.array_equal(refined[:3], fixed)
    assert log_maxpro_criterion(refined, 3) <= log_maxpro_criterion(annealed, 3)
