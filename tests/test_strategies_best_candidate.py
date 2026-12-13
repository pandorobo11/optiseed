"""Tests for optiseed.strategies.best_candidate."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial import KDTree

from optiseed.core.config import BestCandidateConfig
from optiseed.strategies import _greedy
from optiseed.strategies._greedy import best_candidate_index
from optiseed.strategies.best_candidate import augment_unit, sample_unit


class _RecordingSampler:
    def __init__(self) -> None:
        self.counts: list[int] = []

    def __call__(self, count: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
        self.counts.append(count)
        return rng.random((count, n_dim))


@pytest.mark.parametrize("per_point", [1, 4])
def test_candidate_count_grows_with_k(per_point: int) -> None:
    sampler = _RecordingSampler()
    sample_unit(
        6,
        3,
        BestCandidateConfig(candidates_per_point=per_point),
        np.random.default_rng(0),
        candidate_sampler=sampler,
    )
    # One draw for the first point, then candidates_per_point * (k - 1).
    assert sampler.counts == [1] + [per_point * (k - 1) for k in range(2, 7)]


def test_single_point_draws_once() -> None:
    sampler = _RecordingSampler()
    points = sample_unit(
        1, 2, BestCandidateConfig(), np.random.default_rng(0), candidate_sampler=sampler
    )
    assert sampler.counts == [1]
    assert points.shape == (1, 2)


def test_best_candidate_index_maximizes_nearest_distance() -> None:
    existing = np.array([[0.0, 0.0], [1.0, 1.0]])
    candidates = np.array([[0.1, 0.1], [1.0, 0.0], [0.5, 0.5], [0.9, 0.8]])
    # Nearest distances: 0.141, 1.0, 0.707, 0.224 -> index 1.
    assert best_candidate_index(candidates, existing) == 1


def test_best_candidate_index_ties_pick_smallest_index() -> None:
    existing = np.array([[0.5]])
    candidates = np.array([[0.4], [0.0], [1.0], [0.6]])
    assert best_candidate_index(candidates, existing) == 1


def test_best_candidate_index_chunks_large_candidate_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_greedy, "_CHUNK_SIZE", 3)
    candidates = np.random.default_rng(1).random((10, 2))
    existing = np.random.default_rng(2).random((4, 2))
    nearest = ((candidates[:, None, :] - existing[None]) ** 2).sum(axis=2).min(axis=1)
    assert best_candidate_index(candidates, existing) == int(np.argmax(nearest))


def test_sample_unit_picks_best_of_fixed_candidates() -> None:
    batches = iter(
        [
            np.array([[0.0, 0.0]]),
            np.array([[0.1, 0.1], [1.0, 1.0]]),
            np.array([[0.5, 0.5], [0.0, 1.0], [0.9, 0.9], [0.2, 0.0]]),
        ]
    )
    points = sample_unit(
        3,
        2,
        BestCandidateConfig(candidates_per_point=2),
        np.random.default_rng(0),
        candidate_sampler=lambda count, n_dim, rng: next(batches),
    )
    assert points.tolist() == [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


@pytest.mark.parametrize("n_dim", [1, 2, 5])
def test_tree_matches_chunked_distances(
    monkeypatch: pytest.MonkeyPatch, n_dim: int
) -> None:
    rng = np.random.default_rng(42)
    # Dyadic coordinates keep the squared sums exact across platforms.
    fixed = rng.integers(0, 1024, size=(600, n_dim)) / 1024
    candidates = rng.integers(0, 1024, size=(100, n_dim)) / 1024
    candidates[0] = fixed[-1]
    monkeypatch.setattr(_greedy, "_CHUNK_SIZE", 13)
    expected = _greedy.nearest_squared_distances(candidates, fixed)
    actual = _greedy.nearest_squared_distances(candidates, fixed, use_tree=True)
    assert actual[0] == 0.0
    np.testing.assert_array_equal(actual, expected)


def test_tree_preserves_distinct_squared_scores_and_first_tie() -> None:
    # The second and third candidates tie, one ulp above the first squared score.
    # All three Euclidean distances round to 0.5.
    candidates = np.zeros((512, 2))
    candidates[:3] = [[0.5, 0.0], [0.5, 2.0**-27], [2.0**-27, 0.5]]
    existing = np.zeros_like(candidates)
    scores = _greedy.nearest_squared_distances(candidates, existing, use_tree=True)
    assert scores[1] == scores[2] > scores[0]
    assert np.sqrt(scores[1]) == np.sqrt(scores[0])
    added = augment_unit(
        existing,
        1,
        BestCandidateConfig(candidates_per_point=1),
        np.random.default_rng(0),
        candidate_sampler=lambda count, n_dim, rng: candidates,
    )
    np.testing.assert_array_equal(added, candidates[1:2])


def test_tree_redraws_duplicates_and_includes_previous_addition() -> None:
    existing = np.zeros((512, 1))
    batches = iter(
        [
            existing,
            np.ones((512, 1)),
            np.ones((513, 1)),
            np.full((513, 1), 0.5),
        ]
    )
    added = augment_unit(
        existing,
        2,
        BestCandidateConfig(candidates_per_point=1),
        np.random.default_rng(0),
        candidate_sampler=lambda count, n_dim, rng: next(batches),
    )
    np.testing.assert_array_equal(added, [[1.0], [0.5]])


@pytest.mark.parametrize(("n_dim", "tree_calls"), [(5, 1), (6, 0)])
def test_tree_switch_counts_existing_and_added_points(
    n_dim: int, tree_calls: int
) -> None:
    rng = np.random.default_rng(0)
    with patch.object(_greedy, "KDTree", wraps=KDTree) as tree:
        augment_unit(
            rng.random((511, n_dim)),
            2,
            BestCandidateConfig(candidates_per_point=1),
            rng,
        )
    assert tree.call_count == tree_calls
