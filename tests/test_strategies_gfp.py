"""Tests for optiseed.strategies.gfp."""

import numpy as np
import pytest

from optiseed.core.config import GFPConfig
from optiseed.strategies.gfp import farthest_first_order, sample_unit


class _RecordingSampler:
    def __init__(self) -> None:
        self.requests: list[tuple[int, int]] = []

    def __call__(self, count: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
        self.requests.append((count, n_dim))
        return rng.random((count, n_dim))


@pytest.mark.parametrize(("ratio", "n_samples"), [(1, 5), (3, 7), (10, 1)])
def test_requests_exactly_ratio_times_n_candidates(ratio: int, n_samples: int) -> None:
    sampler = _RecordingSampler()
    sample_unit(
        n_samples,
        2,
        GFPConfig(candidate_ratio=ratio),
        np.random.default_rng(0),
        candidate_sampler=sampler,
    )
    assert sampler.requests == [(ratio * n_samples, 2)]


def test_ratio_one_returns_every_candidate_once() -> None:
    candidates = np.random.default_rng(1).random((6, 2))
    points = sample_unit(
        6,
        2,
        GFPConfig(candidate_ratio=1),
        np.random.default_rng(0),
        candidate_sampler=lambda count, n_dim, rng: candidates,
    )
    assert sorted(map(tuple, points)) == sorted(map(tuple, candidates))


def test_output_has_no_duplicates() -> None:
    points = sample_unit(50, 2, GFPConfig(candidate_ratio=2), np.random.default_rng(2))
    assert np.unique(points, axis=0).shape[0] == 50


def test_farthest_first_order_with_ties() -> None:
    candidates = np.array([[0.0], [1.0], [0.5], [0.25], [0.75]])
    # From 0.5, indices 0 and 1 tie (distance 0.5) -> 0. Then 1 is farthest.
    # Then 0.25 and 0.75 tie (distance 0.25) -> index 3, then 4.
    assert farthest_first_order(candidates, 5, 2).tolist() == [2, 0, 1, 3, 4]


def test_farthest_first_order_single_selection() -> None:
    candidates = np.array([[0.1, 0.2], [0.3, 0.4]])
    assert farthest_first_order(candidates, 1, 1).tolist() == [1]


def test_farthest_first_order_strided_duplicates_and_ties() -> None:
    candidates = np.repeat([[0.0], [1.0], [0.5], [0.0], [0.5]], 16, axis=1)[:, ::2]
    assert not candidates.flags.c_contiguous
    # The ends tie, then both remaining rows have zero nearest distance.
    assert farthest_first_order(candidates, 5, 4).tolist() == [4, 0, 1, 2, 3]


def test_selected_points_follow_farthest_first_order() -> None:
    candidates = np.random.default_rng(3).random((12, 2))
    points = sample_unit(
        4,
        2,
        GFPConfig(candidate_ratio=3),
        np.random.default_rng(9),
        candidate_sampler=lambda count, n_dim, rng: candidates,
    )
    first = int(np.flatnonzero((candidates == points[0]).all(axis=1))[0])
    expected = candidates[farthest_first_order(candidates, 4, first)]
    assert np.array_equal(points, expected)


def test_rejects_sampler_with_wrong_shape() -> None:
    with pytest.raises(ValueError, match="expected candidate sampler to return shape"):
        sample_unit(
            3,
            2,
            GFPConfig(),
            np.random.default_rng(0),
            candidate_sampler=lambda count, n_dim, rng: np.zeros((count, n_dim + 1)),
        )
