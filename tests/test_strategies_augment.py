"""Tests of augmentation in the strategies layer and of the shared greedy helpers."""

import itertools
import math
import warnings

import numpy as np
import pytest

from optiseed.core.config import (
    AUGMENT_METHODS,
    BestCandidateConfig,
    GFPConfig,
    MaxProConfig,
)
from optiseed.metrics import maxpro as maxpro_metric
from optiseed.metrics.maxpro import (
    log_maxpro_augment_criterion,
    log_maxpro_augment_value_and_gradient,
    log_maxpro_criterion,
)
from optiseed.strategies import _greedy, best_candidate, gfp, maxpro, registry
from optiseed.strategies._greedy import (
    MAX_REDRAWS,
    OutputCoordinates,
    farthest_first_augment,
    farthest_first_continue,
    maxpro_greedy_augment,
    nearest_squared_distances,
    shares_coordinate,
)


class _RecordingSampler:
    def __init__(self) -> None:
        self.requests: list[tuple[int, int]] = []

    def __call__(self, count: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
        self.requests.append((count, n_dim))
        return rng.random((count, n_dim))


def _restricted(points: np.ndarray, n_fixed: int) -> float:
    if n_fixed == 0:
        return log_maxpro_criterion(points)
    return log_maxpro_augment_criterion(points[:n_fixed], points[n_fixed:])


def _pool(candidates: np.ndarray) -> _greedy.Draw:
    """Return a draw function that serves rows of ``candidates`` in order."""
    position = 0

    def draw(count: int) -> np.ndarray:
        nonlocal position
        rows = candidates[position : position + count]
        position += count
        assert rows.shape[0] == count, "test pool exhausted"
        return rows

    return draw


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
        _restricted(points, n_fixed), _brute_log_psi(points, n_fixed)
    )


@pytest.mark.parametrize("n_fixed", [1, 3, 4])
def test_augment_value_and_gradient_matches_brute_force(n_fixed: int) -> None:
    points = np.random.default_rng(n_fixed).random((5, 3))
    value, gradient = log_maxpro_augment_value_and_gradient(
        points[:n_fixed], points[n_fixed:]
    )
    np.testing.assert_allclose(value, _brute_log_psi(points, n_fixed))
    assert gradient.shape == (5 - n_fixed, 3)


def test_restricted_criterion_ignores_coincident_fixed_rows() -> None:
    points = np.array([[0.2, 0.2], [0.2, 0.8], [0.6, 0.5]])
    assert log_maxpro_criterion(points) == math.inf
    assert math.isfinite(_restricted(points, 2))
    value, gradient = log_maxpro_augment_value_and_gradient(points[:2], points[2:])
    assert math.isfinite(value)
    assert np.all(np.isfinite(gradient))


def test_augment_criterion_is_infinite_when_a_free_pair_shares_a_coordinate() -> None:
    fixed = np.array([[0.1, 0.1]])
    free = np.array([[0.5, 0.3], [0.5, 0.7]])
    assert log_maxpro_augment_criterion(fixed, free) == math.inf
    value, gradient = log_maxpro_augment_value_and_gradient(fixed, free)
    assert value == math.inf
    assert not np.any(gradient)
    assert log_maxpro_augment_criterion(fixed, np.array([[0.1, 0.9]])) == math.inf


@pytest.mark.parametrize("block_elements", [1, 7, 1 << 18])
def test_restricted_gradient_matches_finite_differences(
    monkeypatch: pytest.MonkeyPatch, block_elements: int
) -> None:
    monkeypatch.setattr(maxpro_metric, "_BLOCK_ELEMENTS", block_elements)
    points = np.random.default_rng(3).random((6, 2))
    fixed, free = points[:3], points[3:]
    value, gradient = log_maxpro_augment_value_and_gradient(fixed, free)
    np.testing.assert_allclose(value, _brute_log_psi(points, 3))
    step = 1e-7
    for row, column in itertools.product(range(3), range(2)):
        shifted = free.copy()
        shifted[row, column] += step
        numeric = (
            log_maxpro_augment_criterion(fixed, shifted)
            - log_maxpro_augment_criterion(fixed, free)
        ) / step
        np.testing.assert_allclose(gradient[row, column], numeric, rtol=1e-4, atol=1e-6)


def test_free_log_products_blocks_match_unblocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(8)
    fixed, free = rng.random((7, 3)), rng.random((4, 3))
    expected = maxpro_metric.free_log_products(fixed, free)
    monkeypatch.setattr(maxpro_metric, "_BLOCK_ELEMENTS", 5)
    np.testing.assert_array_equal(
        maxpro_metric.free_log_products(fixed, free), expected
    )
    others = np.concatenate((fixed, free))
    with np.errstate(divide="ignore"):
        brute = np.log(np.abs(free[:, None, :] - others[None, :, :]))
    brute = 2.0 * brute.sum(axis=2)
    brute[np.arange(4), 7 + np.arange(4)] = np.inf
    np.testing.assert_allclose(expected, brute)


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


def test_farthest_first_augment_starts_farthest_from_fixed() -> None:
    # Binary-exact values, so that the ties below are exact.
    candidates = np.array([[0.0], [0.375], [1.0], [0.625]])
    new = farthest_first_augment(
        np.array([[0.0625], [0.9375]]), 3, _pool(candidates[:3]), 1
    )
    # 0.375 is farthest from both fixed points, then 0.0 and 1.0 tie.
    assert new.ravel().tolist() == [0.375, 0.0, 1.0]
    new = farthest_first_augment(
        np.array([[0.0625], [0.9375]]), 2, _pool(candidates), 2
    )
    # 0.375 and 0.625 tie: smallest index first.
    assert new.ravel().tolist() == [0.375, 0.625]


def test_farthest_first_continue_zero_selects_nothing() -> None:
    order = farthest_first_continue(np.zeros((2, 1)), 0, np.array([1.0, 2.0]))
    assert order.tolist() == []


def test_farthest_first_continue_can_resume_after_last_update() -> None:
    candidates = np.array([[0.0], [0.25], [0.875], [1.0]])
    nearest = np.array([-np.inf, 0.25**2, 0.875**2, 1.0])
    assert farthest_first_continue(candidates, 1, nearest).tolist() == [3]
    np.testing.assert_array_equal(nearest, [-np.inf, 0.25**2, 0.125**2, -np.inf])
    assert farthest_first_continue(candidates, 1, nearest).tolist() == [1]


def test_farthest_first_augment_updates_distances_after_redraw() -> None:
    # Only one distinct choice in the initial batch. After the redraw,
    # picking 0.5 must lower the distance of 0.375 below that of 0.75.
    pool = np.array([[0.0], [1.0], [1.0], [0.0], [0.5], [0.375], [0.75]])
    new = farthest_first_augment(np.array([[0.0]]), 4, _pool(pool), 1)
    assert new.ravel().tolist() == [1.0, 0.5, 0.75, 0.375]


def test_farthest_first_augment_skips_coincident_candidates_and_redraws() -> None:
    fixed = np.array([[0.25, 0.25]])
    # Every first-batch candidate repeats the fixed point or the first pick.
    pool = np.array([[0.25, 0.25], [0.75, 0.75], [0.75, 0.75], [0.5, 0.0]])
    new = farthest_first_augment(fixed, 2, _pool(pool), 1)
    assert new.tolist() == [[0.75, 0.75], [0.5, 0.0]]


def test_farthest_first_augment_gives_up_after_bounded_redraws() -> None:
    calls: list[int] = []

    def draw(count: int) -> np.ndarray:
        calls.append(count)
        return np.zeros((count, 2))

    with pytest.raises(ValueError, match=r"expected 3 new points distinct.*got only 0"):
        farthest_first_augment(np.zeros((1, 2)), 3, draw, 2)
    assert calls == [6] * (MAX_REDRAWS + 1)


def test_maxpro_greedy_augment_matches_brute_force() -> None:
    rng = np.random.default_rng(5)
    candidates, fixed = rng.random((30, 3)), rng.random((4, 3))
    new = maxpro_greedy_augment(fixed, 5, _pool(candidates), 6)
    chosen = list(fixed)
    expected: list[int] = []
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
    assert np.array_equal(new, candidates[expected])


def test_maxpro_greedy_augment_breaks_exact_ties_by_index() -> None:
    pool = np.array([[0.25, 0.5], [0.5, 0.25]])
    new = maxpro_greedy_augment(np.zeros((1, 2)), 2, _pool(pool), 1)
    np.testing.assert_array_equal(new, pool)


@pytest.mark.parametrize(
    ("gap", "count"),
    [
        (1e-200, 1),  # The squared gap rounds to zero.
        (2.0**-512, 1),  # Exact subnormal product, overflowing reciprocal.
        (2.0**-511, 4),  # Four finite terms of 2**1022 overflow the sum.
    ],
)
def test_maxpro_greedy_augment_distinguishes_overflow_from_collision(
    gap: float, count: int
) -> None:
    # Both positive candidates have unrepresentable scores. Only the true
    # zero is excluded, and the larger gap has the smaller score.
    pool = np.array([[0.0], [gap * 0.875], [gap]])
    with np.errstate(all="raise"):
        new = maxpro_greedy_augment(np.zeros((count, 1)), 1, _pool(pool), 3)
    np.testing.assert_array_equal(new, pool[[2]])


@pytest.mark.parametrize("n_dim", [50, 100, 150])
def test_maxpro_greedy_augment_underflow_after_first_pick(n_dim: int) -> None:
    # The first pick is far from zero, but all its neighbours are so close
    # that their products underflow. One shares a coordinate exactly.
    values = np.array([1.0, 0.99999, 0.9999, 0.9998, 0.99995, 0.999999])
    pool = np.repeat(values[:, None], n_dim, axis=1)
    pool[3, 0] = 1.0
    with np.errstate(all="raise"):
        new = maxpro_greedy_augment(np.zeros((1, n_dim)), 3, _pool(pool), 2)
    # The third pick is midway between the first two, requiring both terms.
    np.testing.assert_array_equal(new, pool[[0, 2, 4]])


def test_maxpro_greedy_augment_redraws_when_every_score_is_infinite() -> None:
    # Two candidates share x = 0.5 with the fixed point, and the other two of
    # the first batch share y = 0.3, so the second point needs a redraw, whose
    # first candidate shares y = 0.3 with the first pick.
    pool = np.array(
        [[0.5, 0.1], [0.5, 0.2], [0.2, 0.3], [0.7, 0.3], [0.9, 0.3], [0.1, 0.6]]
    )
    new = maxpro_greedy_augment(np.array([[0.5, 0.9]]), 2, _pool(pool), 2)
    assert new.tolist() == [[0.2, 0.3], [0.1, 0.6]]


def test_maxpro_greedy_augment_gives_up_after_bounded_redraws() -> None:
    def draw(count: int) -> np.ndarray:
        return np.full((count, 2), 0.5)

    with pytest.raises(ValueError, match="sharing no coordinate"):
        maxpro_greedy_augment(np.array([[0.5, 0.5]]), 1, draw, 3)


# --- coincidences in the returned coordinates -------------------------------------


def _halves(unit: np.ndarray) -> np.ndarray:
    """Map ``[0, 0.5)`` to 0, ``[0.5, 1)`` to 0.5 and 1 to 1 (coarse rounding)."""
    return np.floor(unit * 2.0) / 2.0


def _halves_output(fixed: np.ndarray) -> OutputCoordinates:
    return OutputCoordinates(_halves(fixed), _halves)


def test_farthest_first_augment_skips_coincidences_in_returned_coordinates() -> None:
    fixed = np.array([[0.0]])
    # 0.9 is taken; 0.4 and 0.2 map onto the fixed point and 0.8 onto 0.9, so
    # a redraw is needed, where 0.95 maps onto 0.9 and 1.0 is new.
    pool = np.array([[0.4], [0.9], [0.8], [0.2], [0.95], [1.0]])
    new = farthest_first_augment(fixed, 2, _pool(pool), 2, output=_halves_output(fixed))
    assert new.tolist() == [[0.9], [1.0]]
    assert farthest_first_augment(fixed, 2, _pool(pool), 2).tolist() == [
        [0.9],
        [0.4],
    ]


def test_maxpro_greedy_augment_skips_shared_coordinates_in_returned_coordinates() -> (
    None
):
    fixed = np.array([[0.0]])
    # Every first candidate maps onto the fixed coordinate 0; after a redraw
    # 0.7 is the only candidate with a new mapped coordinate.
    pool = np.array([[0.45], [0.05], [0.1], [0.7], [0.2], [0.3]])
    new = maxpro_greedy_augment(fixed, 1, _pool(pool), 3, output=_halves_output(fixed))
    assert new.tolist() == [[0.7]]
    assert maxpro_greedy_augment(fixed, 1, _pool(pool), 3).tolist() == [[0.45]]


def test_best_candidate_augment_takes_next_best_on_coincidence() -> None:
    existing = np.array([[0.0], [1.0]])
    candidates = np.array([[0.45], [0.6]])

    def sampler(count: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
        return candidates

    config = BestCandidateConfig(candidates_per_point=1)
    rng = np.random.default_rng(0)
    new = best_candidate.augment_unit(
        existing, 1, config, rng, _halves_output(existing), candidate_sampler=sampler
    )
    assert new.tolist() == [[0.6]]
    plain = best_candidate.augment_unit(
        existing, 1, config, rng, candidate_sampler=sampler
    )
    assert plain.tolist() == [[0.45]]


def test_maxpro_augment_discards_refinement_that_shares_a_returned_coordinate() -> None:
    existing = np.array([[0.0, 0.0]])

    def wrap(unit: np.ndarray) -> np.ndarray:
        # Values above 0.95 map onto the existing coordinate 0.
        return np.where(unit > 0.95, 0.0, unit)

    output = OutputCoordinates(existing, wrap)
    refined = maxpro.augment_unit(existing, 1, MaxProConfig(), np.random.default_rng(0))
    assert shares_coordinate(wrap(refined), existing)
    start = maxpro.augment_unit(
        existing, 1, MaxProConfig(continuous=False), np.random.default_rng(0), output
    )
    new = maxpro.augment_unit(
        existing, 1, MaxProConfig(), np.random.default_rng(0), output
    )
    assert np.array_equal(new, start)
    assert not shares_coordinate(wrap(new), existing)


def test_shares_coordinate_detects_duplicates_among_points() -> None:
    assert shares_coordinate(np.array([[0.1, 0.2], [0.3, 0.2]]), np.empty((0, 2)))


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


def test_coincident_candidate_sampler_raises() -> None:
    def coincident(count: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
        return np.full((count, n_dim), 0.5)

    existing = np.array([[0.5, 0.5]])
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="distinct from the existing points"):
        best_candidate.augment_unit(
            existing,
            1,
            BestCandidateConfig(candidates_per_point=2),
            rng,
            candidate_sampler=coincident,
        )
    with pytest.raises(ValueError, match="distinct from the existing points"):
        gfp.augment_unit(existing, 1, GFPConfig(), rng, candidate_sampler=coincident)
    with pytest.raises(ValueError, match="sharing no coordinate"):
        maxpro.augment_unit(
            existing, 1, MaxProConfig(), rng, candidate_sampler=coincident
        )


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
    start = maxpro_greedy_augment(
        existing, n_new, _pool(candidates), maxpro.AUGMENT_CANDIDATE_RATIO
    )
    assert log_maxpro_augment_criterion(existing, new) <= (
        log_maxpro_augment_criterion(existing, start)
    )
    assert np.all((new >= 0.0) & (new <= 1.0))


def test_maxpro_augment_without_stages_returns_greedy_start() -> None:
    existing = np.random.default_rng(10).random((4, 2))
    config = MaxProConfig(continuous=False)
    new = maxpro.augment_unit(existing, 1, config, np.random.default_rng(2))
    rng = np.random.default_rng(2)
    candidates = rng.random((maxpro.AUGMENT_CANDIDATE_RATIO, 2))
    assert np.array_equal(
        new,
        maxpro_greedy_augment(
            existing, 1, _pool(candidates), maxpro.AUGMENT_CANDIDATE_RATIO
        ),
    )


def test_maxpro_augment_handles_existing_points_sharing_coordinates() -> None:
    grid = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    config = MaxProConfig(swap_iterations=100, max_iterations=50)
    new = maxpro.augment_unit(grid, 4, config, np.random.default_rng(0))
    assert math.isfinite(log_maxpro_augment_criterion(grid, new))


def test_stages_keep_fixed_rows() -> None:
    rng = np.random.default_rng(4)
    fixed = rng.random((3, 2))
    design = np.concatenate((fixed, maxpro.initial_design(5, 2, rng)))
    annealed = maxpro.anneal_swaps(design, 300, rng, n_fixed=3)
    assert np.array_equal(annealed[:3], fixed)
    assert np.array_equal(np.sort(annealed[3:], axis=0), np.sort(design[3:], axis=0))
    assert _restricted(annealed, 3) <= _restricted(design, 3)
    refined = maxpro.refine_continuous(annealed, 50, n_fixed=3)
    assert np.array_equal(refined[:3], fixed)
    assert _restricted(refined, 3) <= _restricted(annealed, 3)


def test_augment_annealing_keeps_start_when_the_exact_check_disagrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(6)
    design = np.concatenate((rng.random((2, 2)), maxpro.initial_design(4, 2, rng)))
    values = iter([1.0, 0.0])  # best design, then the start
    monkeypatch.setattr(
        maxpro, "log_maxpro_augment_criterion", lambda fixed, free: next(values)
    )
    result = maxpro.anneal_swaps(design, 50, rng, n_fixed=2)
    assert np.array_equal(result, design)
    assert result is not design


def test_augment_annealing_never_accepts_an_infinite_design() -> None:
    # The free rows share x = 0.5 with the fixed row, so every design of the
    # annealing is infinite and the start is returned.
    design = np.array([[0.5, 0.1], [0.5, 0.2], [0.5, 0.6], [0.5, 0.9]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = maxpro.anneal_swaps(design, 20, np.random.default_rng(0), n_fixed=1)
    assert np.array_equal(result, design)


def test_augment_refinement_without_improvement_returns_a_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(maxpro, "log_maxpro_augment_criterion", lambda fixed, free: 0.0)
    design = np.random.default_rng(7).random((5, 2))
    result = maxpro.refine_continuous(design, 5, n_fixed=2)
    assert np.array_equal(result, design)
    assert result is not design
