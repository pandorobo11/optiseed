"""Tests for optiseed.strategies.maxpro."""

import itertools
import math
import tracemalloc

import numpy as np
import pytest

from optiseed.core.config import MaxProConfig
from optiseed.metrics import maxpro as metrics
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


@pytest.mark.parametrize("n_fixed", [0, 7])
@pytest.mark.parametrize("tiny_gap", [False, True])
def test_incremental_pair_sum(
    n_fixed: int, tiny_gap: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(123)
    design = rng.random((19, 4))
    if n_fixed:
        design[1] = design[0]  # Fixed-fixed coincidences do not count.
    if tiny_gap:
        design[-2:, 0] = [0.0, 1e-200]
    pairs = metrics.augment_pair_count(n_fixed, len(design) - n_fixed)
    # Misaligned fixed prefix and partial last tile.
    monkeypatch.setattr(metrics, "_BLOCK_ELEMENTS", 64)
    shift = metrics._pair_log_sum(design, n_fixed)
    total = 1.0
    for _ in range(300):
        a, b = rng.choice(np.arange(n_fixed, len(design)), 2, replace=False)
        col = int(rng.integers(design.shape[1]))
        old, new = maxpro._swap_terms(design, a, b, col)
        design[[a, b], col] = design[[b, a], col]
        shift, total = maxpro._updated_sum(design, n_fixed, old, new, shift, total)
        actual = (shift + math.log(total) - math.log(pairs)) / design.shape[1]
        if n_fixed:
            products = metrics.free_log_products(design[:n_fixed], design[n_fixed:])
            expected = (
                metrics.augment_log_sum(products, n_fixed) - math.log(pairs)
            ) / design.shape[1]
            assert metrics.log_maxpro_augment_criterion(
                design[:n_fixed], design[n_fixed:]
            ) == pytest.approx(expected, abs=1e-12)
        else:
            expected = log_maxpro_criterion(design)
        assert actual == pytest.approx(expected, abs=1e-11)


def test_periodic_refresh_preserves_guard() -> None:
    rng = np.random.default_rng(0)
    design = initial_design(20, 5, rng)
    result = anneal_swaps(design, 2050, rng)
    assert log_maxpro_criterion(result) <= log_maxpro_criterion(design)


def test_periodic_refresh_recomputes_the_sum(monkeypatch: pytest.MonkeyPatch) -> None:
    # Full sums outside _guarded_sum (whose cancellation rebuilds are left
    # out) happen at the start and after every 1024 proposals for n <= 1024.
    proposals = 0
    inside = False
    refreshes: list[int] = []
    builds: list[int] = []
    rebuild = maxpro._rebuild_cache

    def spy_rebuild(weights: np.ndarray, design: np.ndarray, n_fixed: int) -> None:
        builds.append(proposals)
        rebuild(weights, design, n_fixed)

    monkeypatch.setattr(maxpro, "_rebuild_cache", spy_rebuild)
    pair_log_sum = metrics._pair_log_sum
    guarded_sum = maxpro._guarded_sum

    def spy_pair_log_sum(design: np.ndarray, n_fixed: int = 0) -> float:
        if not inside:
            refreshes.append(proposals)
        return pair_log_sum(design, n_fixed)

    def spy_guarded_sum(*args: object) -> tuple[float, float]:
        nonlocal proposals, inside
        proposals += 1
        inside = True
        try:
            return guarded_sum(*args)  # type: ignore[arg-type]
        finally:
            inside = False

    monkeypatch.setattr(maxpro, "_pair_log_sum", spy_pair_log_sum)
    monkeypatch.setattr(maxpro, "_guarded_sum", spy_guarded_sum)
    rng = np.random.default_rng(0)
    anneal_swaps(initial_design(20, 5, rng), 8200, rng)
    assert proposals == 8200
    assert refreshes == list(range(0, 8200, 1024))
    assert builds == [0, 8192]


def test_remove_and_restore_dominant_pair() -> None:
    design = np.array([[0.0, 0.0], [1e-200, 1e-200], [0.5, 0.5], [0.9, 0.9]])
    shift = metrics._pair_log_sum(design)
    total = 1.0
    for _ in range(2):
        old, new = maxpro._swap_terms(design, 1, 2, 0)
        design[[1, 2], 0] = design[[2, 1], 0]
        shift, total = maxpro._updated_sum(design, 0, old, new, shift, total)
        assert shift + math.log(total) == pytest.approx(
            metrics._pair_log_sum(design), abs=1e-12
        )


def test_shared_coordinate_preserves_draws() -> None:
    design = np.array([[0.0, 0.0], [0.0, 0.1], [0.5, 0.5]])
    rng = np.random.default_rng(1)
    reference = np.random.default_rng(1)
    for _ in range(20):
        reference.integers(2)
        reference.choice(3, 2, replace=False)
        reference.random()
    with np.errstate(all="raise"):
        assert np.array_equal(anneal_swaps(design, 20, rng), design)
    assert rng.random() == reference.random()


@pytest.mark.parametrize("n_fixed", [0, 123])
def test_annealing_memory(n_fixed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "_BLOCK_ELEMENTS", 4096)
    rng = np.random.default_rng(7)
    design = rng.random((512, 4))
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        anneal_swaps(design, 10, rng, n_fixed=n_fixed)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    # A single free-by-all float64 matrix would exceed 1.5 MiB.
    assert peak - before < 512 * 1024


@pytest.mark.parametrize("n_dim", [1, 6, 7, 8, 20])
def test_swap_terms_match_separate_reductions(n_dim: int) -> None:
    points = np.random.default_rng(37).random((57, n_dim))
    a, b, column = 3, 11, n_dim - 1

    def reference() -> np.ndarray:
        gaps = points[[a, b], None, :] - points
        gaps[:, [a, b]] = 1.0
        terms = -2.0 * np.log(np.abs(gaps)).sum(axis=2)
        terms[:, [a, b]] = -math.inf
        return terms

    design = points.copy(order="F" if n_dim < 8 else "C")
    old, new = maxpro._swap_terms(design, a, b, column)
    np.testing.assert_array_equal(old, reference())
    points[[a, b], column] = points[[b, a], column]
    np.testing.assert_array_equal(new, reference())


@pytest.mark.parametrize("n_fixed", [0, 7])
def test_cached_swaps_against_direct_products(
    n_fixed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(123)
    points = rng.random((23, 5))
    if n_fixed:
        points[0] = points[1]
    proposal = maxpro._cached_swap
    calls = 0

    def verify(
        weights: np.ndarray, column: np.ndarray, a: int, b: int, fixed: int
    ) -> tuple[np.ndarray, np.ndarray, float]:
        nonlocal calls
        calls += 1
        # Observe the actual design after earlier acceptances and rejections.
        design = column.base
        assert isinstance(design, np.ndarray)
        gaps = design[fixed:, None, :] - design
        with np.errstate(divide="ignore"):
            direct = 1 / np.prod(gaps**2, axis=2)
        np.fill_diagonal(direct[:, fixed:], 0)
        np.testing.assert_allclose(weights, direct, rtol=1e-12)
        left, right, delta = proposal(weights, column, a, b, fixed)
        before = metrics._pair_log_sum(design, fixed)
        column[a], column[b] = column[b], column[a]
        after = metrics._pair_log_sum(design, fixed)
        column[a], column[b] = column[b], column[a]
        assert delta * math.exp(-before) == pytest.approx(
            math.expm1(after - before), rel=1e-11, abs=1e-12
        )
        return left, right, delta

    monkeypatch.setattr(maxpro, "_cached_swap", verify)
    result = anneal_swaps(points, 300, rng, n_fixed=n_fixed)
    assert calls == 300
    np.testing.assert_array_equal(result[:n_fixed], points[:n_fixed])
    assert metrics._pair_log_sum(result, n_fixed) <= metrics._pair_log_sum(
        points, n_fixed
    )


@pytest.mark.parametrize("d", [2, 50, 100])
def test_unsafe_permutations_use_log_path(d: int) -> None:
    design = np.random.default_rng(0).random((64, d))
    if d == 2:
        # Distinct pairs are safe initially but a swap could combine both gaps.
        design[:2, 0] = [0, 1e-100]
        design[2:4, 1] = [0, 1e-100]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert maxpro._swap_cache(design, 0, 100) is None
        result = anneal_swaps(design, 100, np.random.default_rng(1))
    assert log_maxpro_criterion(result) <= log_maxpro_criterion(design)


def test_cache_budget_counts_only_free_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    design = np.random.default_rng(0).random((512, 4))
    monkeypatch.setattr(maxpro, "_CACHE_BYTES", 300 * 512 * 8)
    assert maxpro._swap_cache(design, 211, 1000) is None
    weights = maxpro._swap_cache(design, 212, 1000)
    assert weights is not None and weights.shape == (300, 512)
    np.testing.assert_array_equal(weights[:, 212:], weights[:, 212:].T)
    np.testing.assert_array_equal(weights[:, 212:].diagonal(), 0)


def test_cached_swap_cancellation() -> None:
    design = np.array([[0.0, 0.0], [1e-60, 1e-60], [0.5, 0.5], [0.9, 0.9]])
    weights = maxpro._swap_cache(design, 0, 100)
    assert weights is not None
    shift = metrics._pair_log_sum(design)
    _, _, delta = maxpro._cached_swap(weights, design[:, 0], 1, 2, 0)
    design[[1, 2], 0] = design[[2, 1], 0]
    updated = 1 + delta * math.exp(-shift)
    assert updated < 0.01
    assert maxpro._guarded_sum(design, 0, shift, 1, updated) == (
        metrics._pair_log_sum(design),
        1.0,
    )


def test_one_dimension_retains_log_path_for_ties() -> None:
    design = initial_design(8, 1, np.random.default_rng(0))
    assert maxpro._swap_cache(design, 0, 1000) is None
