"""Tests for optiseed.metrics.maxpro."""

import math
import tracemalloc

import numpy as np
import numpy.typing as npt
import pytest
from scipy.optimize import approx_fprime

from optiseed.metrics import maxpro
from optiseed.metrics.maxpro import (
    log_maxpro_criterion,
    log_maxpro_value_and_gradient,
    maxpro_criterion,
)


def _psi(points: npt.ArrayLike) -> float:
    value = maxpro_criterion(points)
    assert value is not None
    return value


def _direct_psi(points: np.ndarray) -> float:
    """Paper eq. (5) evaluated literally."""
    n, p = points.shape
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1.0 / float(np.prod((points[i] - points[j]) ** 2))
    return float((total / math.comb(n, 2)) ** (1.0 / p))


def test_hand_computed_two_points() -> None:
    # One pair, product of squared differences 0.25 * 0.25 -> 1 / 0.0625 = 16.
    np.testing.assert_allclose(_psi([[0.0, 0.0], [0.5, 0.5]]), 4.0, rtol=1e-12)


def test_hand_computed_three_points_one_dimension() -> None:
    # (4 + 1 + 4) / 3 = 3.
    np.testing.assert_allclose(_psi([[0.0], [0.5], [1.0]]), 3.0, rtol=1e-12)


def test_matches_literal_formula() -> None:
    points = np.random.default_rng(3).random((7, 3))
    np.testing.assert_allclose(_psi(points), _direct_psi(points), rtol=1e-12)


def test_shared_coordinate_gives_inf() -> None:
    assert maxpro_criterion([[0.1, 0.2], [0.3, 0.2], [0.9, 0.7]]) == math.inf


def test_overflowing_psi_gives_inf() -> None:
    assert maxpro_criterion([[0.0], [1e-200]]) == math.inf


def test_one_point_is_none() -> None:
    assert maxpro_criterion([[0.5, 0.5]]) is None


def test_permutation_invariance() -> None:
    rng = np.random.default_rng(4)
    points = rng.random((10, 4))
    permuted = points[rng.permutation(10)]
    np.testing.assert_allclose(_psi(permuted), _psi(points), rtol=1e-12)


def test_log_domain_handles_tiny_differences() -> None:
    # The first pair contributes 1 / 1e-400, which underflows outside the log
    # domain; the other two pairs contribute about 1 each (negligible).
    points = np.array([[0.0, 0.0], [1e-100, 1e-100], [1.0, 1.0]])
    value = log_maxpro_criterion(points)
    expected = (400 * math.log(10) - math.log(3)) / 2
    np.testing.assert_allclose(value, expected, rtol=1e-12)


def test_log_domain_avoids_squared_underflow() -> None:
    # (1e-200)**2 underflows to 0, but psi = (1 / (1e-200**2 * 1))**(1/2) = 1e200.
    points = np.array([[0.0, 0.0], [1e-200, 1.0]])
    value = log_maxpro_criterion(points)
    np.testing.assert_allclose(value, 200 * math.log(10), rtol=1e-12)
    gradient_value, gradient = log_maxpro_value_and_gradient(points)
    np.testing.assert_allclose(gradient_value, value, rtol=1e-12)
    assert np.all(np.isfinite(gradient))


def test_value_and_gradient() -> None:
    points = np.random.default_rng(5).random((6, 3))
    value, gradient = log_maxpro_value_and_gradient(points)
    np.testing.assert_allclose(value, log_maxpro_criterion(points), rtol=1e-12)

    def objective(flat: np.ndarray) -> float:
        return log_maxpro_criterion(flat.reshape(6, 3))

    numeric = approx_fprime(points.ravel(), objective, 1e-7)
    np.testing.assert_allclose(gradient.ravel(), numeric, rtol=1e-4, atol=1e-4)


def test_value_and_gradient_with_shared_coordinate() -> None:
    points = np.array([[0.1, 0.2], [0.3, 0.2]])
    value, gradient = log_maxpro_value_and_gradient(points)
    assert value == math.inf
    assert np.array_equal(gradient, np.zeros((2, 2)))


def test_rejects_invalid_points() -> None:
    with pytest.raises(ValueError, match="outside"):
        maxpro_criterion([[2.0]])


@pytest.mark.parametrize(
    ("n", "p", "budget"),
    [
        (11, 3, 48),  # 4 x 4 tiles with a partial final tile
        (9, 2, 32),  # singleton final tile
        (6, 7, 3),  # one pair spans several coordinate blocks
        (4, 2, 1),
        (5, 3, 30),  # triangle fits exactly, gradient needs multiple row blocks
        (2, 3, 3),  # triangle fits, a full row does not
    ],
)
def test_blocked_against_dense_reference(
    monkeypatch: pytest.MonkeyPatch, n: int, p: int, budget: int
) -> None:
    monkeypatch.setattr(maxpro, "_BLOCK_ELEMENTS", budget)
    points = np.random.default_rng(27).random((n, p))
    gaps = points[:, None, :] - points[None, :, :]
    diagonal = np.arange(n)
    gaps[diagonal, diagonal] = 1.0
    terms = 1.0 / np.prod(gaps**2, axis=2)
    terms[diagonal, diagonal] = 0.0
    total = terms.sum() / 2.0
    expected = math.log(total / math.comb(n, 2)) / p
    derivative = (-2.0 / p) * (terms[:, :, None] / total / gaps).sum(axis=1)

    value, gradient = log_maxpro_value_and_gradient(points)
    np.testing.assert_allclose(
        [log_maxpro_criterion(points), value], expected, rtol=1e-12
    )
    np.testing.assert_allclose(gradient, derivative, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(("first", "second"), [(0, 1), (1, 9), (8, 9)])
def test_blocked_shared_coordinate(
    monkeypatch: pytest.MonkeyPatch, first: int, second: int
) -> None:
    monkeypatch.setattr(maxpro, "_BLOCK_ELEMENTS", 48)
    points = np.random.default_rng(42).random((10, 3))
    points[first, -1] = points[second, -1]
    assert log_maxpro_criterion(points) == math.inf
    value, gradient = log_maxpro_value_and_gradient(points)
    assert value == math.inf
    np.testing.assert_array_equal(gradient, np.zeros_like(points))


def test_blocked_tiny_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(maxpro, "_BLOCK_ELEMENTS", 1)
    points = np.array([[1.0], [0.0], [1e-200]])
    expected = 400 * math.log(10) - math.log(3)
    value, gradient = log_maxpro_value_and_gradient(points)
    np.testing.assert_allclose(
        [log_maxpro_criterion(points), value], expected, rtol=1e-12
    )
    np.testing.assert_allclose(gradient[:, 0], [0.0, 2e200, -2e200], rtol=1e-12)


def test_bounded_pair_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(maxpro, "_BLOCK_ELEMENTS", 4096)
    points = np.random.default_rng(50).random((512, 4))
    # Even one float per unordered pair would require about 1 MiB.
    # Tracing that is already active (``python -X tracemalloc``) is kept: the
    # peak is reset and the increment over the current allocation is measured.
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        log_maxpro_criterion(points)
        log_maxpro_value_and_gradient(points)
        maxpro.log_maxpro_augment_value_and_gradient(points[:123], points[123:])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    assert peak - before < 512 * 1024


@pytest.mark.parametrize("n_fixed", [0, 5, 16])
@pytest.mark.parametrize("p", [1, 6, 20])
def test_fused_gradient_matches_log_domain(
    monkeypatch: pytest.MonkeyPatch, n_fixed: int, p: int
) -> None:
    monkeypatch.setattr(maxpro, "_BLOCK_ELEMENTS", 16 * p)
    points = np.random.default_rng(31).random((17, 2 * p))[:, ::2]
    if n_fixed:
        points[1] = points[0]
    points[-2:, 0] = [0.0, 1.0]
    result = maxpro._product_gradient(points, n_fixed)
    assert result is not None
    value, gradient = result
    expected, derivative = maxpro._log_gradient(points, n_fixed)
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(gradient, derivative, rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize("n_fixed", [0, 2])
@pytest.mark.parametrize("gaps", [(1e-110, 1.0), (1e-200, 1e-200)])
def test_unsafe_product_retries_in_logs(
    n_fixed: int, gaps: tuple[float, float]
) -> None:
    # The first case would overflow weight / gap. The second underflows
    # the product even before squaring it.
    points = np.random.default_rng(44).random((7, 3))
    points[0, :2] = 0.0
    points[-1, :2] = gaps
    with np.errstate(all="raise"):
        with np.errstate(under="ignore"):
            assert maxpro._product_gradient(points, n_fixed) is None
            expected, derivative = maxpro._log_gradient(points, n_fixed)
        if n_fixed:
            value, gradient = maxpro.log_maxpro_augment_value_and_gradient(
                points[:n_fixed], points[n_fixed:]
            )
        else:
            value, gradient = log_maxpro_value_and_gradient(points)
    assert np.isfinite(gradient).all()
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(gradient, derivative, rtol=1e-12)


@pytest.mark.parametrize("n_fixed", [0, 3])
def test_tiled_gradient_directional_derivative(
    monkeypatch: pytest.MonkeyPatch, n_fixed: int
) -> None:
    monkeypatch.setattr(maxpro, "_BLOCK_ELEMENTS", 4 * 4 * 3)
    rng = np.random.default_rng(24)
    points = rng.uniform(0.1, 0.9, (13, 3))
    direction = rng.normal(size=points.shape)
    direction[:n_fixed] = 0.0
    result = maxpro._product_gradient(points, n_fixed)
    assert result is not None
    _, gradient = result

    def objective(step: float) -> float:
        trial = points + step * direction
        return maxpro.log_maxpro_augment_criterion(trial[:n_fixed], trial[n_fixed:])

    step = 1e-7
    numeric = (objective(step) - objective(-step)) / (2 * step)
    np.testing.assert_allclose(
        (gradient * direction[n_fixed:]).sum(), numeric, rtol=1e-6
    )
