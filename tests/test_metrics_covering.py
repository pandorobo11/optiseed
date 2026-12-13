"""Tests for optiseed.metrics.covering."""

import itertools
import math
import tracemalloc
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from optiseed import api
from optiseed.metrics import covering
from optiseed.metrics.covering import covering_radius


def _probe_generator() -> np.random.Generator:
    # Built independently of the implementation from the documented entropy.
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(covering.PROBE_ENTROPY))
    )


def _documented_probes(n_dim: int) -> npt.NDArray[np.float64]:
    """Return the documented probe set, generated in one call."""
    if n_dim <= 21201:
        probes = qmc.Sobol(n_dim, scramble=True, rng=_probe_generator()).random(2**14)
    else:
        probes = _probe_generator().random((2**14, n_dim))
    if n_dim > 10:
        return probes
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=n_dim)))
    return np.vstack([probes, corners])


def _chunked_min_distance(
    probes: npt.NDArray[np.float64], points: npt.NDArray[np.float64]
) -> Iterator[npt.NDArray[np.float64]]:
    """Yield nearest-point distances of ``probes`` in chunks (bounded memory)."""
    # At most 2**22 distances (32 MiB) per chunk, whatever the design size.
    rows = max(1, 2**22 // len(points))
    for start in range(0, len(probes), rows):
        yield cdist(probes[start : start + rows], points).min(axis=1)


def _brute_force_estimate(
    probes: npt.NDArray[np.float64], points: npt.NDArray[np.float64]
) -> float:
    return max(float(chunk.max()) for chunk in _chunked_min_distance(probes, points))


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        ([[0.5]], 0.5),
        ([[0.25], [0.75]], 0.25),
        ([[0.5, 0.5]], math.sqrt(2.0) / 2.0),
        ([[0.5, 0.5, 0.5]], math.sqrt(3.0) / 2.0),
    ],
)
def test_analytic_values(points: list[list[float]], expected: float) -> None:
    # The farthest point of the cube is a corner, which is
    # probed, so the estimate is exact.
    np.testing.assert_allclose(covering_radius(points), expected, rtol=1e-15)


def test_interior_maximum_in_one_dimension() -> None:
    # The widest gap is between 0.0 and 0.6, with midpoint 0.3. The first
    # 2**14 points of a scrambled Sobol' sequence in one dimension put exactly
    # one point in each interval of width 2**-14, so a probe lies within
    # 2**-14 of the midpoint.
    value = covering_radius([[0.0], [0.6], [1.0]])
    assert 0.3 - 2.0**-14 <= value <= 0.3
    value = covering_radius([[0.0], [1.0]])
    assert 0.5 - 2.0**-14 <= value <= 0.5


def test_bounded_by_dense_grid_in_two_dimensions() -> None:
    points = np.random.default_rng(0).random((30, 2))
    estimate = covering_radius(points)
    size = 1001
    axis = np.linspace(0.0, 1.0, size)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    grid_value = _brute_force_estimate(grid, points)
    # Every point of the cube is within half a grid diagonal of the grid, so
    # grid_value + half_diagonal bounds the true covering radius from above.
    half_diagonal = math.sqrt(2.0) / (2.0 * (size - 1))
    assert estimate <= grid_value + half_diagonal + 1e-12
    # Empirical: 16384 probes in two dimensions are about as dense as the
    # 1001 x 1001 grid's resolution near the maximum.
    assert estimate >= grid_value - 0.01


@pytest.mark.parametrize(("n_samples", "n_dim"), [(50, 1), (50, 4), (30, 11)])
def test_matches_brute_force_on_documented_probes(n_samples: int, n_dim: int) -> None:
    points = np.random.default_rng(n_dim).random((n_samples, n_dim))
    expected = _brute_force_estimate(_documented_probes(n_dim), points)
    np.testing.assert_allclose(covering_radius(points), expected, rtol=1e-12)


def test_deterministic() -> None:
    points = np.random.default_rng(3).random((40, 5))
    assert covering_radius(points) == covering_radius(points.copy())


def test_more_points_do_not_increase_value() -> None:
    points = np.random.default_rng(4).random((40, 3))
    extra = np.vstack([points, np.random.default_rng(5).random((40, 3))])
    assert covering_radius(extra) <= covering_radius(points)


def test_documented_constants() -> None:
    assert covering.PROBE_COUNT == 2**14
    assert covering.MAX_CORNER_DIM == 10
    assert covering.SOBOL_MAX_DIM == 21201
    # Optiseed seeds lie in [0, 2**63); the probe entropy must not be one.
    assert covering.PROBE_ENTROPY >= 2**64
    assert covering.PROBE_ENTROPY.to_bytes(16, "big") == b"optiseed-coverin"


@pytest.mark.parametrize("n_dim", [1, 2, 10, 11, 300])
def test_probe_set_is_documented_sequence(n_dim: int) -> None:
    probes = np.vstack(list(covering._probe_batches(n_dim)))
    expected = _documented_probes(n_dim)
    n_corners = 2**n_dim if n_dim <= 10 else 0
    assert probes.shape == expected.shape == (2**14 + n_corners, n_dim)
    np.testing.assert_array_equal(probes[: 2**14], expected[: 2**14])
    # The order of the corners is not part of the documented contract.
    np.testing.assert_array_equal(
        np.unique(probes[2**14 :], axis=0), np.unique(expected[2**14 :], axis=0)
    )
    assert np.all((probes >= 0.0) & (probes <= 1.0))


@pytest.mark.parametrize("n_dim", [1, 5, 1000, 1025, 21201])
def test_probe_batches_are_bounded(n_dim: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(covering, "PROBE_COUNT", 64)
    batches = list(covering._probe_batches(n_dim))
    sobol_batches = batches[:-1] if n_dim <= 10 else batches
    assert sum(len(batch) for batch in sobol_batches) == 64
    for batch in sobol_batches:
        assert 1 <= len(batch) <= 1024
        assert len(batch) * n_dim <= max(2**20, n_dim)


def test_uniform_probes_above_sobol_dimension_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(covering, "PROBE_COUNT", 40)
    n_dim = 21202
    probes = np.vstack(list(covering._probe_batches(n_dim)))
    np.testing.assert_array_equal(probes, _probe_generator().random((40, n_dim)))
    point = np.full((1, n_dim), 0.5)
    expected = float(np.max(np.linalg.norm(probes - point, axis=1)))
    np.testing.assert_allclose(covering_radius(point), expected, rtol=1e-12)


def test_unscrambled_sobol_design_does_not_collapse() -> None:
    # Regression: the probes used to be the unscrambled Sobol' sequence, so
    # this design contained every probe and the estimate was exactly 0.
    space = api.Space(np.array([[0.0, 1.0]] * 11))
    design = api.sample(
        2**14, space, "sobol", config=api.SobolConfig(scramble=False), seed=0
    )
    # Any point of the cube gives a lower bound of the true covering radius.
    far = float(cdist(np.full((1, 11), 1.0 / 3.0), design.points).min())
    assert far > 0.37
    estimate = covering_radius(design.points)
    assert estimate > far


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scrambled_sobol_designs_do_not_coincide_with_probes(seed: int) -> None:
    space = api.Space(np.array([[0.0, 1.0]] * 11))
    design = api.sample(2**14, space, "sobol", seed=seed)
    probes = _documented_probes(11)
    nearest = min(
        float(chunk.min()) for chunk in _chunked_min_distance(probes, design.points)
    )
    assert nearest > 1e-6
    assert covering_radius(design.points) > 0.3


@pytest.mark.parametrize(
    ("points", "match"),
    [
        ([0.1, 0.2], "shape"),
        (np.empty((0, 2)), "shape"),
        ([[0.1, 1.5]], "within bounds"),
        ([[0.1, float("nan")]], "finite"),
    ],
)
def test_rejects_invalid_points(points: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        covering_radius(points)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_dim", [10, 20])
def test_blocked_radius_matches_tree(n_dim: int) -> None:
    points = np.random.default_rng(12).random((1031, n_dim))
    tree = KDTree(points)
    expected = np.max(tree.query(_documented_probes(n_dim))[0])
    np.testing.assert_allclose(covering_radius(points), expected, rtol=1e-15)


def test_blocked_radius_refines_near_coincidences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every dot-product distance can round to zero or noise. The nearest
    # design points lie in the short final tile, including an exact tie.
    monkeypatch.setattr(covering, "PROBE_COUNT", 16)
    probes = next(covering._probe_batches(11))
    points = np.vstack((np.zeros((1024, 11)), probes, probes[-1]))
    assert covering_radius(points) == 0.0
    points[-3, 0] += 2.0**-40
    assert covering_radius(points) == 2.0**-40


def test_large_design_bounds_distance_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even this short probe batch would need 97 MiB for an unblocked product.
    monkeypatch.setattr(covering, "PROBE_COUNT", 128)
    points = np.random.default_rng(9).random((100_000, 11))
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        covering_radius(points)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    assert peak - before < 32 * 1024**2
