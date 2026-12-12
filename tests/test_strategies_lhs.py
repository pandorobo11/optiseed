"""Tests for optiseed.strategies.lhs."""

import numpy as np
import pytest
from scipy.stats import qmc

from optiseed.core.config import LHSConfig
from optiseed.strategies.lhs import sample_unit

CONFIGS = [
    LHSConfig(),
    LHSConfig(optimization=None),
    LHSConfig(scramble=False),
    LHSConfig(optimization=None, scramble=False),
]


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize(("n_samples", "n_dim"), [(10, 3), (7, 1), (1, 2)])
def test_one_point_per_cell(config: LHSConfig, n_samples: int, n_dim: int) -> None:
    points = sample_unit(n_samples, n_dim, config, np.random.default_rng(2))
    cells = np.floor(points * n_samples).astype(int)
    for column in cells.T:
        assert sorted(column.tolist()) == list(range(n_samples))


@pytest.mark.parametrize("optimization", ["random-cd", None])
def test_unscrambled_points_are_cell_centers(optimization: str | None) -> None:
    config = LHSConfig(optimization=optimization, scramble=False)  # type: ignore[arg-type]
    points = sample_unit(8, 3, config, np.random.default_rng(3))
    offsets = points * 8 - np.floor(points * 8)
    np.testing.assert_allclose(offsets, 0.5, rtol=0, atol=1e-12)


def test_delegates_to_scipy() -> None:
    points = sample_unit(6, 2, LHSConfig(), np.random.default_rng(4))
    expected = qmc.LatinHypercube(
        2, scramble=True, optimization="random-cd", rng=np.random.default_rng(4)
    ).random(6)
    assert np.array_equal(points, expected)
