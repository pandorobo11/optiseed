"""Properties shared by every sampling strategy."""

import numpy as np
import pytest

from optiseed.core.config import METHODS, Method, SobolConfig
from optiseed.core.rng import make_generator
from optiseed.core.space import Space
from optiseed.strategies.registry import generate_points

SPACE = Space(np.array([[-5.0, 5.0], [100.0, 200.0], [0.0, 1e-3]]))


def _sample(method: Method, n_samples: int, space: Space, seed: int) -> np.ndarray:
    return generate_points(method, n_samples, space, None, make_generator(seed))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", [0, 12345])
def test_same_seed_gives_same_points(method: Method, seed: int) -> None:
    first = _sample(method, 9, SPACE, seed)
    second = _sample(method, 9, SPACE, seed)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("method", METHODS)
def test_different_seeds_give_different_points(method: Method) -> None:
    assert not np.array_equal(
        _sample(method, 9, SPACE, 0), _sample(method, 9, SPACE, 1)
    )


def test_unscrambled_sobol_is_deterministic() -> None:
    config = SobolConfig(scramble=False)
    first = generate_points("sobol", 8, SPACE, config, make_generator(0))
    second = generate_points("sobol", 8, SPACE, config, make_generator(1))
    assert np.array_equal(first, second)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("n_samples", "n_dim"), [(9, 3), (1, 3), (6, 1), (1, 1)])
def test_shape_and_bounds(method: Method, n_samples: int, n_dim: int) -> None:
    space = Space(SPACE.bounds[:n_dim])
    points = _sample(method, n_samples, space, 7)
    assert points.shape == (n_samples, n_dim)
    assert points.dtype == np.float64
    assert np.all(np.isfinite(points))
    assert np.all(points >= space.bounds[:, 0])
    assert np.all(points <= space.bounds[:, 1])


@pytest.mark.parametrize("method", METHODS)
def test_points_are_distinct(method: Method) -> None:
    points = _sample(method, 16, SPACE, 3)
    assert np.unique(points, axis=0).shape[0] == 16
