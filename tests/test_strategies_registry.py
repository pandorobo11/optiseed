"""Tests for optiseed.strategies.registry."""

import numpy as np
import pytest

from optiseed.core.config import (
    CONFIG_TYPES,
    METHODS,
    GFPConfig,
    LHSConfig,
    MaxProConfig,
    Method,
)
from optiseed.core.space import Space
from optiseed.strategies import best_candidate, gfp, lhs, maxpro, sobol
from optiseed.strategies.registry import (
    generate_points,
    get_method,
    list_methods,
    resolve_config,
)

SPACE = Space(np.array([[0.0, 1.0], [-5.0, 5.0]]))


def test_list_methods_matches_core_table() -> None:
    assert list_methods() == list(METHODS)


@pytest.mark.parametrize("method", METHODS)
def test_specs_agree_with_core_config_types(method: Method) -> None:
    spec = get_method(method)
    assert spec.name == method
    assert spec.config_type is CONFIG_TYPES[method]
    assert spec.default_config == CONFIG_TYPES[method]()


def test_generators_are_paired_with_their_modules() -> None:
    assert get_method("sobol").generate is sobol.generate
    assert get_method("lhs").generate is lhs.generate
    assert get_method("gfp").generate is gfp.generate
    assert get_method("best-candidate").generate is best_candidate.generate
    assert get_method("maxpro").generate is maxpro.generate


def test_get_method_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown method 'halton'"):
        get_method("halton")


def test_resolve_config() -> None:
    assert resolve_config("gfp", None, n_free=2, n_dim=2) == GFPConfig()
    config = GFPConfig(candidate_ratio=2)
    assert resolve_config("gfp", config, n_free=2, n_dim=2) is config
    with pytest.raises(ValueError, match="expected config of type GFPConfig"):
        resolve_config("gfp", LHSConfig(), n_free=2, n_dim=2)


@pytest.mark.parametrize(
    ("n_free", "n_dim", "expected"),
    [
        (49, 2, 1000),
        (50, 2, 1000),
        (51, 2, 1020),
        (999, 6, 59940),
        (1000, 6, 60000),
        (1001, 6, 60000),
    ],
)
def test_resolve_maxpro_automatic_budget(
    n_free: int, n_dim: int, expected: int
) -> None:
    config = MaxProConfig(continuous=False, max_iterations=19)
    resolved = resolve_config("maxpro", config, n_free=n_free, n_dim=n_dim)
    assert resolved == MaxProConfig(
        swap_iterations=expected, continuous=False, max_iterations=19
    )
    assert config.swap_iterations is None


@pytest.mark.parametrize("n_samples", [0, -3, True, 2.0, "4", None])
def test_generate_points_rejects_invalid_n_samples(n_samples: object) -> None:
    with pytest.raises(ValueError, match="n_samples"):
        generate_points("lhs", n_samples, SPACE, None, np.random.default_rng(0))


def test_generate_points_rejects_invalid_arguments() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="unknown method"):
        generate_points("random", 4, SPACE, None, rng)
    with pytest.raises(ValueError, match="expected config of type LHSConfig"):
        generate_points("lhs", 4, SPACE, GFPConfig(), rng)
    with pytest.raises(ValueError, match="Space"):
        generate_points("lhs", 4, [[0.0, 1.0]], None, rng)  # type: ignore[arg-type]


def test_generate_points_uses_given_config() -> None:
    config = LHSConfig(optimization=None, scramble=False)
    points = generate_points("lhs", 4, SPACE, config, np.random.default_rng(0))
    unit = SPACE.to_unit_cube(points)
    np.testing.assert_allclose(
        np.sort(unit, axis=0)[:, 0], [0.125, 0.375, 0.625, 0.875], rtol=0, atol=1e-12
    )
