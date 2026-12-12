"""Tests of :func:`optiseed.api.sample`, :func:`make_config` and the exports."""

from importlib import metadata
from typing import Any

import numpy as np
import pytest
import scipy

import optiseed
from optiseed import api
from optiseed.core.config import CONFIG_TYPES, METHODS, Method
from optiseed.strategies import registry

SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("a", "b"))

EXPLICIT_CONFIGS: dict[Method, api.Config] = {
    "sobol": api.SobolConfig(scramble=False),
    "lhs": api.LHSConfig(optimization=None, scramble=False),
    "gfp": api.GFPConfig(candidate_ratio=3),
    "best-candidate": api.BestCandidateConfig(candidates_per_point=2),
    "maxpro": api.MaxProConfig(swap_iterations=50, continuous=False),
}


def test_root_package_reexports_api() -> None:
    for name in api.__all__:
        assert getattr(optiseed, name) is getattr(api, name)
    assert set(optiseed.__all__) == {*api.__all__, "__version__"}


def test_list_methods_matches_registry() -> None:
    assert api.list_methods() == registry.list_methods() == list(METHODS)
    assert len(api.list_methods()) == 5


@pytest.mark.parametrize("method", METHODS)
def test_default_config_is_used_and_recorded(method: Method) -> None:
    design = api.sample(5, SPACE, method, seed=0)
    expected = (
        api.MaxProConfig(swap_iterations=1000)
        if method == "maxpro"
        else CONFIG_TYPES[method]()
    )
    assert design.config == expected
    assert design.method == method
    assert design.space == SPACE
    assert design.points.shape == (5, 2)


def test_maxpro_records_automatic_budget_for_sampling() -> None:
    config = api.MaxProConfig(continuous=False)
    design = api.sample(51, SPACE, "maxpro", config=config, seed=0)
    assert design.config == api.MaxProConfig(swap_iterations=1020, continuous=False)
    assert design.to_dict()["config"]["swap_iterations"] == 1020
    assert design == api.sample(
        51, SPACE, design.method, config=design.config, seed=design.seed
    )


def test_maxpro_explicit_1000_matches_previous_default_annealing() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
    # Captured from origin/main at 22020f8 with the old default swap budget
    # and continuous refinement disabled to isolate the annealing stage.
    previous = np.array(
        [
            [0.23583068949234953, 0.8379904756031793],
            [0.31941435283754366, 0.21859922864182668],
            [0.8942559093712574, 0.4209157119036255],
            [0.5142656117792801, 0.5452707408987052],
        ]
    )
    for swaps in (1000, None):
        design = api.sample(
            4,
            space,
            "maxpro",
            config=api.MaxProConfig(swap_iterations=swaps, continuous=False),
            seed=0,
        )
        np.testing.assert_array_equal(design.points, previous)


@pytest.mark.parametrize("method", METHODS)
def test_explicit_config_is_recorded(method: Method) -> None:
    config = EXPLICIT_CONFIGS[method]
    design = api.sample(4, SPACE, method, config=config, seed=3)
    assert design.config is config


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", [0, 1, 2**63 - 1])
def test_explicit_seed_reproduces_points(method: Method, seed: int) -> None:
    first = api.sample(6, SPACE, method, seed=seed)
    second = api.sample(6, SPACE, method, seed=seed)
    assert first.seed == seed
    assert np.array_equal(first.points, second.points)
    assert first == second


@pytest.mark.parametrize("method", METHODS)
def test_recorded_seed_of_unseeded_design_reproduces_points(method: Method) -> None:
    design = api.sample(6, SPACE, method)
    assert 0 <= design.seed < 2**63
    again = api.sample(
        design.n_samples,
        design.space,
        design.method,
        config=design.config,
        seed=design.seed,
    )
    assert np.array_equal(design.points, again.points)


def test_sample_matches_registry_generator() -> None:
    from optiseed.core.rng import make_generator

    design = api.sample(7, SPACE, "gfp", seed=11)
    expected = registry.generate_points("gfp", 7, SPACE, None, make_generator(11))
    assert np.array_equal(design.points, expected)


def test_versions_are_recorded() -> None:
    design = api.sample(2, SPACE, "sobol", seed=0)
    assert dict(design.versions) == {
        "optiseed": optiseed.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def test_missing_package_metadata_is_a_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.version", missing)
    with pytest.raises(RuntimeError, match="install the optiseed package"):
        api.sample(2, SPACE, "sobol", seed=0)


@pytest.mark.parametrize("method", ["unknown", "LHS", "", None, 1])
def test_unknown_method_is_rejected(method: Any) -> None:
    with pytest.raises(ValueError, match="unknown method"):
        api.sample(4, SPACE, method, seed=0)


@pytest.mark.parametrize(
    ("method", "config"),
    [
        ("sobol", api.LHSConfig()),
        ("lhs", api.SobolConfig()),
        ("maxpro", api.GFPConfig()),
        ("gfp", {"candidate_ratio": 3}),
    ],
)
def test_mismatched_config_is_rejected(method: Method, config: Any) -> None:
    with pytest.raises(ValueError, match="expected config of type"):
        api.sample(4, SPACE, method, config=config, seed=0)


@pytest.mark.parametrize("n_samples", [0, -1, True, False, 2.0, "3", None])
def test_invalid_n_samples_is_rejected(n_samples: Any) -> None:
    with pytest.raises(ValueError, match="n_samples"):
        api.sample(n_samples, SPACE, "lhs", seed=0)


@pytest.mark.parametrize("seed", [-1, 2**63, True, 1.0, "1"])
def test_invalid_seed_is_rejected(seed: Any) -> None:
    with pytest.raises(ValueError, match="seed"):
        api.sample(4, SPACE, "lhs", seed=seed)


def test_space_must_be_a_space() -> None:
    with pytest.raises(ValueError, match="expected space to be a Space"):
        api.sample(4, [[0.0, 1.0]], "lhs", seed=0)  # type: ignore[arg-type]


def test_sample_arguments_after_method_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        api.sample(4, SPACE, "lhs", None, 0)  # type: ignore[call-arg]


def test_make_config_overrides_defaults() -> None:
    assert api.make_config("gfp") == api.GFPConfig()
    assert api.make_config("gfp", candidate_ratio=20) == api.GFPConfig(20)
    assert api.make_config("lhs", optimization=None) == api.LHSConfig(
        optimization=None, scramble=True
    )
    assert api.make_config("maxpro", swap_iterations=None) == api.MaxProConfig()


def test_make_config_rejects_unknown_fields_and_values() -> None:
    with pytest.raises(ValueError, match="unknown \\['ratio'\\]"):
        api.make_config("gfp", ratio=2)
    with pytest.raises(ValueError, match="candidate_ratio"):
        api.make_config("gfp", candidate_ratio=0)
    with pytest.raises(ValueError, match="scramble"):
        api.make_config("sobol", scramble="yes")
    with pytest.raises(ValueError, match="unknown method"):
        api.make_config("nope")  # type: ignore[arg-type]
