"""Tests for optiseed.core.config."""

import json
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from optiseed.core.config import (
    CONFIG_TYPES,
    METHODS,
    BestCandidateConfig,
    GFPConfig,
    LHSConfig,
    MaxProConfig,
    SobolConfig,
    config_from_dict,
    config_to_dict,
    validate_config,
    validate_method,
)


def test_methods_and_config_types_agree() -> None:
    assert METHODS == ("sobol", "lhs", "gfp", "best-candidate", "maxpro")
    assert tuple(CONFIG_TYPES) == METHODS


def test_defaults() -> None:
    assert SobolConfig().scramble is True
    assert LHSConfig() == LHSConfig(optimization="random-cd", scramble=True)
    assert GFPConfig().candidate_ratio == 10
    assert BestCandidateConfig().candidates_per_point == 10
    assert MaxProConfig() == MaxProConfig(
        swap_iterations=None, continuous=True, max_iterations=200
    )


def test_configs_are_frozen() -> None:
    config = GFPConfig()
    with pytest.raises(FrozenInstanceError):
        config.candidate_ratio = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    ("config_type", "values", "message"),
    [
        (SobolConfig, {"scramble": 1}, "scramble to be a bool"),
        (LHSConfig, {"scramble": "yes"}, "scramble to be a bool"),
        (LHSConfig, {"optimization": "lloyd"}, "'random-cd' or None"),
        (GFPConfig, {"candidate_ratio": 0}, "positive integer"),
        (GFPConfig, {"candidate_ratio": True}, "integer"),
        (GFPConfig, {"candidate_ratio": 2.0}, "integer"),
        (BestCandidateConfig, {"candidates_per_point": -1}, "positive"),
        (MaxProConfig, {"swap_iterations": 0}, "swap_iterations"),
        (MaxProConfig, {"swap_iterations": True}, "swap_iterations to be an integer"),
        (MaxProConfig, {"continuous": None}, "continuous"),
        (MaxProConfig, {"max_iterations": False}, "max_iterations"),
    ],
)
def test_invalid_values_raise(
    config_type: Any, values: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        config_type(**values)


def test_numpy_values_are_normalized() -> None:
    config = MaxProConfig(
        swap_iterations=np.int64(5),  # type: ignore[arg-type]
        continuous=np.bool_(False),  # type: ignore[arg-type]
    )
    assert type(config.swap_iterations) is int
    assert type(config.continuous) is bool


@pytest.mark.parametrize("method", METHODS)
def test_validate_method_accepts_known(method: str) -> None:
    assert validate_method(method) == method


@pytest.mark.parametrize("method", ["Sobol", "random", "", None, 1])
def test_validate_method_rejects_unknown(method: object) -> None:
    with pytest.raises(ValueError, match="unknown method"):
        validate_method(method)


def test_validate_config_matches_method() -> None:
    config = LHSConfig()
    assert validate_config("lhs", config) is config
    with pytest.raises(ValueError, match="expected config of type SobolConfig"):
        validate_config("sobol", config)
    with pytest.raises(ValueError, match="got dict"):
        validate_config("sobol", {"scramble": True})


@pytest.mark.parametrize("method", METHODS)
def test_config_dict_round_trip(method: Any) -> None:
    config = CONFIG_TYPES[method]()
    assert config_from_dict(method, config_to_dict(config)) == config


def test_config_to_dict_values() -> None:
    assert config_to_dict(MaxProConfig(continuous=False)) == {
        "swap_iterations": None,
        "continuous": False,
        "max_iterations": 200,
    }


def test_maxpro_auto_config_round_trips_through_json() -> None:
    config = MaxProConfig(continuous=False)
    encoded = json.dumps(config_to_dict(config))
    assert '"swap_iterations": null' in encoded
    assert config_from_dict("maxpro", json.loads(encoded)) == config


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"candidate_ratio": 3, "extra": 1},
        {"candidates_per_point": 3},
        {1: 3},
    ],
)
def test_config_from_dict_rejects_wrong_keys(data: dict[Any, Any]) -> None:
    with pytest.raises(ValueError, match="expected config keys"):
        config_from_dict("gfp", data)


def test_config_from_dict_rejects_non_mapping() -> None:
    with pytest.raises(ValueError, match="mapping"):
        config_from_dict("gfp", [("candidate_ratio", 3)])


def test_config_from_dict_rejects_invalid_value() -> None:
    with pytest.raises(ValueError, match="optimization"):
        config_from_dict("lhs", {"optimization": "maximin", "scramble": True})


def test_lhs_optimization_must_be_a_string() -> None:
    with pytest.raises(ValueError, match="random-cd"):
        LHSConfig(optimization=np.array(["random-cd"]))  # type: ignore[arg-type]
