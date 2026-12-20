"""Tests for optiseed.core.design."""

import json
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from optiseed.core.config import GFPConfig, LHSConfig, MaxProConfig, SobolConfig
from optiseed.core.design import Design, QualityReport
from optiseed.core.space import Space

VERSIONS = {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"}
POINTS = np.array([[0.2, -3.1], [0.5, 1.7], [1.0 / 3.0, 0.1 + 0.2]])


def _design(**overrides: Any) -> Design:
    values: dict[str, Any] = {
        "points": POINTS,
        "space": Space(np.array([[0.0, 1.0], [-5.0, 5.0]])),
        "method": "lhs",
        "config": LHSConfig(),
        "seed": 42,
        "versions": VERSIONS,
    }
    values.update(overrides)
    return Design(**values)


def test_fields_and_n_samples() -> None:
    design = _design()
    assert design.n_samples == 3
    assert design.method == "lhs"
    assert design.seed == 42
    assert dict(design.versions) == VERSIONS


@pytest.mark.parametrize("n_existing", [0, 5])
def test_maxpro_design_resolves_auto_budget(n_existing: int) -> None:
    points = np.random.default_rng(0).random((34 + n_existing, 3))
    space = Space(np.array([[0.0, 1.0]] * 3))
    config = MaxProConfig()
    design = _design(
        points=points,
        space=space,
        method="maxpro",
        config=config,
        n_existing=n_existing,
    )
    assert design.config == MaxProConfig(swap_iterations=1020)
    assert config.swap_iterations is None


def test_points_are_a_read_only_copy() -> None:
    source = POINTS.copy()
    design = _design(points=source)
    source[0, 0] = 0.9
    assert design.points[0, 0] == 0.2
    with pytest.raises(ValueError, match="read-only"):
        design.points[0, 0] = 0.1
    with pytest.raises(FrozenInstanceError):
        design.seed = 1  # type: ignore[misc]


def test_versions_are_a_read_only_copy() -> None:
    source = dict(VERSIONS)
    design = _design(versions=source)
    source["numpy"] = "0.0"
    assert design.versions["numpy"] == "2.3.4"
    with pytest.raises(TypeError):
        design.versions["numpy"] = "1.0"  # type: ignore[index]


def test_equality() -> None:
    assert _design() == _design()
    assert _design() != _design(seed=43)
    assert _design() != _design(points=POINTS[:2])
    assert _design() != _design(config=LHSConfig(scramble=False))
    assert _design() != _design(versions={**VERSIONS, "numpy": "2.0"})
    assert _design() != _design(space=Space(np.array([[0.0, 1.0], [-5.0, 6.0]])))
    assert _design() != _design(method="sobol", config=SobolConfig())
    assert _design() != "design"


def test_design_is_unhashable() -> None:
    with pytest.raises(TypeError):
        hash(_design())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"space": [[0.0, 1.0]]}, "Space"),
        ({"method": "random"}, "unknown method"),
        ({"config": SobolConfig()}, "expected config of type LHSConfig"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"versions": ["0.1.0"]}, "versions to be a mapping"),
        ({"versions": {"optiseed": "0.1.0", "numpy": "2"}}, "\\['scipy'\\]"),
        ({"versions": {**VERSIONS, "python": 3}}, "str to str"),
        ({"points": POINTS[:, :1]}, "shape"),
        ({"points": np.empty((0, 2))}, "shape"),
        ({"points": [[0.5, 5.5]]}, "outside"),
        ({"points": [[np.nan, 0.0]]}, "finite"),
        ({"n_existing": -1}, "non-negative"),
        ({"n_existing": True}, "n_existing to be an integer"),
        ({"n_existing": 3}, "smaller than the number of points"),
        ({"n_existing": 1}, "'gfp', 'best-candidate', 'maxpro'"),
    ],
)
def test_invalid_fields_raise(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _design(**overrides)


def test_to_dict_layout() -> None:
    data = _design(
        space=Space(np.array([[0.0, 1.0], [-5.0, 5.0]]), ("a", "b"))
    ).to_dict()
    assert data == {
        "schema_version": 2,
        "versions": VERSIONS,
        "method": "lhs",
        "config": {"optimization": "random-cd", "scramble": True},
        "seed": 42,
        "rng": "PCG64",
        "space": {
            "parameters": [
                {"kind": "continuous", "name": "a", "lower": 0.0, "upper": 1.0},
                {"kind": "continuous", "name": "b", "lower": -5.0, "upper": 5.0},
            ]
        },
        "points": POINTS.tolist(),
        "n_existing": 0,
    }


def test_json_round_trip_is_bit_exact() -> None:
    design = _design(method="gfp", config=GFPConfig(candidate_ratio=3), seed=0)
    restored = Design.from_dict(json.loads(json.dumps(design.to_dict())))
    assert restored == design
    assert np.array_equal(restored.points, design.points)
    assert restored.points.tobytes() == design.points.tobytes()
    with pytest.raises(TypeError):
        restored.versions["numpy"] = "1"  # type: ignore[index]


def _data(**overrides: Any) -> dict[str, Any]:
    """Return version 1 data, which is no longer written but still read."""
    design = _design()
    data = design.to_dict()
    data["schema_version"] = 1
    data["space"] = {
        "bounds": design.space.bounds.tolist(),
        "names": list(design.space.names),
    }
    data.update(overrides)
    return data


def test_version_1_data_is_read_and_becomes_version_2() -> None:
    restored = Design.from_dict(json.loads(json.dumps(_data())))
    assert restored == _design()
    assert restored.points.tobytes() == _design().points.tobytes()
    assert restored.to_dict() == _design().to_dict()
    assert restored.to_dict()["schema_version"] == 2


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            _data(schema_version=2),
            "invalid space keys",
        ),
        (_data(schema_version=3), "unsupported schema_version"),
        (_data(schema_version=0), "unsupported schema_version"),
        (_data(schema_version=True), "unsupported schema_version"),
        (_data(schema_version="1"), "unsupported schema_version"),
        (_data(extra=1), "unknown \\['extra'\\]"),
        ({k: v for k, v in _data().items() if k != "seed"}, "missing \\['seed'\\]"),
        (_data(rng="MT19937"), "expected rng 'PCG64'"),
        (_data(versions={"optiseed": "0.1.0"}), "versions to include"),
        (_data(space=[[0.0, 1.0]]), "space to be a mapping"),
        (_data(space={"bounds": [[0.0, 1.0]]}), "missing \\['names'\\]"),
        (_data(space={"bounds": [[0.0, 1.0]], "names": "x0"}), "names to be a list"),
        (_data(space={"bounds": [[1.0, 0.0]], "names": ["x0"]}), "lower < upper"),
        (_data(space={"bounds": [[0.0, True]], "names": ["x0"]}), "only numbers"),
        (_data(method="random"), "unknown method"),
        (_data(config={"scramble": True}), "expected config keys"),
        (_data(config={"optimization": "x", "scramble": True}), "optimization"),
        (_data(seed=2**63), "seed"),
        (_data(seed=1.5), "seed"),
        ({k: v for k, v in _data().items() if k != "schema_version"}, "missing"),
        (
            {k: v for k, v in _data().items() if k != "n_existing"},
            "missing \\['n_existing'\\], unknown \\[\\]",
        ),
        (_data(n_existing=-1), "non-negative"),
        (_data(n_existing=1.0), "n_existing to be an integer"),
        (_data(n_existing=3), "smaller than the number of points 3"),
        (_data(n_existing=1), "n_existing > 0"),
        (_data(points=[[0.2, -3.1], [0.5]]), "rectangular"),
        (_data(points=[0.2, -3.1]), "shape"),
        (_data(points=[[0.2, 6.0]]), "outside"),
        (_data(points=[[0.2, "nan"]]), "only numbers"),
    ],
)
def test_from_dict_rejects_invalid_data(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Design.from_dict(data)


def test_from_dict_rejects_non_mapping() -> None:
    with pytest.raises(ValueError, match="mapping"):
        Design.from_dict([])  # type: ignore[arg-type]


def test_from_dict_rejects_non_finite_points() -> None:
    with pytest.raises(ValueError, match="finite"):
        Design.from_dict(_data(points=[[0.2, float("inf")]]))


@pytest.mark.parametrize(
    "points",
    [
        [[10**400, 0.0]],
        [np.array([True, False])],
        [np.array([0.2 + 0j, 0.1])],
    ],
)
def test_from_dict_rejects_malformed_numbers(points: object) -> None:
    with pytest.raises(ValueError, match="expected points"):
        Design.from_dict(_data(points=points))


def test_quality_report_is_frozen() -> None:
    report = QualityReport(
        n_samples=2,
        n_dim=1,
        centered_discrepancy=0.1,
        min_distance=0.5,
        covering_radius=0.25,
        projection_2d_min_distance=None,
        maxpro_criterion=4.0,
    )
    assert report.projection_2d_min_distance is None
    with pytest.raises(FrozenInstanceError):
        report.n_dim = 3  # type: ignore[misc]


def test_n_existing_defaults_to_zero_and_is_compared() -> None:
    design = _design(method="gfp", config=GFPConfig())
    assert design.n_existing == 0
    augmented = _design(method="gfp", config=GFPConfig(), n_existing=2)
    assert augmented.n_existing == 2
    assert augmented != design
    assert Design.from_dict(augmented.to_dict()) == augmented


def test_n_existing_accepts_numpy_integers() -> None:
    design = _design(method="maxpro", config=MaxProConfig(), n_existing=np.int64(1))
    assert design.n_existing == 1
    assert type(design.n_existing) is int
