"""Log sampling, scoring and persistence in continuous and mixed spaces."""

import copy
import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api

RE = api.Continuous("Re", 1e4, 1e8, scale="log")
LOG = api.Space.from_parameters([RE, api.Continuous("angle", -2, 4)])
MIX = api.Space.from_parameters([*LOG.parameters, api.Integer("n", 1, 3)])


@pytest.mark.parametrize("scale", ["Log", "", None, 1, ["log"]])
def test_invalid_scale(scale: Any) -> None:
    with pytest.raises(ValueError, match=r"expected scale .*got"):
        api.Continuous("x", 1, 2, scale=scale)


@pytest.mark.parametrize("lower", [0, -1])
def test_log_requires_positive_bounds(lower: int) -> None:
    with pytest.raises(ValueError, match=r"expected a positive lower bound .*got"):
        replace(RE, lower=lower)


def test_scale_identity() -> None:
    linear = api.Space(LOG.bounds, LOG.names)
    assert linear != LOG
    assert linear.parameters[0] == replace(RE, scale="linear")
    assert len({linear.parameters, LOG.parameters}) == 2
    assert "scale='log'" in repr(LOG)
    for restored in (
        copy.copy(LOG),
        copy.deepcopy(LOG),
        pickle.loads(pickle.dumps(LOG)),
        replace(LOG),
    ):
        assert restored == LOG
        assert not restored.bounds.flags.writeable
        assert restored.to_unit_cube([[1e6, 1]])[0, 0] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "lo,hi",
    [
        (1e4, 1e8),
        (1e300, 1.000000000000001e300),
        (5e-324, float(np.finfo(float).max)),
        (2, 3),
    ],
)
def test_log_endpoints(lo: float, hi: float) -> None:
    space = api.Space.from_parameters([api.Continuous("x", lo, hi, scale="log")])
    unit = np.linspace(0, 1, 17)[:, None]
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        points = space.from_unit_cube(unit)
        restored = space.to_unit_cube(points)
    np.testing.assert_array_equal(points[[0, -1], 0], [lo, hi])
    np.testing.assert_array_equal(restored[[0, -1], 0], [0, 1])
    assert np.all(np.diff(restored[:, 0]) >= 0)
    if hi - lo > lo * 1e-10:
        np.testing.assert_allclose(restored, unit, atol=2e-13, rtol=0)


@pytest.mark.parametrize("method", ["sobol", "lhs"])
def test_decades(method: api.Method) -> None:
    points = api.sample(256, api.Space.from_parameters([RE]), method, seed=7).points
    np.testing.assert_array_equal(
        np.histogram(points, np.logspace(4, 8, 5))[0], [64] * 4
    )
    assert np.median(points) == pytest.approx(1e6, rel=0.04)


@pytest.mark.parametrize("space", [LOG, MIX])
@pytest.mark.parametrize("method", api.list_methods())
def test_log_sampling(space: api.Space, method: api.Method) -> None:
    design = api.sample(8, space, method, seed=12)
    unit = space.to_unit_cube(design.points)
    np.testing.assert_allclose(
        unit[:, 0], (np.log10(design.points[:, 0]) - 4) / 4, atol=1e-14
    )
    np.testing.assert_allclose(space.from_unit_cube(unit), design.points, atol=1e-14)
    assert np.ptp(unit[:, 0]) > 0.4
    assert design == api.sample(8, space, method, seed=12)


@pytest.mark.parametrize("space", [LOG, MIX])
@pytest.mark.parametrize("method", api.list_augment_methods())
def test_log_augment(space: api.Space, method: api.Method) -> None:
    existing = api.sample(4, space, "sobol", seed=3).points
    design = api.augment(existing, 4, space, method, seed=7)
    np.testing.assert_array_equal(design.points[:4], existing)
    assert design.points.shape == (8, space.n_dim)
    space.to_unit_cube(design.points)


@pytest.mark.parametrize("space", [LOG, MIX])
def test_log_metrics_and_selection(space: api.Space) -> None:
    reference = api.Space.from_parameters(
        [api.Continuous("Re", 4, 8), *space.parameters[1:]]
    )
    points = api.sample(16, space, "sobol", seed=13).points
    transformed = points.copy()
    transformed[:, 0] = np.log10(points[:, 0])
    expected = api.evaluate_points(transformed, space=reference)
    actual = asdict(api.evaluate_points(points, space=space))
    for key, value in asdict(expected).items():
        if value is None:
            assert actual[key] is None
        else:
            assert actual[key] == pytest.approx(value, rel=1e-12)
    for config in (api.SelectConfig(), api.SelectConfig("maxpro")):
        selection = api.select(
            points[1:], 5, space=space, existing=points[:1], config=config
        )
        manual = api.select(
            transformed[1:], 5, space=reference, existing=transformed[:1], config=config
        )
        np.testing.assert_array_equal(selection.indices, manual.indices)
        np.testing.assert_array_equal(selection.points, points[1:][manual.indices])


@pytest.mark.parametrize("space", [LOG, MIX])
def test_original_units(space: api.Space, tmp_path: Path) -> None:
    constraint = api.parse_constraint("Re <= 1000000", space)
    points = api.feasible_candidates(space, constraint, 32, seed=42).points
    assert np.all((points[:, 0] >= 1e4) & (points[:, 0] <= 1e6))
    assert np.count_nonzero(points[:, 0] < 1e5) == 16
    records = space.to_records(points)
    assert records[0]["Re"] == points[0, 0]
    np.testing.assert_array_equal(space.from_records(records), points)
    path = tmp_path / "points.csv"
    api.save_points(points, path, space=space)
    assert float(path.read_text().splitlines()[1].split(",")[0]) == points[0, 0]
    np.testing.assert_array_equal(api.load_points(path, space=space), points)
    points = points.copy()
    points[0, 0] = 0
    with pytest.raises(ValueError):
        space.to_unit_cube(points)


@pytest.mark.parametrize("space", [LOG, MIX])
def test_log_json(space: api.Space, tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    api.save_space(space, path)
    assert api.load_space(path) == space
    data = json.loads(path.read_bytes())
    assert data["schema_version"] == 2
    assert data["parameters"][0]["scale"] == "log"
    assert all("scale" not in item for item in data["parameters"][1:])
    design = api.sample(4, space, "lhs", seed=1)
    api.save_design(design, path)
    assert api.load_design(path) == design
    payload = design.to_dict()
    assert payload["schema_version"] == 2
    assert payload["space"]["parameters"] == data["parameters"]
    payload["space"]["parameters"][0]["kind"] = "integer"
    with pytest.raises(ValueError, match=r"unknown .*scale"):
        api.Design.from_dict(payload)


@pytest.mark.parametrize("space", [LOG, MIX])
def test_explicit_linear_bytes(space: api.Space, tmp_path: Path) -> None:
    files = []
    for p in (api.Continuous("Re", 1e4, 1e8), replace(RE, scale="linear")):
        linear = api.Space.from_parameters([p, *space.parameters[1:]])
        path = tmp_path / "data.json"
        api.save_space(linear, path)
        raw = path.read_bytes()
        api.save_design(api.sample(4, linear, "sobol", seed=42), path)
        files.append((raw, path.read_bytes()))
    assert files[0] == files[1]
    assert all(b'"scale"' not in raw for raw in files[0])


def test_log_transform_skips_linear_arithmetic() -> None:
    space = api.Space.from_parameters(
        [
            api.Continuous("wide", 1e-300, 1e300, scale="log"),
            api.Continuous("tiny", 1e-300, 2e-300, scale="log"),
        ]
    )
    with np.errstate(all="raise"):
        unit = space.to_unit_cube([[1e-100, 1e-300]])
        points = space.from_unit_cube([[0.5, 1e-30]])
    np.testing.assert_allclose(unit, [[1 / 3, 0]])
    np.testing.assert_array_equal(points, [[1, 1e-300]])


def test_constrained_evaluation_measures_log_columns_in_log_coordinates() -> None:
    space = api.Space.from_parameters(
        (api.Continuous("Re", 1e4, 1e8, scale="log"),)
    )
    report = api.evaluate_points([[1e4], [1e5]], space=space, constraint="Re <= 1e6")
    # Half of the log range satisfies the constraint, and the farthest feasible
    # point (1e6) is one decade, a quarter of the log range, from 1e5.
    assert report.region_fraction == pytest.approx(0.5, abs=1e-3)
    assert report.covering_radius == pytest.approx(0.25, abs=1e-3)
    assert report.n_infeasible == 0
