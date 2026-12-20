"""Tests of the file functions of :mod:`optiseed.api`."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api

SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))


@pytest.mark.parametrize("method", api.list_methods())
def test_design_round_trips_bit_for_bit(tmp_path: Path, method: Any) -> None:
    design = api.sample(7, SPACE, method, seed=0)
    path = tmp_path / "design.json"
    api.save_design(design, path)
    loaded = api.load_design(str(path))
    assert loaded == design
    assert loaded.points.tobytes() == design.points.tobytes()
    assert dict(loaded.versions) == dict(design.versions)


def test_loaded_design_is_immutable(tmp_path: Path) -> None:
    path = tmp_path / "design.json"
    api.save_design(api.sample(3, SPACE, "lhs", seed=1), path)
    loaded = api.load_design(path)
    with pytest.raises(TypeError):
        loaded.versions["numpy"] = "0"  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        loaded.points[0, 0] = 0.0


def test_saved_design_matches_documented_layout(tmp_path: Path) -> None:
    design = api.sample(2, SPACE, "lhs", seed=42)
    path = tmp_path / "design.json"
    api.save_design(design, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "schema_version": 2,
        "versions": dict(design.versions),
        "method": "lhs",
        "config": {"optimization": "random-cd", "scramble": True},
        "seed": 42,
        "rng": "PCG64",
        "space": {
            "parameters": [
                {"kind": "continuous", "name": "width", "lower": -5.0, "upper": 5.0},
                {
                    "kind": "continuous",
                    "name": "height",
                    "lower": 100.0,
                    "upper": 200.0,
                },
            ],
        },
        "points": design.points.tolist(),
        "n_existing": 0,
    }


@pytest.mark.parametrize("method", api.list_methods())
def test_points_round_trip_bit_for_bit(tmp_path: Path, method: Any) -> None:
    design = api.sample(7, SPACE, method, seed=5)
    path = tmp_path / "points.csv"
    api.save_points(design.points, path, space=SPACE)
    loaded = api.load_points(path, space=SPACE)
    assert loaded.dtype == np.float64
    assert np.array_equal(loaded, design.points)
    assert loaded.tobytes() == design.points.tobytes()


def test_loaded_points_evaluate_like_the_design(tmp_path: Path) -> None:
    design = api.sample(6, SPACE, "maxpro", seed=2)
    path = tmp_path / "points.csv"
    api.save_points(design.points, path, space=SPACE)
    points = api.load_points(path, space=SPACE)
    assert api.evaluate_points(points, space=SPACE) == api.evaluate(design)


def test_invalid_files_raise_value_error(tmp_path: Path) -> None:
    design_path = tmp_path / "design.json"
    design_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        api.load_design(design_path)
    points_path = tmp_path / "points.csv"
    points_path.write_text("x0,x1\n0,150\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        api.load_points(points_path, space=SPACE)


def test_missing_files_raise_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        api.load_design(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        api.load_points(tmp_path / "missing.csv", space=SPACE)


def test_space_round_trips_through_api(tmp_path: Path) -> None:
    path = tmp_path / "space.json"
    api.save_space(SPACE, str(path))
    assert api.load_space(str(path)) == SPACE
    assert api.load_space(path) == SPACE


def test_saved_space_reproduces_a_saved_design(tmp_path: Path) -> None:
    space_path = tmp_path / "space.json"
    api.save_space(SPACE, space_path)
    out = tmp_path / "design.json"
    api.save_design(api.sample(4, api.load_space(space_path), "sobol", seed=0), out)
    assert api.load_design(out) == api.sample(4, SPACE, "sobol", seed=0)


def test_invalid_space_file_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "space.json"
    path.write_text('{"bounds": [[0, 1]], "names": ["a", "b"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="expected 1 names"):
        api.load_space(path)
    with pytest.raises(FileNotFoundError):
        api.load_space(tmp_path / "missing.json")
