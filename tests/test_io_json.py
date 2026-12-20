"""Tests of :mod:`optiseed.io.json_io`."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.core.config import LHSConfig
from optiseed.core.design import Design
from optiseed.core.space import Space
from optiseed.io.json_io import read_design, read_space, write_design, write_space

VERSIONS = {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"}


def _design() -> Design:
    return Design(
        # Values whose shortest repr has 17 significant digits.
        points=np.array([[0.1 + 0.2, -3.0000000000000004], [1 / 3, 2 / 3]]),
        space=Space(np.array([[0.0, 1.0], [-5.0, 5.0]])),
        method="lhs",
        config=LHSConfig(),
        seed=2**63 - 1,
        versions=VERSIONS,
    )


def _version_1_data() -> dict[str, Any]:
    design = _design()
    return {
        **design.to_dict(),
        "schema_version": 1,
        "space": {
            "bounds": design.space.bounds.tolist(),
            "names": list(design.space.names),
        },
    }


def _write(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "design.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_round_trip_is_bit_exact(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "design.json"
    write_design(design, path)
    loaded = read_design(path)
    assert loaded == design
    assert loaded.points.tobytes() == design.points.tobytes()
    assert loaded.seed == 2**63 - 1
    assert path.read_text(encoding="utf-8").endswith("}\n")


def test_version_1_file_is_read_and_saved_as_version_2(tmp_path: Path) -> None:
    path = _write(tmp_path, _version_1_data())
    loaded = read_design(path)
    assert loaded == _design()
    assert loaded.points.tobytes() == _design().points.tobytes()
    write_design(loaded, path)
    assert json.loads(path.read_text(encoding="utf-8")) == _design().to_dict()


@pytest.mark.parametrize("n_existing", [0, 5])
def test_maxpro_design_json_resolves_null_swap_budget(
    tmp_path: Path, n_existing: int
) -> None:
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    config = api.MaxProConfig(continuous=False)
    if n_existing:
        existing = api.sample(n_existing, space, "lhs", seed=0).points
        original = api.augment(existing, 34, space, "maxpro", config=config, seed=1)
    else:
        original = api.sample(34, space, "maxpro", config=config, seed=1)

    data = original.to_dict()
    data["config"]["swap_iterations"] = None
    path = _write(tmp_path, data)
    loaded = api.load_design(path)
    assert loaded.config == api.MaxProConfig(swap_iterations=1020, continuous=False)
    assert loaded == original

    api.save_design(loaded, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["config"]["swap_iterations"] == 1020
    assert saved == original.to_dict()


def test_write_rejects_non_design(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected a Design"):
        write_design({"points": []}, tmp_path / "x.json")  # type: ignore[arg-type]


def _set(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(data: dict[str, Any]) -> None:
        data[key] = value

    return mutate


def _delete(key: str) -> Callable[[dict[str, Any]], None]:
    def mutate(data: dict[str, Any]) -> None:
        del data[key]

    return mutate


def _set_nested(outer: str, key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(data: dict[str, Any]) -> None:
        data[outer][key] = value

    return mutate


def _drop_version(data: dict[str, Any]) -> None:
    del data["versions"]["scipy"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set("schema_version", 2), "invalid space keys"),
        (_set("schema_version", 3), "unsupported schema_version 3"),
        (_set("schema_version", "1"), "unsupported schema_version"),
        (_set("extra", 1), "unknown \\['extra'\\]"),
        (_delete("seed"), "missing \\['seed'\\]"),
        (_delete("points"), "missing \\['points'\\]"),
        (_delete("n_existing"), "missing \\['n_existing'\\]"),
        (_set("n_existing", -1), "non-negative"),
        (_set("rng", "MT19937"), "expected rng 'PCG64'"),
        (_drop_version, "versions to include \\['scipy'\\]"),
        (_set("seed", -1), "0 <= seed < 2\\*\\*63"),
        (_set("seed", 2**63), "0 <= seed < 2\\*\\*63"),
        (_set("seed", 1.0), "seed to be an integer"),
        (_set("method", "random"), "unknown method"),
        (_set("config", {"scramble": True}), "expected config keys"),
        (_set("config", {"candidate_ratio": 10}), "expected config keys"),
        (_set("config", {"optimization": "x", "scramble": True}), "optimization"),
        (_set("points", [[0.5, 0.0, 1.0]]), "shape"),
        (_set("points", [0.5, 0.0]), "shape"),
        (_set("points", [[0.5], [0.5, 0.0]]), "rectangular"),
        (_set("points", [[0.5, 6.0]]), "within bounds"),
        (_set("points", [[0.5, "1"]]), "only numbers"),
        (_set_nested("space", "bounds", [[1.0, 0.0]]), "lower < upper"),
        (_set_nested("space", "names", ["a"]), "expected 2 names"),
        (_set_nested("space", "names", ["a", "=x"]), "got '=x'"),
        (_set_nested("space", "extra", 1), "invalid space keys"),
    ],
)
def test_invalid_designs_are_rejected(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    data = _version_1_data()
    mutate(data)
    path = _write(tmp_path, data)
    with pytest.raises(ValueError, match=message) as info:
        read_design(path)
    assert "invalid design in" in str(info.value)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set("points", [[0.5]]), "expected 2 columns"),
        (_set("points", [[0.5, True]]), "expected a real number for 'x1'"),
        (_set("points", [[0.5, "0"]]), "expected a real number for 'x1'"),
        (_set("points", [[0.5, 5.5]]), "bounds"),
        (_set_nested("space", "parameters", {}), "expected a list of parameters"),
        (_set_nested("space", "bounds", [[0.0, 1.0]]), "invalid space keys"),
    ],
)
def test_invalid_continuous_version_2_designs_are_rejected(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    data = _design().to_dict()
    mutate(data)
    with pytest.raises(ValueError, match=message):
        read_design(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "invalid JSON"),
        ("{", "invalid JSON"),
        ('{"seed": 1, "seed": 2}', "duplicate key 'seed'"),
        ('{"points": [[NaN, 0.0]]}', "non-finite number NaN"),
        ('{"points": [[Infinity, 0.0]]}', "non-finite number Infinity"),
        ("[1, 2]", "expected a mapping for a design"),
    ],
)
def test_malformed_json_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "design.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_design(path)


def _too_deep(*args: object, **kwargs: object) -> object:
    raise RecursionError("maximum recursion depth exceeded")


def test_json_nesting_too_deep_is_invalid_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Whether a given nesting depth exhausts the recursion limit depends on
    # the Python version, so the RecursionError is simulated.
    path = tmp_path / "design.json"
    path.write_text("[[]]", encoding="utf-8")
    monkeypatch.setattr(json, "loads", _too_deep)
    with pytest.raises(ValueError, match=r"invalid JSON in .*nesting too deep"):
        read_design(path)


def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_design(tmp_path / "missing.json")


# --- space files -------------------------------------------------------------


def test_space_round_trips_exactly(tmp_path: Path) -> None:
    space = Space(np.array([[0.1 + 0.2, 1.0], [-5.0, 1 / 3]]), ("width", "x:y"))
    path = tmp_path / "space.json"
    write_space(space, path)
    assert read_space(path) == space
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "schema_version": 2,
        "parameters": [
            {"kind": "continuous", "name": "width", "lower": 0.1 + 0.2, "upper": 1.0},
            {"kind": "continuous", "name": "x:y", "lower": -5.0, "upper": 1 / 3},
        ],
    }


def test_space_file_matches_design_space_entry(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "space.json"
    write_space(design.space, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"schema_version": 2, **design.to_dict()["space"]}


def test_bounds_space_file_is_saved_as_version_2(tmp_path: Path) -> None:
    path = tmp_path / "space.json"
    path.write_text('{"bounds": [[0, 1]], "names": ["a"]}', encoding="utf-8")
    space = read_space(path)
    assert space == Space(np.array([[0.0, 1.0]]), ("a",))
    write_space(space, path)
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 2
    assert read_space(path) == space


def test_space_names_are_optional(tmp_path: Path) -> None:
    path = tmp_path / "space.json"
    path.write_text('{"bounds": [[0, 1], [2, 3]]}', encoding="utf-8")
    assert read_space(path) == Space(np.array([[0.0, 1.0], [2.0, 3.0]]))


def test_write_space_rejects_non_space(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected a Space, got list"):
        write_space([[0.0, 1.0]], tmp_path / "space.json")  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "invalid JSON in '.*space.json'"),
        ('{"bounds": [[0, 1]], "bounds": [[0, 2]]}', "duplicate key 'bounds'"),
        ('{"bounds": [[0, Infinity]]}', "non-finite number Infinity"),
        ("[[0, 1]]", "to hold a JSON object, got list"),
        ('{"names": ["a"]}', "to have key 'bounds' and optionally 'names'"),
        ('{"bounds": [[0, 1]], "points": []}', r"got keys \['bounds', 'points'\]"),
        ('{"bounds": [[0, 1]], "names": "a"}', "'names' .* to be a list, got str"),
        ('{"bounds": [[1, 0]]}', "invalid space in .*lower < upper"),
        ('{"bounds": [[0, 1], [0, 1]], "names": ["a", "a"]}', "unique names"),
        ('{"bounds": [[0, 1]], "names": ["@x"]}', "got '@x'"),
    ],
)
def test_invalid_space_files_are_rejected(
    tmp_path: Path, text: str, message: str
) -> None:
    path = tmp_path / "space.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_space(path)


@pytest.mark.parametrize("reader", [read_design, read_space])
def test_non_utf8_file_is_rejected_with_path(tmp_path: Path, reader: Any) -> None:
    path = tmp_path / "file.json"
    path.write_bytes(b'{"bounds": [[0, 1]], "names": ["\xff"]}')
    with pytest.raises(ValueError, match=r"expected UTF-8 text in '.*file\.json', got"):
        reader(path)


def test_missing_space_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_space(tmp_path / "missing.json")


@pytest.mark.parametrize(
    "write",
    [
        lambda path: write_design(_design(), path),
        lambda path: write_space(Space(np.array([[0.0, 1.0]])), path),
    ],
    ids=["design", "space"],
)
def test_writers_use_unix_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path], None]
) -> None:
    # Text mode would write the platform's line ending (CRLF on Windows)
    # unless newline="\n" is given; record the argument to check it anywhere.
    newlines: list[object] = []
    real_open = open

    def recording_open(*args: Any, **kwargs: Any) -> Any:
        newlines.append(kwargs.get("newline"))
        return real_open(*args, **kwargs)

    monkeypatch.setattr("builtins.open", recording_open)
    path = tmp_path / "file.json"
    write(path)
    assert newlines == ["\n"]
    assert b"\r" not in path.read_bytes()
