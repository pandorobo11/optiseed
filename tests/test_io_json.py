"""Tests of :mod:`optiseed.io.json_io`."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed.core.config import LHSConfig
from optiseed.core.design import Design
from optiseed.core.space import Space
from optiseed.io.json_io import read_design, write_design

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
        (_set_nested("space", "extra", 1), "invalid space keys"),
    ],
)
def test_invalid_designs_are_rejected(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    data = _design().to_dict()
    mutate(data)
    path = _write(tmp_path, data)
    with pytest.raises(ValueError, match=message) as info:
        read_design(path)
    assert "invalid design in" in str(info.value)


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


def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_design(tmp_path / "missing.json")
