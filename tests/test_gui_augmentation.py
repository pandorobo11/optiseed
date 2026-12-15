"""Tests of the Augment tab's helpers in :mod:`optiseed.gui.augmentation`."""

import math
import re
from typing import cast

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import augmentation, charts, state

SPACE = api.Space(np.array([[0.0, 1.0], [10.0, 20.0]]), ("a", "b"))


def test_point_columns_and_rows() -> None:
    assert augmentation.point_columns(2) == ["d0", "d1"]
    assert augmentation.point_rows([[1, 2], [3, 4]], 2) == {
        "d0": [1.0, 3.0],
        "d1": [2.0, 4.0],
    }
    assert augmentation.point_rows([], 3) == {"d0": [None], "d1": [None], "d2": [None]}
    with pytest.raises(ValueError):
        augmentation.point_rows([[1.0, 2.0, 3.0]], 2)


@pytest.mark.parametrize(
    ("points", "shape"),
    [
        ([[1, 2, 3, 4]], "(1, 4)"),
        ([1, 2], "(2,)"),
        (np.zeros((1, 2, 2)), "(1, 2, 2)"),
        (np.zeros((2, 0)), "(2, 0)"),
        (np.zeros((0, 4)), "(0, 4)"),
    ],
)
def test_point_rows_rejects_other_shapes(points: object, shape: str) -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(f"expected points of shape (n_points, 2), got {shape}"),
    ):
        augmentation.point_rows(points, 2)  # type: ignore[arg-type]


def test_rows_are_empty() -> None:
    assert augmentation.rows_are_empty({"d0": [None, ""], "d1": [float("nan"), None]})
    assert not augmentation.rows_are_empty({"d0": [None, 0.0]})
    assert augmentation.rows_are_empty({})


def test_editor_cells_converts_numbers_and_clears_other_cells() -> None:
    rows: dict[str, list[object]] = {
        "d0": [1, np.int64(2), np.float32(0.5), "0.25", float("inf")],
        "d1": [None, True, np.bool_(False), " ", "x"],
    }
    converted, problems = augmentation.editor_cells(rows, SPACE.names)
    assert converted == {
        "d0": [1.0, 2.0, 0.5, 0.25, float("inf")],
        "d1": [None, None, None, None, None],
    }
    assert all(type(cell) is float for cell in converted["d0"])
    assert problems == [
        "row 2: expected a number for b, got True; the cell was cleared",
        "row 3: expected a number for b, got False; the cell was cleared",
        "row 5: expected a number for b, got 'x'; the cell was cleared",
    ]
    assert rows["d0"][0] == 1 and type(rows["d0"][0]) is int
    nan_rows, nan_problems = augmentation.editor_cells(
        {"d0": [float("nan")], "d1": [object()]}, SPACE.names
    )
    assert math.isnan(cast(float, nan_rows["d0"][0])) and nan_rows["d1"] == [None]
    assert len(nan_problems) == 1 and nan_problems[0].startswith("row 1: ")


def test_parse_point_rows_skips_blank_rows_and_reads_strings() -> None:
    rows = {"d0": [None, 0.5, "0.25", None], "d1": [None, 15, "12", float("nan")]}
    points = augmentation.parse_point_rows(rows, SPACE.names)
    assert points.dtype == np.float64
    assert points.tolist() == [[0.5, 15.0], [0.25, 12.0]]


def test_parse_point_rows_without_rows_or_columns() -> None:
    assert augmentation.parse_point_rows({}, SPACE.names).shape == (0, 2)
    # A missing column counts as empty.
    with pytest.raises(ValueError, match="row 1: expected a finite number for b"):
        augmentation.parse_point_rows({"d0": [0.5]}, SPACE.names)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ({"d0": [0.5, 0.1], "d1": [1.0]}, "equal length"),
        ({"d0": [0.5], "d1": [None]}, "row 1: .* for b, got an empty cell"),
        ({"d0": [None, "x"], "d1": [None, 1.0]}, "row 2: .* for a, got 'x'"),
        ({"d0": [float("inf")], "d1": [1.0]}, "row 1: .* for a, got inf"),
        ({"d0": [True], "d1": [1.0]}, "got True"),
    ],
)
def test_parse_point_rows_errors(rows: dict[str, list[object]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        augmentation.parse_point_rows(rows, SPACE.names)


def test_read_points_csv() -> None:
    points = augmentation.read_points_file("p.CSV", b"a,b\n0.5,12\n1,20\n", SPACE)
    assert points.tolist() == [[0.5, 12.0], [1.0, 20.0]]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"x,b\n0.5,12\n", r"in 'mine.csv': line 1: expected header"),
        (b"a,b\nnan,12\n", "line 2, column 'a': expected a finite number"),
        (b"a,b\n2,12\n", "within"),
        (b"a,b\n", "at least one data row"),
    ],
)
def test_read_points_csv_errors_name_the_file(data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message) as info:
        augmentation.read_points_file("mine.csv", data, SPACE)
    assert "'mine.csv'" in str(info.value)
    assert "upload" not in str(info.value)


def test_read_design_json() -> None:
    design = api.augment([[0.5, 15.0]], 2, SPACE, "gfp", seed=0)
    points = augmentation.read_points_file("d.json", state.design_json(design), SPACE)
    assert np.array_equal(points, design.points)
    assert points is not design.points


def test_read_design_json_with_other_space() -> None:
    other = api.Space(np.array([[0.0, 1.0], [10.0, 20.0]]), ("a", "c"))
    design = api.sample(2, other, "sobol", seed=0)
    with pytest.raises(augmentation.SpaceMismatchError) as info:
        augmentation.read_points_file("d.JSON", state.design_json(design), SPACE)
    assert info.value.space == other
    assert "'d.JSON'" in str(info.value)
    # The page adds its guidance on resolving the mismatch.
    assert "load the design's space into the bounds table" not in str(info.value)


def test_read_invalid_design_json_names_the_file() -> None:
    with pytest.raises(ValueError, match=r"'bad\.json'") as info:
        augmentation.read_points_file("bad.json", b"{", SPACE)
    assert not isinstance(info.value, augmentation.SpaceMismatchError)


def _request(**changes: object) -> augmentation.AugmentRequest:
    values: dict[str, object] = {
        "existing": [[0.5, 15.0]],
        "n_new": 3,
        "space": SPACE,
        "method": "gfp",
        "config_values": {"candidate_ratio": 4},
        "seed_text": "3",
    }
    values.update(changes)
    return augmentation.build_augment_request(**values)  # type: ignore[arg-type]


def test_build_request_and_run_match_api() -> None:
    request = _request()
    assert request.existing.flags.writeable is False
    assert request.config == api.GFPConfig(candidate_ratio=4)
    result = augmentation.run_augment(request)
    expected = api.augment(
        [[0.5, 15.0]], 3, SPACE, "gfp", config=api.GFPConfig(candidate_ratio=4), seed=3
    )
    assert result.design == expected
    assert result.report == api.evaluate(expected)


def test_requests_compare_existing_points_bitwise() -> None:
    assert _request(existing=[[0.0, 15.0]]) == _request(existing=[[0.0, 15.0]])
    # -0.0 is written differently from 0.0, so the result must be recomputed.
    assert _request(existing=[[-0.0, 15.0]]) != _request(existing=[[0.0, 15.0]])
    assert _request(existing=[[0.5, 15.0]]) != _request(
        existing=[[0.5, 15.0], [0.5, 15.0]]
    )


def test_request_keeps_a_copy_of_the_points() -> None:
    existing = np.array([[0.5, 15.0]])
    request = _request(existing=existing)
    existing[0, 0] = 0.0
    assert request.existing.tolist() == [[0.5, 15.0]]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"existing": np.empty((0, 2))}, "at least one existing point"),
        ({"existing": [[0.5]]}, r"shape \(n_existing, 2\), got \(1, 1\)"),
        ({"existing": [0.5, 15.0]}, r"got \(2,\)"),
        ({"n_new": 0}, ">= 1, got 0"),
        ({"n_new": True}, "an int, got True"),
        ({"n_new": 2.0}, "an int, got 2.0"),
        ({"method": "sobol"}, "to augment existing points, got 'sobol'"),
        ({"method": "lhs"}, "got 'lhs'"),
        ({"seed_text": "x"}, "decimal integer"),
        ({"config_values": {"candidate_ratio": 0}}, "candidate_ratio"),
        ({"space": "not a space"}, "expected a Space, got str"),
    ],
)
def test_build_request_errors(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _request(**changes)


def test_requests_compare_by_value() -> None:
    request = _request()
    assert request == _request(existing=np.array([[0.5, 15.0]]))
    assert request != _request(existing=[[0.5, 16.0]])
    assert request != _request(n_new=4)
    assert request != _request(method="maxpro", config_values={})
    assert request != _request(config_values={"candidate_ratio": 5})
    assert request != _request(seed_text="")
    assert request != _request(space=api.Space(SPACE.bounds, ("a", "c")))
    assert request.__eq__("other") is NotImplemented
    with pytest.raises(TypeError):
        hash(request)


def test_is_current() -> None:
    request = _request(seed_text="")
    assert augmentation.is_current(request, _request(seed_text=" "))
    assert not augmentation.is_current(request, _request(seed_text="1"))
    assert not augmentation.is_current(None, request)
    assert not augmentation.is_current(request, None)


def test_out_of_bounds_points_fail_on_run() -> None:
    request = _request(existing=[[2.0, 15.0]])
    with pytest.raises(ValueError, match="bounds"):
        augmentation.run_augment(request)


def test_role_points_table() -> None:
    design = api.augment([[0.5, 15.0]], 2, SPACE, "gfp", seed=0)
    table = augmentation.role_points_table(design)
    assert list(table) == ["role", "a", "b"]
    assert table["role"] == charts.design_roles(design)
    assert table["a"] == design.points[:, 0].tolist()

    named = api.Space(SPACE.bounds, ("role", "role_"))
    design = api.augment([[0.5, 15.0]], 1, named, "gfp", seed=0)
    assert list(augmentation.role_points_table(design)) == ["role__", "role", "role_"]
