"""Unit tests of the GUI widget-value conversion (``optiseed.gui.state``)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import state

# --- seed -------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_blank_seed_is_none(text: str) -> None:
    assert state.parse_seed(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", 0),
        (" 42 ", 42),
        ("007", 7),
        (str(2**53 + 1), 2**53 + 1),
        (str(2**63 - 1), 2**63 - 1),
    ],
)
def test_seed_is_parsed_exactly(text: str, expected: int) -> None:
    seed = state.parse_seed(text)
    assert seed == expected
    assert type(seed) is int


@pytest.mark.parametrize(
    "text", ["-1", "+1", "1.0", "1e3", "1_000", "0x10", "abc", "1 2", "١٢"]
)
def test_invalid_seed_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="decimal integer"):
        state.parse_seed(text)


def test_seed_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="below 2\\*\\*63"):
        state.parse_seed(str(2**63))


# --- space ------------------------------------------------------------------


def test_default_rows_are_a_valid_continuous_space() -> None:
    rows = state.uniform_rows(state.DEFAULT_N_DIM, 0.0, 1.0)
    space = state.parse_bounds_rows(rows)
    assert space == api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))


@pytest.mark.parametrize(
    "space",
    [
        api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height")),
        api.Space.from_parameters(
            (
                api.Continuous("x", 0.0, 1.0),
                api.Integer("n", 1, 4),
                api.Discrete("d", (0.0, 1.0, 3.0)),
                api.Categorical("c", ("low", "high")),
                api.Boolean("on"),
            )
        ),
    ],
    ids=["continuous", "mixed"],
)
def test_space_json_matches_save_space_and_round_trips(
    tmp_path: Path, space: api.Space
) -> None:
    path = tmp_path / "space.json"
    api.save_space(space, path)
    data = state.space_json(space)
    assert data == path.read_bytes()
    assert state.space_from_file("space.json", data) == space
    # The table that the upload fills parses back into the same space.
    rows = state.editor_rows(state.space_rows(space))
    assert state.parse_bounds_rows(rows) == space


@pytest.mark.parametrize(
    "space",
    [
        api.Space(np.array([[0.0, 1.0]]), ("a",)),
        api.Space.from_parameters((api.Boolean("on"),)),
    ],
)
def test_space_json_uses_version_2_for_every_space(space: api.Space) -> None:
    content = json.loads(state.space_json(space))
    assert content["schema_version"] == 2 and len(content["parameters"]) == 1


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (
            ["0", "1.5", "-2", "+3e2", ".5", "7.", " 4 ", "1E-3"],
            [1, 2, 3, 4, 5, 6, 7, 8],
        ),
        (["name", "Name", " NAME "], [1, 2, 3]),
        (["width", "x0", "x1", "1st", "2d", "a1", "inf", "nan", "Infinity"], []),
        (["\uff11", "\u22121", "1_000", "0x10", "1,5", "e3", "1e", "names", ""], []),
        ([None, 1.0, float("nan"), "w", "3"], [5]),
    ],
)
def test_misaligned_rows_flags_numeric_and_header_names(
    names: list[object], expected: list[int]
) -> None:
    assert state.misaligned_rows({"name": names}) == expected


def test_misaligned_rows_without_name_column_is_empty() -> None:
    assert state.misaligned_rows({"lower": [0.0]}) == []


# --- method and config ------------------------------------------------------


def test_parse_method_accepts_every_method() -> None:
    for method in api.list_methods():
        assert state.parse_method(method) == method


def test_parse_method_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown method 'halton'"):
        state.parse_method("halton")


@pytest.mark.parametrize("method", api.list_methods())
def test_config_field_defaults_build_default_config(method: Any) -> None:
    fields = state.config_fields(method)
    values = {field.name: field.default for field in fields}
    assert state.build_config(method, values) == api.make_config(method)
    assert state.build_config(method, {}) == api.make_config(method)


def test_config_field_kinds() -> None:
    kinds = {
        method: [(field.name, field.kind) for field in state.config_fields(method)]
        for method in api.list_methods()
    }
    assert kinds == {
        "sobol": [("scramble", "bool")],
        "lhs": [("optimization", "choice"), ("scramble", "bool")],
        "gfp": [("candidate_ratio", "int")],
        "best-candidate": [("candidates_per_point", "int")],
        "maxpro": [
            ("swap_iterations", "optional_int"),
            ("continuous", "bool"),
            ("max_iterations", "int"),
        ],
    }


def test_config_field_help_covers_every_field() -> None:
    for method in api.list_methods():
        for field in state.config_fields(method):
            assert field.help.strip()
            assert (method, field.name) in state.CONFIG_FIELD_HELP


def test_choice_field_labels_round_trip() -> None:
    field = state.config_fields("lhs")[0]
    assert field.choices == ("random-cd", None)
    assert field.default_label == "random-cd"
    for choice, label in zip(field.choices, field.labels, strict=True):
        assert field.choice_from_label(label) == choice
    with pytest.raises(ValueError, match="unknown choice 'maximin'"):
        field.choice_from_label("maximin")


def test_config_fields_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        state.config_fields("halton")


@pytest.mark.parametrize(
    ("method", "values", "message"),
    [
        ("gfp", {"candidate_ratio": 0}, "candidate_ratio"),
        ("gfp", {"candidate_ratio": True}, "candidate_ratio"),
        ("maxpro", {"continuous": 1}, "continuous"),
        ("sobol", {"candidate_ratio": 3}, "candidate_ratio"),
        ("lhs", {"optimization": "maximin"}, "optimization"),
    ],
)
def test_invalid_config_values_are_rejected(
    method: str, values: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        state.build_config(method, values)


def test_literal_choices_supports_plain_literal_and_rejects_others() -> None:
    from typing import Literal

    assert state._literal_choices(Literal["a", "b"]) == ("a", "b")
    with pytest.raises(RuntimeError, match="unsupported config field type"):
        state._literal_choices(float)


# --- request ----------------------------------------------------------------


def test_build_request_matches_api_sample() -> None:
    request = state.build_request(
        n_samples=5,
        space=api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("a", "b")),
        method="best-candidate",
        config_values={"candidates_per_point": 3},
        seed_text=str(2**63 - 1),
    )
    space = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("a", "b"))
    assert request == state.SampleRequest(
        n_samples=5,
        space=space,
        method="best-candidate",
        config=api.BestCandidateConfig(candidates_per_point=3),
        seed=2**63 - 1,
    )
    expected = api.sample(
        5, space, "best-candidate", config=request.config, seed=2**63 - 1
    )
    assert np.array_equal(request.run().points, expected.points)


def test_build_request_with_blank_seed_has_none() -> None:
    request = state.build_request(
        n_samples=state.DEFAULT_N_SAMPLES,
        space=state.parse_bounds_rows(state.uniform_rows(2, 0.0, 1.0)),
        method="sobol",
        config_values={},
        seed_text="",
    )
    assert request.seed is None
    design = request.run()
    assert 0 <= design.seed < 2**63
    assert design.n_samples == state.DEFAULT_N_SAMPLES


@pytest.mark.parametrize("n_samples", [0, -1, True, 2.0, "3"])
def test_build_request_rejects_invalid_n_samples(n_samples: Any) -> None:
    with pytest.raises(ValueError, match="number of points"):
        state.build_request(
            n_samples=n_samples,
            space=api.Space(np.array([[0.0, 1.0]])),
            method="sobol",
            config_values={},
            seed_text="0",
        )


def test_build_request_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        state.build_request(
            n_samples=2,
            space=api.Space(np.array([[0.0, 1.0]])),
            method="halton",
            config_values={},
            seed_text="0",
        )


def test_build_request_rejects_non_space() -> None:
    with pytest.raises(ValueError, match="expected a Space, got str"):
        state.build_request(
            n_samples=2,
            space="0, 1",  # type: ignore[arg-type]
            method="sobol",
            config_values={},
            seed_text="0",
        )


# --- bounds table -----------------------------------------------------------


def test_bounds_table_round_trips_space() -> None:
    space = api.Space(np.array([[0.1 + 0.2, 1.0], [-5.0, 5.0]]), ("a", "x:y"))
    rows = state.space_rows(space)
    assert rows == {
        "name": ["a", "x:y"],
        "kind": ["continuous", "continuous"],
        "lower": [0.1 + 0.2, -5.0],
        "upper": [1.0, 5.0],
        "levels": ["", ""],
    }
    assert state.parse_bounds_rows(rows) == space


def test_bounds_table_skips_empty_rows_and_keeps_names_exactly() -> None:
    rows: dict[str, list[object]] = {
        "name": [None, " width ", "", "angle", "  "],
        "lower": [None, 0, float("nan"), np.float64(-90.0), ""],
        "upper": [None, 10, None, "90", None],
    }
    space = state.parse_bounds_rows(rows)
    assert space == api.Space(
        np.array([[0.0, 10.0], [-90.0, 90.0]]), (" width ", "angle")
    )


def test_names_differing_only_in_whitespace_are_distinct() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]), ("a", " a"))
    assert state.parse_bounds_rows(state.space_rows(space)) == space


def test_bounds_table_without_names_uses_default_names() -> None:
    space = state.parse_bounds_rows({"lower": [0.0, 2.0], "upper": [1.0, 3.0]})
    assert space.names == ("x0", "x1")
    space = state.parse_bounds_rows(
        {"name": [None, None], "lower": [0.0, 2.0], "upper": [1.0, 3.0]}
    )
    assert space.names == ("x0", "x1")


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ({}, "at least one row"),
        ({"name": [None], "lower": [None], "upper": [None]}, "at least one row"),
        ({"lower": [0.0], "upper": [1.0], "step": [1]}, r"unknown columns \['step'\]"),
        ({"lower": [0.0, 1.0], "upper": [1.0]}, "columns of equal length"),
        ({"name": ["a"], "lower": [None], "upper": [1.0]},
         "row 1: expected a finite number for lower, got an empty cell"),
        ({"lower": [0.0, 0.0], "upper": [1.0, float("inf")]},
         "row 2: expected a finite number for upper, got inf"),
        ({"lower": [0.0, "abc"], "upper": [1.0, 2.0]},
         "row 2: expected a finite number for lower, got 'abc'"),
        ({"lower": [True], "upper": [2.0]},
         "row 1: expected a finite number for lower, got True"),
        ({"lower": [0.0, 3.0], "upper": [1.0, 3.0]},
         "row 2: expected lower < upper, got lower=3.0 >= upper=3.0"),
        ({"name": ["a", None, "c"], "lower": [0, 0, 0], "upper": [1, 1, 1]},
         r"name on every row or on none, got no name on row\(s\) 2"),
        ({"name": [3], "lower": [0], "upper": [1]}, "row 1: expected the name to be"),
        ({"name": ["a", "b", None, "a", "b", "c"],
          "lower": [0, 0, None, 0, 0, 0], "upper": [1, 1, None, 1, 1, 1]},
         "expected unique names, got 'a' on rows 1, 4; 'b' on rows 2, 5$"),
    ],
)  # fmt: skip
def test_invalid_bounds_table_is_rejected(
    rows: dict[str, list[Any]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        state.parse_bounds_rows(rows)


class _FakeFrame:
    """Stands in for a DataFrame: only ``to_dict("list")`` is used."""

    def __init__(self, columns: dict[str, list[Any]]) -> None:
        self.columns = columns

    def to_dict(self, orient: str) -> dict[str, list[Any]]:
        assert orient == "list"
        return self.columns


def test_table_rows_accepts_mappings_and_frame_like_objects() -> None:
    columns: dict[str, list[Any]] = {"name": ["a"], "lower": [0.0], "upper": [1.0]}
    assert state.table_rows(columns) == columns
    assert state.table_rows({"lower": (0.0,)}) == {"lower": [0.0]}
    assert state.table_rows(_FakeFrame(columns)) == columns


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([[0.0, 1.0]], "mapping of column name to cells, got list"),
        (_FakeFrame([1]), "mapping of column name to cells, got list"),  # type: ignore[arg-type]
        ({"name": "ab"}, "cells of column 'name' as a sequence, got str"),
        ({"lower": 1.0}, "cells of column 'lower' as a sequence, got float"),
    ],
)  # fmt: skip
def test_table_rows_rejects_other_values(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        state.table_rows(value)


def test_uniform_rows() -> None:
    rows = state.uniform_rows(3, -2, 2)
    assert rows == {
        "name": ["x0", "x1", "x2"],
        "kind": ["continuous"] * 3,
        "lower": [-2.0, -2.0, -2.0],
        "upper": [2.0, 2.0, 2.0],
        "levels": [""] * 3,
    }
    assert state.parse_bounds_rows(rows).n_dim == 3


@pytest.mark.parametrize("n_dim", [0, -1, True, 2.0])
def test_uniform_rows_rejects_invalid_n_dim(n_dim: Any) -> None:
    with pytest.raises(ValueError, match="number of dimensions"):
        state.uniform_rows(n_dim, 0.0, 1.0)


def test_bounds_input_parses_the_table() -> None:
    rows: dict[str, list[object]] = {"name": ["a"], "lower": [0.0], "upper": [1.0]}
    assert state.BoundsInput(rows).to_space() == (
        api.Space(np.array([[0.0, 1.0]]), ("a",))
    )
    with pytest.raises(ValueError, match="at least one row"):
        state.BoundsInput().to_space()


# --- table editor rows ------------------------------------------------------


def test_editor_rows_keep_a_text_name_column() -> None:
    rows: dict[str, list[object]] = {
        "name": ["a", None, float("nan")],
        "lower": [0.0, None, 1.0],
        "upper": [1.0, None, 2.0],
    }
    assert state.editor_rows(rows) == {
        "name": ["a", "", ""],
        "kind": ["continuous"] * 3,
        "lower": [0.0, None, 1.0],
        "upper": [1.0, None, 2.0],
        "levels": [""] * 3,
    }
    assert state.editor_rows({"upper": [1.0]}) == {
        "name": [""],
        "kind": ["continuous"],
        "lower": [None],
        "upper": [1.0],
        "levels": [""],
    }


@pytest.mark.parametrize("rows", [{}, {"name": [], "lower": [], "upper": []}])
def test_editor_rows_of_empty_table_have_one_blank_row(
    rows: dict[str, list[object]],
) -> None:
    assert state.editor_rows(rows) == {
        "name": [""],
        "kind": ["continuous"],
        "lower": [None],
        "upper": [None],
        "levels": [""],
    }


def test_editor_rows_reject_uneven_columns() -> None:
    with pytest.raises(ValueError, match="columns of equal length"):
        state.editor_rows({"name": ["a"], "lower": []})


_BASE: dict[str, list[object]] = {
    "name": ["a", "b", "c"],
    "kind": ["continuous"] * 3,
    "lower": [0.0, 1.0, 2.0],
    "upper": [1.0, 2.0, 3.0],
    "levels": [""] * 3,
}


def test_apply_table_edits_follows_streamlit_order() -> None:
    edits = {
        "edited_rows": {"0": {"upper": 5.0, "_index": 9}, 2: {"name": "z"}},
        "deleted_rows": [1],
        "added_rows": [{"name": "d", "lower": 7.0, "upper": 8.0}, {}],
    }
    assert state.apply_table_edits(_BASE, edits) == {
        "name": ["a", "z", "d", None],
        "kind": ["continuous", "continuous", None, None],
        "lower": [0.0, 2.0, 7.0, None],
        "upper": [5.0, 3.0, 8.0, None],
        "levels": ["", "", None, None],
    }
    assert _BASE["upper"] == [1.0, 2.0, 3.0]  # not modified


@pytest.mark.parametrize("edits", [None, {}])
def test_apply_table_edits_without_edits_returns_rows(edits: object) -> None:
    assert state.apply_table_edits(_BASE, edits) == _BASE


def test_apply_table_edits_deleting_every_row_leaves_empty_table() -> None:
    table = state.apply_table_edits(_BASE, {"deleted_rows": [0, 1, 2]})
    assert table == {name: [] for name in state.BOUNDS_COLUMNS}
    assert state.editor_rows(table) == state.editor_rows({})


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ([], "table edits as a mapping, got list"),
        ({"edited_rows": [1]}, "'edited_rows' as a mapping, got list"),
        ({"edited_rows": {3: {}}}, r"row position in \[0, 3\), got 3"),
        ({"edited_rows": {"x": {}}}, "row position in .*, got 'x'"),
        ({"edited_rows": {0: None}}, "edits of row 1 as a mapping, got NoneType"),
        ({"deleted_rows": "0"}, "'deleted_rows' as a list, got str"),
        ({"deleted_rows": [True]}, "row position in .*, got True"),
        ({"deleted_rows": [None]}, "row position in .*, got None"),
        ({"added_rows": {"name": "a"}}, "'added_rows' as a list, got dict"),
        ({"added_rows": [1]}, "every added row as a mapping, got int"),
    ],
)
def test_apply_table_edits_rejects_malformed_edits(edits: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        state.apply_table_edits(_BASE, edits)


# --- uploaded files ---------------------------------------------------------


def test_space_file_is_loaded(tmp_path: Path) -> None:
    space = api.Space(np.array([[0.0, 1.0], [-5.0, 5.0]]), ("a", "b"))
    path = tmp_path / "space.json"
    api.save_space(space, path)
    assert state.space_from_file("space.json", path.read_bytes()) == space
    unnamed = b'{"bounds": [[0, 1]]}'
    assert state.space_from_file("s.json", unnamed).names == ("x0",)


def test_uploaded_names_are_kept_exactly() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]), (" x ", "x"))
    data = state.design_json(api.sample(2, space, "sobol", seed=0))
    loaded = state.space_from_file("design.json", data)
    assert loaded == space
    rows = state.editor_rows(state.space_rows(loaded))
    assert state.parse_bounds_rows(rows) == space


def test_design_file_space_is_loaded() -> None:
    design = _design()
    assert state.space_from_file("design.json", state.design_json(design)) == (
        design.space
    )


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"{", "invalid JSON in 'mine.json'"),
        (b"\xff\xfe", "expected UTF-8 text in 'mine.json', got 'utf-8' codec"),
        (
            b'{"bounds": [[0, 1]], "names": ["\\ud800"]}',
            r"invalid space in 'mine.json'.*encodable as UTF-8, got '\\ud800'",
        ),
        (
            b'{"bounds": [[0, 1], [0, 1]], "names": ["a", " "]}',
            r"names with visible characters in 'mine.json'.*dimension\(s\) 1$",
        ),
        (b'{"bounds": [[1, 0]]}', "invalid space in 'mine.json'.*lower < upper"),
        (b'{"bounds": [[0, 1]], "points": []}', "to have key 'bounds'"),
        (b'{"schema_version": 1}', "invalid design in 'mine.json'"),
    ],
)
def test_invalid_uploaded_file_is_rejected(data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message) as info:
        state.space_from_file("mine.json", data)
    assert "optiseed-gui-" not in str(info.value)


# --- display and downloads --------------------------------------------------


def _design() -> api.Design:
    space = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("a", "b"))
    return api.sample(4, space, "lhs", seed=11)


def test_points_table_columns() -> None:
    design = _design()
    table = state.points_table(design)
    assert list(table) == ["a", "b"]
    assert np.array_equal(np.column_stack([table["a"], table["b"]]), design.points)


def test_report_table_lists_every_metric() -> None:
    report = api.evaluate(_design())
    table = state.report_table(report)
    # Region descriptors are not metrics and never appear.
    assert table["metric"] == [
        "n_samples",
        "n_dim",
        "centered_discrepancy",
        "min_distance",
        "covering_radius",
        "projection_2d_min_distance",
        "maxpro_criterion",
        "numeric_min_distance",
    ]
    assert table["value"][0] == "4"
    assert table["value"][3] == repr(report.min_distance)
    hidden = state.hidden_metrics(_design().space)
    assert hidden == ("numeric_min_distance",)
    assert state.report_table(report, hidden=hidden)["metric"] == table["metric"][:-1]
    constrained = api.evaluate(_design(), constraint="a >= -5")
    assert constrained.n_infeasible == 0
    assert (
        state.report_table(constrained, hidden=hidden)["metric"]
        == (table["metric"][:-1])
    )


def test_report_table_shows_undefined_metrics_as_none() -> None:
    report = api.evaluate_points([[0.5]], space=api.Space(np.array([[0.0, 1.0]])))
    values = state.report_table(report)["value"]
    assert values[3] == "None"
    assert values[4] == repr(report.covering_radius)
    assert values[5:] == ["None", "None", "None"]


def test_design_json_matches_save_design(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "design.json"
    api.save_design(design, path)
    data = state.design_json(design)
    assert data == path.read_bytes()
    restored = tmp_path / "restored.json"
    restored.write_bytes(data)
    assert api.load_design(restored) == design


def test_points_csv_matches_save_points(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "points.csv"
    api.save_points(design.points, path, space=design.space)
    data = state.points_csv(design)
    assert data == path.read_bytes()
    restored = tmp_path / "restored.csv"
    restored.write_bytes(data)
    assert np.array_equal(api.load_points(restored, space=design.space), design.points)


def test_editor_rows_give_numeric_bounds_as_float() -> None:
    rows: dict[str, list[object]] = {
        "name": ["a", "b"],
        "lower": [0, None],
        "upper": [2, 3.5],
    }
    table = state.editor_rows(rows)
    assert table == {
        "name": ["a", "b"],
        "kind": ["continuous"] * 2,
        "lower": [0.0, None],
        "upper": [2.0, 3.5],
        "levels": [""] * 2,
    }
    assert all(type(cell) is float for cell in (*table["upper"], table["lower"][0]))


def test_space_from_file_reports_json_nested_too_deep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Whether a given nesting depth exhausts the recursion limit depends on
    # the Python version, so the RecursionError is simulated.
    def too_deep(*args: object, **kwargs: object) -> object:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "loads", too_deep)
    with pytest.raises(ValueError, match=r"^invalid JSON in 'deep\.json': ") as info:
        state.space_from_file("deep.json", b"[[]]")
    assert "nesting too deep" in str(info.value)


def test_points_csv_from_start_writes_new_points_only(tmp_path: Path) -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.augment([[0.5, 1.0], [0.1, 0.2]], 3, space, "gfp", seed=0)
    path = tmp_path / "new.csv"
    api.save_points(design.points[2:], path, space=space)
    assert state.points_csv(design, start=design.n_existing) == path.read_bytes()
    for start in (-1, design.n_samples, True):
        with pytest.raises(ValueError, match="expected start in"):
            state.points_csv(design, start=start)


def test_apply_column_edits() -> None:
    table: dict[str, list[object]] = {
        "d0": [1.0, 2.0],
        "d1": [3.0, 4.0],
        "extra": ["x", "y"],
    }
    edits = {
        "edited_rows": {"1": {"d0": 5.0, "index": 9}},
        "added_rows": [{"d1": 6.0}],
        "deleted_rows": [0],
    }
    assert state.apply_column_edits(table, edits, ["d0", "d1"]) == {
        "d0": [5.0, None],
        "d1": [4.0, 6.0],
    }
    assert state.apply_column_edits(table, None, ["d1"]) == {"d1": [3.0, 4.0]}
    assert state.apply_column_edits({}, None, []) == {}
    with pytest.raises(ValueError, match="row position"):
        state.apply_column_edits(table, {"deleted_rows": [2]}, ["d0"])


def test_cell_helpers() -> None:
    assert state.is_empty_cell(np.float64("nan"))
    assert not state.is_empty_cell("0")
    assert state.cell_number(np.int64(3), 1, "a") == 3.0
    with pytest.raises(ValueError, match="row 2: expected a finite number for a"):
        state.cell_number("inf", 2, "a")


def test_rename_columns_keeps_order_and_other_columns() -> None:
    table = {"metric": ["a"], "x0": [1.0], "value": ["1"]}
    renamed = state.rename_columns(table, {"metric": "指標", "value": "値", "y": "z"})
    assert list(renamed) == ["指標", "x0", "値"]
    assert renamed["x0"] is table["x0"]
    assert state.rename_columns(table, {}) == table


def test_rename_columns_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="expected distinct column names"):
        state.rename_columns({"metric": [], "x0": []}, {"metric": "x0"})
