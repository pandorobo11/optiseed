"""GUI helpers for mixed spaces: the typed space editor, records and charts."""

import dataclasses
import math
from pathlib import Path
from typing import Any

import altair
import numpy as np
import pytest

from optiseed import api
from optiseed.gui import augmentation, candidates, charts, comparison, state

LABELS = ("a", "b", "c")
SPACE = api.Space.from_parameters(
    (
        api.Continuous("rate", 0, 1),
        api.Integer("depth", 1, 4),
        api.Discrete("step", (0, 1, 3)),
        api.Categorical("solver", LABELS),
        api.Boolean("flag"),
    )
)
VERSIONS = {"optiseed": "test", "numpy": "test", "scipy": "test"}
ROWS: dict[str, list[object]] = {
    "name": ["rate", "depth", "step", "solver", "flag"],
    "kind": ["continuous", "integer", "discrete", "categorical", "boolean"],
    "lower": [0.0, 1.0, None, None, None],
    "upper": [1.0, 4.0, None, None, None],
    "levels": ["", "", "0, 1, 3", "a, b, c", ""],
}


def _row(**cells: object) -> dict[str, list[object]]:
    return {column: [cells.get(column)] for column in state.BOUNDS_COLUMNS}


def _design(n_samples: int = 12, space: api.Space = SPACE) -> api.Design:
    return api.sample(n_samples, space, "lhs", seed=5)


# --- space editor -------------------------------------------------------------


def test_bounds_table_builds_every_kind() -> None:
    assert state.parse_bounds_rows(ROWS) == SPACE
    rows = state.space_rows(SPACE)
    assert rows["levels"] == ["", "", "0, 1, 3", "a, b, c", ""]
    assert state.parse_bounds_rows(rows) == SPACE
    assert state.parse_bounds_rows(state.editor_rows(rows)) == SPACE


def test_bounds_table_keeps_unusual_labels() -> None:
    labels = ('日,"本"', "true", "  普通 ", "a\nb")
    space = api.Space.from_parameters((api.Categorical("c", labels),))
    rows = state.space_rows(space)
    assert rows["levels"][0] == '"日,""本""", true, "  普通 ", "a\nb"'
    assert state.parse_bounds_rows(rows) == space


def test_bounds_table_without_names_names_typed_rows() -> None:
    space = state.parse_bounds_rows(
        {"kind": ["boolean", "integer"], "lower": [None, 0], "upper": [None, 2]}
    )
    assert space.parameters == (api.Boolean("x0"), api.Integer("x1", 0, 2))


def test_rows_with_only_a_default_kind_are_skipped() -> None:
    rows: dict[str, list[object]] = {
        "name": ["a", "", ""],
        "kind": ["boolean", "continuous", None],
        "lower": [None, None, None],
        "upper": [None, None, None],
        "levels": ["", "", None],
    }
    assert state.parse_bounds_rows(rows).parameters == (api.Boolean("a"),)


@pytest.mark.parametrize(
    ("cells", "message"),
    [
        ({"kind": "integer", "lower": 0.5, "upper": 3.0},
         r"^row 1: expected an integer for lower, got 0\.5$"),
        ({"kind": "integer", "lower": 0, "upper": "2.5"},
         r"^row 1: expected an integer for upper, got '2\.5'$"),
        ({"kind": "integer", "lower": 3, "upper": 3},
         "row 1: expected lower < upper"),
        ({"kind": "integer", "lower": 0, "upper": 2.0**60},
         r"^row 1: expected integer upper with magnitude < 2\*\*53"),
        ({"kind": "discrete", "levels": "[0, 1]"},
         r"^row 1: expected levels as comma-separated values such as 0, 0\.5, 2, "
         r"not a JSON array, got '\[0, 1\]'$"),
        ({"kind": "discrete", "levels": None},
         "^row 1: expected levels as comma-separated values .*, got an empty cell$"),
        ({"kind": "discrete", "levels": '{"a": 1}'},
         r"^row 1: expected levels .*\(field 1 has a \" but is not quoted"),
        ({"kind": "discrete", "levels": "0, NaN"},
         r"^row 1: .*\(field 2, 'NaN', is not a number\)$"),
        ({"kind": "discrete", "levels": "0, inf"},
         r"^row 1: .*\(field 2, 'inf', is not a number\)$"),
        ({"kind": "discrete", "levels": "0, 1e309"},
         r"^row 1: .*\(field 2, '1e309', is not finite\)$"),
        ({"kind": "discrete", "levels": 3.0},
         "^row 1: expected levels as comma-separated values .*, got 3.0$"),
        ({"kind": "discrete", "levels": "0, true"},
         r"^row 1: .*\(field 2, 'true', is not a number\)$"),
        ({"kind": "discrete", "levels": "3, 1"},
         "^row 1: expected strictly increasing normalized levels for 'x0'"),
        ({"kind": "categorical", "levels": "[1, 2]"},
         "^row 1: expected levels as comma-separated values .*not a JSON array"),
        ({"kind": "categorical", "levels": "a, a"},
         "^row 1: invalid labels for 'x0'"),
        ({"kind": "categorical", "levels": "a"},
         "^row 1: expected at least two levels for 'x0'"),
        ({"kind": "categorical", "levels": "=a, b"},
         "^row 1: invalid labels for 'x0'"),
        ({"kind": "categorical", "levels": "a, b", "lower": 0.0},
         "^row 1: expected lower to be empty for a categorical parameter, got 0.0$"),
        ({"kind": "boolean", "upper": 1.0},
         "^row 1: expected upper to be empty for a boolean parameter, got 1.0$"),
        ({"kind": "continuous", "lower": 0.0, "upper": 1.0, "levels": "0, 1"},
         "^row 1: expected levels to be empty for a continuous parameter"),
        ({"kind": "Integer", "lower": 0, "upper": 1},
         r"^row 1: expected kind to be one of \['continuous', 'continuous-log', "
         r"'integer', "),
    ],
)  # fmt: skip
def test_invalid_typed_rows_name_row_and_column(
    cells: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        state.parse_bounds_rows(_row(**cells))


def test_typed_row_errors_count_every_row() -> None:
    rows: dict[str, list[object]] = {
        "name": ["a", None, "b"],
        "kind": ["continuous", None, "integer"],
        "lower": [0.0, None, 0.5],
        "upper": [1.0, None, 2.0],
        "levels": ["", None, ""],
    }
    with pytest.raises(ValueError, match=r"^row 3: expected an integer for lower"):
        state.parse_bounds_rows(rows)


# --- levels cells -------------------------------------------------------------


@pytest.mark.parametrize(
    ("cell", "labels"),
    [
        ("a,b", ("a", "b")),
        ("  a ,\tb  ", ("a", "b")),
        ("low, middle value, high", ("low", "middle value", "high")),
        ('"a, b", c', ("a, b", "c")),
        ('  " a " , "b"  ', (" a ", "b")),
        ('"12"" pipe", "say ""hi"" now"', ('12" pipe', 'say "hi" now')),
        ('"""", x', ('"', "x")),
        ('"a\nb", c', ("a\nb", "c")),
        ("低, 高", ("低", "高")),
        ("\u3000低\u3000, 高", ("低", "高")),
        ("1, 2.0, true", ("1", "2.0", "true")),
        ("[a], b", ("[a]", "b")),
        ("[a]", ("[a]",)),
        ('"[a", b]', ("[a", "b]")),
        ("[]", ("[]",)),
        ("a'b, c", ("a'b", "c")),
    ],
)
def test_categorical_levels_are_comma_separated_labels(
    cell: str, labels: tuple[str, ...]
) -> None:
    assert state.cell_levels(cell, 1, "categorical") == labels


@pytest.mark.parametrize(
    ("cell", "values"),
    [
        ("0, 1, 3", (0.0, 1.0, 3.0)),
        ("-1.5,0,+2", (-1.5, 0.0, 2.0)),
        ("1e3, 1E-3, .5, 5.", (1000.0, 0.001, 0.5, 5.0)),
        ('"0", " 1"', None),
        ('"0", "1"', (0.0, 1.0)),
    ],
)
def test_discrete_levels_are_comma_separated_numbers(
    cell: str, values: tuple[float, ...] | None
) -> None:
    if values is None:
        with pytest.raises(ValueError, match=r"field 2, ' 1', is not a number"):
            state.cell_levels(cell, 1, "discrete")
    else:
        assert state.cell_levels(cell, 1, "discrete") == values


@pytest.mark.parametrize(
    ("cell", "kind", "problem"),
    [
        ("a,,b", "categorical", r"\(field 2 is empty\)$"),
        (",a", "categorical", r"\(field 1 is empty\)$"),
        ("a,", "categorical", r"\(field 2 is empty\)$"),
        ("a, b, ", "categorical", r"\(field 3 is empty\)$"),
        ('"", a', "categorical", r"\(field 1 is empty\)$"),
        ("0,,1", "discrete", r"\(field 2 is empty\)$"),
        ("  ", "categorical", "got an empty cell$"),
        ("", "discrete", "got an empty cell$"),
        ('a"b, c', "categorical", r'\(field 1 has a " but is not quoted'),
        ('a, b "c"', "categorical", r'\(field 2 has a " but is not quoted'),
        ('"a"b, c', "categorical", r'\(field 1 has text after its closing "\)$'),
        ('"a" "b"', "categorical", r'\(field 1 has text after its closing "\)$'),
        ('"a, b', "categorical", r'\(field 1 has no closing "\)$'),
        ('a, "b""', "categorical", r'\(field 2 has no closing "\)$'),
        ("0, \uff10", "discrete", r"\(field 2, '\uff10', is not a number\)$"),
        ("0, 1_000", "discrete", r"\(field 2, '1_000', is not a number\)$"),
        ("0, \u22121", "discrete", r"\(field 2, '\u22121', is not a number\)$"),
        ("0; 1", "discrete", r"\(field 1, '0; 1', is not a number\)$"),
    ],
)
def test_malformed_levels_name_row_column_and_field(
    cell: str, kind: state.ParameterKind, problem: str
) -> None:
    with pytest.raises(ValueError, match=r"^row 7: expected levels as ") as error:
        state.cell_levels(cell, 7, kind)
    assert error.match(problem)


@pytest.mark.parametrize(
    ("cell", "kind"),
    [
        ('["a", "b"]', "categorical"),
        (' ["a"] ', "categorical"),
        ("[a, b]", "categorical"),
        ('["低", "高"]', "categorical"),
        ("[0, 1, 3]", "discrete"),
        ("[0.5,2]", "discrete"),
    ],
)
def test_json_arrays_are_rejected_with_the_expected_format(
    cell: str, kind: state.ParameterKind
) -> None:
    example = {"discrete": "0, 0.5, 2", "categorical": "a, b, c"}[kind]
    message = (
        f"row 2: expected levels as comma-separated values such as {example}, "
        f"not a JSON array, got {cell!r}"
    )
    if kind == "categorical":
        message += (
            " (to keep the brackets in labels, quote the first one, such as "
            '"[low", high])'
        )
    with pytest.raises(ValueError) as error:
        state.cell_levels(cell, 2, kind)
    assert str(error.value) == message


def test_a_single_json_number_is_not_a_discrete_level() -> None:
    with pytest.raises(ValueError, match=r"\(field 1, '\[0\]', is not a number\)$"):
        state.cell_levels("[0]", 1, "discrete")


def test_levels_text_writes_numbers_in_shortest_form() -> None:
    values = (-0.0, 0.0, 1.0, -2.0, 0.1, 1 / 3, 1e-7, 2.5e16, 1e300, 123456789.0)
    text = state.levels_text(values)
    assert text == (
        "-0, 0, 1, -2, 0.1, 0.3333333333333333, 1e-07, 2.5e+16, 1e+300, 123456789"
    )
    parsed = state.cell_levels(text, 1, "discrete")
    assert [float(value).hex() for value in parsed] == [v.hex() for v in values]


def test_levels_text_quotes_labels_only_when_needed() -> None:
    assert state.levels_text(("a", "b c", "低", "[x]", "1")) == "a, b c, 低, [x], 1"
    assert state.levels_text(("a,b", 'x"y', " a", "b ", "a\nb", "\tc")) == (
        '"a,b", "x""y", " a", "b ", "a\nb", "\tc"'
    )
    # A cell that would read as a JSON array quotes its first label.
    assert state.levels_text(("[a", "b]")) == '"[a", b]'
    assert state.levels_text(("[a]", "[b]")) == '"[a]", [b]'


TRICKY_LABELS = (
    "a",
    "a, b",
    ",",
    '"',
    '""',
    '"a"',
    'a"',
    ' "a" ',
    " ",
    "\u3000",
    " lead",
    "trail ",
    "日本語",
    "全角\u3000空白",
    "「引用」",
    "“curly”",
    "a\nb",
    "a\r\nb",
    "a\rb",
    "\ttab",
    "[",
    "]",
    "[a",
    "b]",
    "[a, b]",
    '["a", "b"]',
    "1",
    "-1.5",
    "nan",
    "true",
    "a'b",
    "😀",
)


def test_levels_cells_round_trip_tricky_labels() -> None:
    for first in TRICKY_LABELS:
        for second in TRICKY_LABELS:
            if first == second:
                continue
            labels: tuple[str, ...] = (first, second, "z")
            text = state.levels_text(labels)
            assert state.cell_levels(text, 1, "categorical") == labels, text
    # Every label at once, in both orders.
    for labels in (TRICKY_LABELS, TRICKY_LABELS[::-1]):
        text = state.levels_text(labels)
        assert state.cell_levels(text, 1, "categorical") == labels


def test_levels_cells_round_trip_through_spaces() -> None:
    space = api.Space.from_parameters(
        (
            api.Discrete("d", (-2.5, 0.0, 1e-9, 1 / 3, 7.0)),
            api.Categorical("c", ("[a", "b]", " x ", '12" pipe', "低, 高")),
            api.Categorical("n", ("1", "2", "10")),
        )
    )
    rows = state.space_rows(space)
    assert rows["levels"] == [
        "-2.5, 0, 1e-09, 0.3333333333333333, 7",
        '[a, b], " x ", "12"" pipe", "低, 高"',
        "1, 2, 10",
    ]
    assert state.parse_bounds_rows(rows) == space


def test_editor_rows_fill_kind_and_levels() -> None:
    rows = state.editor_rows(
        {"name": ["a"], "kind": [None], "lower": [0], "upper": [1], "levels": [None]}
    )
    assert rows == {
        "name": ["a"],
        "kind": ["continuous"],
        "lower": [0.0],
        "upper": [1.0],
        "levels": [""],
    }
    # Unknown kinds are kept, so that parsing reports them.
    assert state.editor_rows({"kind": ["grid"]})["kind"] == ["grid"]


def test_switching_a_kind_clears_values_it_does_not_use() -> None:
    edits: dict[str, Any] = {
        "edited_rows": {0: {"kind": "categorical"}, 3: {"kind": "integer"}}
    }
    rows = state.clear_switched_cells(ROWS, edits)
    assert rows is not None
    assert rows["kind"][0] == "categorical"
    assert (rows["lower"][0], rows["upper"][0]) == (None, None)
    assert rows["kind"][3] == "integer"
    assert rows["levels"][3] == ""
    # Cells edited together with the kind are cleared as well.
    edits = {"edited_rows": {1: {"kind": "boolean", "upper": 9.0}}}
    rows = state.clear_switched_cells(ROWS, edits)
    assert rows is not None
    assert (rows["lower"][1], rows["upper"][1]) == (None, None)
    # Added rows: a value the chosen kind does not use is cleared.
    edits = {"added_rows": [{"name": "z", "kind": "boolean", "lower": 1.0}]}
    rows = state.clear_switched_cells(ROWS, edits)
    assert rows is not None
    assert rows["name"][-1] == "z"
    assert rows["lower"][-1] is None
    assert state.parse_bounds_rows(rows).parameters[-1] == api.Boolean("z")


@pytest.mark.parametrize(
    "edits",
    [
        None,
        {},
        [],
        {"edited_rows": {0: {"upper": 2.0}}},
        {"edited_rows": {1: {"kind": "continuous"}}},
        {"edited_rows": {2: {"kind": "categorical"}}},
        {"edited_rows": {4: {"kind": "categorical"}}},
        {"edited_rows": {0: {"kind": "unknown"}}},
        {"added_rows": [{"name": "z", "kind": "integer", "lower": 1.0}]},
        {"edited_rows": [0]},
        {"added_rows": "x"},
        {"added_rows": [None]},
    ],
)
def test_edits_without_stale_values_are_kept(edits: object) -> None:
    assert state.clear_switched_cells(ROWS, edits) is None


def test_switching_kind_reports_malformed_edits() -> None:
    with pytest.raises(ValueError, match="row position"):
        state.clear_switched_cells(ROWS, {"edited_rows": {9: {"kind": "boolean"}}})


def test_parameter_kinds_are_language_independent_ids() -> None:
    assert state.PARAMETER_KINDS == (
        "continuous",
        "continuous-log",
        "integer",
        "discrete",
        "categorical",
        "boolean",
    )
    assert [state.parameter_kind(p) for p in SPACE.parameters] == ROWS["kind"]
    assert [state.is_nominal(p) for p in SPACE.parameters] == [
        False,
        False,
        False,
        True,
        True,
    ]


# --- records in tables ----------------------------------------------------------


def test_points_table_shows_records() -> None:
    design = _design()
    table = state.points_table(design)
    records = SPACE.to_records(design.points)
    assert table == {name: [r[name] for r in records] for name in SPACE.names}
    assert set(table["solver"]) <= set(LABELS)
    assert {type(value) for value in table["flag"]} == {bool}
    assert {type(value) for value in table["depth"]} == {int}
    assert state.records_table(np.empty((0, 5)), SPACE) == {
        name: [] for name in SPACE.names
    }


def test_report_table_marks_inapplicable_metrics() -> None:
    design = _design()
    report = api.evaluate(design)
    assert report.centered_discrepancy is None
    inapplicable = state.inapplicable_metrics(SPACE)
    assert state.hidden_metrics(SPACE) == ()
    table = state.report_table(
        report,
        inapplicable=inapplicable,
        not_applicable="—",
        hidden=state.hidden_metrics(SPACE),
    )
    assert report.numeric_min_distance is not None
    assert dict(zip(table["metric"], table["value"], strict=True)) == {
        "n_samples": "12",
        "n_dim": "5",
        "centered_discrepancy": "—",
        "min_distance": repr(report.min_distance),
        "covering_radius": repr(report.covering_radius),
        "projection_2d_min_distance": repr(report.projection_2d_min_distance),
        "maxpro_criterion": repr(report.maxpro_criterion),
        "numeric_min_distance": repr(report.numeric_min_distance),
    }


def test_downloads_of_mixed_designs_equal_library_files(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "design.json"
    api.save_design(design, path)
    assert state.design_json(design) == path.read_bytes()
    api.save_points(design.points, path, space=SPACE)
    assert state.points_csv(design) == path.read_bytes()
    assert b"true" in state.points_csv(design)
    assert state.space_from_file("design.json", state.design_json(design)) == SPACE


# --- existing points ------------------------------------------------------------


def test_point_rows_hold_record_values_and_parse_back() -> None:
    points = _design(3).points
    rows = augmentation.point_rows(points, 5, space=SPACE)
    records = SPACE.to_records(points)
    assert rows == {
        f"d{i}": [r[name] for r in records] for i, name in enumerate(SPACE.names)
    }
    parsed = augmentation.parse_point_rows(rows, SPACE.names, space=SPACE)
    assert parsed.tobytes() == points.tobytes()
    # Labels, not codes: reversing the level order keeps the labels.
    reversed_space = api.Space.from_parameters(
        (
            *SPACE.parameters[:3],
            api.Categorical("solver", LABELS[::-1]),
            api.Boolean("flag"),
        )
    )
    again = augmentation.parse_point_rows(rows, SPACE.names, space=reversed_space)
    assert reversed_space.to_records(again) == records


def test_parse_point_rows_skips_blank_rows_and_accepts_numeric_text() -> None:
    rows: dict[str, list[object]] = {
        "d0": [None, "0.5"],
        "d1": [None, "2"],
        "d2": [None, 3],
        "d3": [None, "b"],
        "d4": [None, np.bool_(False)],
    }
    points = augmentation.parse_point_rows(rows, SPACE.names, space=SPACE)
    assert points.tolist() == [[0.5, 2.0, 3.0, 1.0, 0.0]]


@pytest.mark.parametrize(
    ("cells", "message"),
    [
        ({"d1": 2.5}, r"^row 1: expected an integer for depth, got 2\.5$"),
        ({"d1": 9}, "^row 1: expected an integer in \\[1, 4\\] for 'depth', got 9$"),
        ({"d2": 2.0}, r"^row 1: expected one of \(0\.0, 1\.0, 3\.0\) for 'step'"),
        ({"d3": None}, "^row 1: expected a label for solver, got an empty cell$"),
        ({"d3": 1}, "^row 1: expected a label for solver, got 1$"),
        ({"d3": "z"}, r"^row 1: expected one of \('a', 'b', 'c'\) for 'solver'"),
        ({"d4": None}, "^row 1: expected true or false for flag, got an empty cell$"),
        ({"d4": "true"}, "^row 1: expected true or false for flag, got 'true'$"),
        ({"d0": 2.0}, "^row 1: .*'rate'"),
        ({"d0": None}, "^row 1: expected a finite number for rate, got an empty cell$"),
    ],
)  # fmt: skip
def test_invalid_mixed_points_name_row_and_dimension(
    cells: dict[str, object], message: str
) -> None:
    row: dict[str, object] = {"d0": 0.5, "d1": 2, "d2": 1.0, "d3": "a", "d4": True}
    row.update(cells)
    rows = {column: [value] for column, value in row.items()}
    with pytest.raises(ValueError, match=message):
        augmentation.parse_point_rows(rows, SPACE.names, space=SPACE)


def test_editor_cells_follow_the_parameter_of_each_column() -> None:
    rows: dict[str, list[object]] = {
        "d0": [0.5, "x", None],
        "d1": [2.0, 2.5, float("nan")],
        "d2": ["3", True, None],
        "d3": ["b", "z", float("nan")],
        "d4": [np.bool_(True), 1.0, None],
    }
    cells, problems = augmentation.editor_cells(
        rows, SPACE.names, parameters=SPACE.parameters
    )
    assert cells == {
        "d0": [0.5, None, None],
        "d1": [2, None, None],
        "d2": [3.0, None, None],
        "d3": ["b", None, None],
        "d4": [True, None, None],
    }
    assert type(cells["d1"][0]) is int
    assert problems == [
        "row 2: expected a number for rate, got 'x'; the cell was cleared",
        "row 2: expected an integer for depth, got 2.5; the cell was cleared",
        "row 2: expected a number for step, got True; the cell was cleared",
        "row 2: expected one of ('a', 'b', 'c') for solver, got 'z'; the cell "
        "was cleared",
        "row 2: expected true or false for flag, got 1.0; the cell was cleared",
    ]


def test_uploaded_mixed_files_are_read_with_the_space() -> None:
    design = _design(4)
    csv = state.points_csv(design)
    read = augmentation.read_points_file("points.csv", csv, SPACE)
    assert read.tobytes() == design.points.tobytes()
    read = augmentation.read_points_file(
        "design.JSON", state.design_json(design), SPACE
    )
    assert read.tobytes() == design.points.tobytes()
    other = api.Space.from_parameters(
        (
            *SPACE.parameters[:3],
            api.Categorical("solver", LABELS[::-1]),
            api.Boolean("flag"),
        )
    )
    with pytest.raises(augmentation.SpaceMismatchError, match="parameters") as error:
        augmentation.read_points_file("design.json", state.design_json(design), other)
    assert error.value.space == SPACE
    with pytest.raises(
        ValueError, match=r"^in 'points.csv': line [0-9]+: expected true"
    ):
        augmentation.read_points_file("points.csv", csv.replace(b"true", b"yes"), SPACE)


# --- constraints ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameters", "condition"),
    [
        ((api.Categorical("c", ("x", "y")), api.Discrete("d", (0, 1, 3))), "d <= 1.5"),
        ((api.Boolean("on"), api.Integer("n", 0, 4), api.Continuous("r", 0, 2)),
         "n + r <= 3"),
        ((api.Categorical("c", ('"q"', "y")), api.Boolean("on")), 'c == "\\"q\\""'),
        ((api.Boolean("on"), api.Categorical("c", ("x", "y"))), "on"),
        ((api.Categorical("a\nb", ("x", "y")),), 'x[0] == "x"'),
    ],
)  # fmt: skip
def test_constraint_placeholder_never_uses_codes_as_numbers(
    parameters: tuple[Any, ...], condition: str
) -> None:
    space = api.Space.from_parameters(parameters)
    text = candidates.constraint_placeholder(space, comment="c")
    assert text == f"{condition}\n# c"
    api.parse_constraint(text, space)  # a valid constraint of the space


# --- charts -------------------------------------------------------------------


def test_nominal_fields_hold_labels_in_both_coordinates() -> None:
    design = _design(4)
    records = SPACE.to_records(design.points)
    for unit_cube in (False, True):
        fields = charts.point_records(design, [1, 3, 4], unit_cube=unit_cube)
        assert [f["d3"] for f in fields] == [r["solver"] for r in records]
        assert [f["d4"] for f in fields] == [str(r["flag"]).lower() for r in records]
    real = charts.point_records(design, [2])
    assert [f["d2"] for f in real] == [r["step"] for r in records]
    unit = charts.point_records(design, [2], unit_cube=True)
    assert [f["d2"] for f in unit] == SPACE.to_unit_cube(design.points)[:, 2].tolist()


def test_frequency_records_count_levels_in_declaration_order() -> None:
    points = SPACE.from_records(
        [
            {"rate": 0.0, "depth": 1, "step": 0.0, "solver": label, "flag": flag}
            for label, flag in (("c", True), ("a", False), ("c", True))
        ]
    )
    design = api.Design(points, SPACE, "sobol", api.SobolConfig(), 0, VERSIONS)
    assert charts.frequency_records(design, 3) == [
        {"level": "a", "base": 0, "top": 1, "count": 1, "role": "design"},
        {"level": "c", "base": 0, "top": 2, "count": 2, "role": "design"},
    ]
    roles = ["existing", "new", "new"]
    assert charts.frequency_records(design, 4, roles=roles) == [
        {"level": "true", "base": 0, "top": 1, "count": 1, "role": "existing"},
        {"level": "false", "base": 0, "top": 1, "count": 1, "role": "new"},
        {"level": "true", "base": 1, "top": 2, "count": 1, "role": "new"},
    ]
    with pytest.raises(ValueError, match="categorical or boolean dimension"):
        charts.frequency_records(design, 2)


def test_discrete_histograms_use_real_values() -> None:
    space = api.Space.from_parameters((api.Discrete("d", (0, 1, 3)),))
    points = np.array([[0.0], [1.0], [3.0], [3.0]])
    design = api.Design(points, space, "sobol", api.SobolConfig(), 0, VERSIONS)
    bars = charts.histogram_records(design, 0, 3)
    assert [(r["start"], r["end"], r["count"]) for r in bars] == [
        (0.0, 1.0, 1),
        (1.0, 2.0, 1),
        (2.0, 3.0, 2),
    ]
    # The unit cube puts every level in the middle of its own bin.
    bars = charts.histogram_records(design, 0, 3, unit_cube=True)
    assert [(r["start"], r["count"]) for r in bars] == [
        (0.0, 1),
        (1 / 3, 1),
        (2 / 3, 2),
    ]
    table = charts.strata_table(design, [0])
    assert (table["one point"], table["empty"], table["several points"]) == (
        [2],
        [1],
        [1],
    )


def _cells(spec: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [row["hconcat"] for row in spec["vconcat"]]


def test_matrix_of_a_mixed_space_uses_levels_and_validates() -> None:
    design = _design()
    roles = ["existing"] * 3 + ["new"] * 9
    background = _design(20).points
    for unit_cube in (False, True):
        options = charts.MatrixOptions((0, 2, 3, 4), unit_cube=unit_cube)
        spec = charts.scatter_matrix_spec(
            design, options, roles=roles, background=background
        )
        altair.VConcatChart.from_dict(spec)  # raises on an invalid Vega-Lite v6 spec
        cells = _cells(spec)
        solver = cells[2][2]
        assert solver["mark"]["type"] == "bar"
        assert solver["encoding"]["x"] == {
            "field": "level",
            "type": "ordinal",
            "scale": {"domain": list(LABELS)},
            "axis": {"title": None, "labels": False, "ticks": False},
        }
        assert "x2" not in solver["encoding"]
        assert solver["encoding"]["tooltip"][0] == {
            "field": "level",
            "type": "nominal",
            "title": "solver",
        }
        flag = cells[3][3]
        assert flag["encoding"]["x"]["scale"] == {"domain": ["false", "true"]}
        scatter = cells[3][1]  # flag against step
        assert scatter["encoding"]["y"]["type"] == "ordinal"
        assert scatter["encoding"]["y"]["scale"] == {"domain": ["false", "true"]}
        assert scatter["encoding"]["x"]["type"] == "quantitative"
        lo, hi = (0.0, 1.0) if unit_cube else (0.0, 3.0)
        assert scatter["encoding"]["x"]["scale"]["domain"] == [lo, hi]
        assert [t["type"] for t in scatter["encoding"]["tooltip"]] == [
            "quantitative",
            "nominal",
        ]
        values = spec["data"]["values"]
        assert {v["d3"] for v in values} <= set(LABELS)
        assert {v["role"] for v in values} == {"candidate", "existing", "new"}


def test_comparison_of_a_mixed_space_validates() -> None:
    designs = [api.sample(6, SPACE, m, seed=0) for m in ("sobol", "lhs")]
    for dimensions in ((3,), (4,), (0, 3), (3, 4), (2,)):
        spec = charts.comparison_spec(designs, dimensions)
        altair.VConcatChart.from_dict(spec)
    panel = charts.comparison_spec(designs, (3,))["vconcat"][0]["hconcat"][0]
    assert panel["encoding"]["x"]["scale"] == {"domain": list(LABELS)}
    tops = [record["top"] for record in panel["data"]["values"]]
    assert panel["encoding"]["y"]["scale"]["domain"][1] >= max(tops)


def test_nearest_neighbor_distances_follow_the_quality_report() -> None:
    design = _design()
    spec = charts.nearest_neighbor_spec(design)
    assert spec is not None
    altair.Chart.from_dict(spec)
    distances = [record["distance"] for record in spec["data"]["values"]]
    report = api.evaluate(design)
    assert report.min_distance is not None
    assert math.isclose(min(distances), report.min_distance, rel_tol=1e-12)
    assert spec["encoding"]["x"]["title"] == charts.ChartText().nearest_neighbor_mixed
    text = charts.ChartText(nearest_neighbor_mixed="距離")
    other = charts.nearest_neighbor_spec(design, text=text)
    assert other is not None
    assert other["encoding"]["x"]["title"] == "距離"


# --- comparison -----------------------------------------------------------------


def _reversed_categories() -> api.Space:
    return api.Space.from_parameters(
        (
            *SPACE.parameters[:3],
            api.Categorical("solver", LABELS[::-1]),
            api.Boolean("flag"),
        )
    )


def _changed_middle_level() -> api.Space:
    return api.Space.from_parameters(
        (*SPACE.parameters[:2], api.Discrete("step", (0, 2, 3)), *SPACE.parameters[3:])
    )


@pytest.mark.parametrize("changed", [_reversed_categories, _changed_middle_level])
def test_comparison_cache_tells_level_changes_apart(changed: Any) -> None:
    other = changed()
    assert other.names == SPACE.names
    assert np.array_equal(other.bounds, SPACE.bounds)
    config = api.SobolConfig()
    assert comparison.cache_key(8, SPACE, "sobol", config, 1) != comparison.cache_key(
        8, other, "sobol", config, 1
    )
    cache: dict[comparison.CacheKey, comparison.MethodResult] = {}
    request = comparison.build_comparison(
        n_samples=8,
        space=SPACE,
        methods=["sobol", "lhs"],
        config_values={},
        seed_text="1",
    )
    first = comparison.run_comparison(request, cache)
    changed_request = comparison.build_comparison(
        n_samples=8,
        space=other,
        methods=["sobol", "lhs"],
        config_values={},
        seed_text="1",
    )
    assert not comparison.is_current(request, changed_request)
    second = comparison.run_comparison(changed_request, cache)
    assert len(cache) == 4
    for old, new in zip(first.results, second.results, strict=True):
        assert new.design.space == other
        assert new is not old
        assert new.design == api.sample(8, other, new.design.method, seed=1)


def test_metrics_table_marks_inapplicable_metrics() -> None:
    request = comparison.build_comparison(
        n_samples=8,
        space=SPACE,
        methods=["sobol", "lhs"],
        config_values={},
        seed_text="1",
    )
    result = comparison.run_comparison(request, {})
    assessment = comparison.assess(result)
    assert "centered_discrepancy" not in assessment.metrics
    assert "centered_discrepancy" not in assessment.excluded
    table = comparison.metrics_table(result, assessment, not_applicable="対象外")
    assert table["centered_discrepancy ↓"] == ["対象外", "対象外"]
    assert all("None" not in value for value in table["min_distance ↑"])
    uniformity = comparison.assess(result, "Uniformity")
    assert (uniformity.metrics, uniformity.excluded) == ((), ())
    csv = comparison.metrics_csv(result).decode().splitlines()
    column = csv[0].split(",").index("centered_discrepancy")
    assert [line.split(",")[column] for line in csv[1:]] == ["", ""]


def test_numeric_min_distance_is_compared_in_mixed_spaces() -> None:
    request = comparison.build_comparison(
        n_samples=8,
        space=SPACE,
        methods=["sobol", "lhs"],
        config_values={},
        seed_text="1",
    )
    result = comparison.run_comparison(request, {})
    assert comparison.hidden_metrics(result) == ()
    reports = [method.report for method in result.results]
    assert all(report.numeric_min_distance is not None for report in reports)
    table = comparison.metrics_table(result)
    column = table["numeric_min_distance ↑"]
    best = max(range(2), key=lambda i: reports[i].numeric_min_distance or 0.0)
    assert column[best].endswith(comparison.BEST_MARK)
    assert column[best].startswith(f"{reports[best].numeric_min_distance:.6g}")
    for focus in ("All metrics", "Coverage"):
        assert "numeric_min_distance" in comparison.assess(result, focus).metrics
    for focus in ("Projection", "Uniformity"):
        assessment = comparison.assess(result, focus)
        assert "numeric_min_distance" not in assessment.metrics
    header = comparison.metrics_csv(result).decode().splitlines()[0].split(",")
    assert "numeric_min_distance" in header
    assert not set(state.REGION_FIELDS) & set(header)


def test_numeric_min_distance_with_one_point_is_not_applicable() -> None:
    request = comparison.build_comparison(
        n_samples=1,
        space=SPACE,
        methods=["sobol"],
        config_values={},
        seed_text="1",
    )
    result = comparison.run_comparison(request, {})
    assert comparison.inapplicable_metrics(result)["numeric_min_distance"] == (
        "samples"
    )
    table = comparison.metrics_table(result, not_applicable="—")
    assert table["numeric_min_distance ↑"] == ["—"]
    assert comparison.assess(result, "Coverage").excluded == ()


# --- review regressions -------------------------------------------------------------


def test_only_a_kind_changed_by_the_current_edit_is_a_switch() -> None:
    switched: dict[str, Any] = {"edited_rows": {0: {"kind": "integer"}}}
    later: dict[str, Any] = {"edited_rows": {0: {"kind": "integer", "levels": "1"}}}
    assert state.clear_switched_cells(ROWS, later, switched) is None
    # Without the earlier edits, the same edits switch the kind.
    rows = state.clear_switched_cells(ROWS, later)
    assert rows is not None
    assert rows["levels"][0] == ""
    # A row added earlier keeps its kind; a later value is not cleared.
    added: dict[str, Any] = {"added_rows": [{"name": "z", "kind": "boolean"}]}
    later = {"added_rows": [{"name": "z", "kind": "boolean", "lower": 1.0}]}
    assert state.clear_switched_cells(ROWS, later, added) is None
    # Switching the added row again clears its unused values.
    again = {"added_rows": [{"name": "z", "kind": "categorical", "lower": 1.0}]}
    rows = state.clear_switched_cells(ROWS, again, later)
    assert rows is not None
    assert rows["lower"][-1] is None
    # Clearing the kind of a boolean row makes it continuous.
    boolean = {"added_rows": [{"name": "z", "kind": "boolean"}]}
    cleared = {"added_rows": [{"name": "z", "kind": None, "levels": "1"}]}
    rows = state.clear_switched_cells(ROWS, cleared, boolean)
    assert rows is not None
    assert rows["levels"][-1] is None
    # Malformed earlier edits are ignored.
    malformed: list[object] = [
        {"edited_rows": [0], "added_rows": "x"},
        [],
        {"added_rows": [1]},
    ]
    for previous in malformed:
        assert state.clear_switched_cells(ROWS, switched, previous) is None


def test_folding_table_edits_clears_switched_values() -> None:
    edits = {"edited_rows": {0: {"kind": "boolean"}, 1: {"upper": 5.0}}}
    rows = state.fold_table_edits(ROWS, edits)
    assert (rows["kind"][0], rows["lower"][0], rows["upper"][0]) == (
        "boolean",
        None,
        None,
    )
    assert rows["upper"][1] == 5.0
    plain = {"edited_rows": {1: {"upper": 5.0}}}
    assert state.fold_table_edits(ROWS, plain) == state.apply_table_edits(ROWS, plain)


def test_design_is_current_only_for_its_space() -> None:
    continuous = api.sample(4, api.Space(np.array([[0.0, 1.0]])), "sobol", seed=0)
    # Continuous designs stay shown, as before.
    assert state.is_design_current(continuous, api.Space(np.array([[0.0, 2.0]])))
    assert state.is_design_current(continuous, None)
    assert not state.is_design_current(continuous, SPACE)
    mixed = _design()
    assert state.is_design_current(mixed, SPACE)
    reversed_levels = api.Space.from_parameters(
        (
            *SPACE.parameters[:3],
            api.Categorical("solver", LABELS[::-1]),
            *SPACE.parameters[4:],
        )
    )
    assert not state.is_design_current(mixed, reversed_levels)
    assert not state.is_design_current(mixed, None)
    assert not state.is_design_current(mixed, api.Space(np.array([[0.0, 1.0]])))


def test_inapplicable_metrics_follow_kinds_dimensions_and_samples() -> None:
    flag = api.Space.from_parameters((api.Boolean("flag"),))
    assert state.inapplicable_metrics(flag, 2) == {
        "centered_discrepancy": "kinds",
        "projection_2d_min_distance": "dimensions",
        "numeric_min_distance": "columns",
    }
    assert state.inapplicable_metrics(flag, 1) == {
        "centered_discrepancy": "kinds",
        "min_distance": "samples",
        "projection_2d_min_distance": "dimensions",
        "maxpro_criterion": "samples",
        "numeric_min_distance": "columns",
    }
    assert state.inapplicable_metrics(SPACE, 1) == {
        "centered_discrepancy": "kinds",
        "min_distance": "samples",
        "projection_2d_min_distance": "samples",
        "maxpro_criterion": "samples",
        "numeric_min_distance": "samples",
    }
    assert state.inapplicable_metrics(SPACE, 12) == {"centered_discrepancy": "kinds"}
    # Continuous spaces keep showing their undefined metrics as None.
    assert state.inapplicable_metrics(api.Space(np.array([[0.0, 1.0]])), 1) == {}
    # All-numeric mixed spaces hide numeric_min_distance instead.
    numeric = api.Space.from_parameters((api.Integer("n", 0, 3),))
    assert state.inapplicable_metrics(numeric, 1) == {
        "centered_discrepancy": "kinds",
        "min_distance": "samples",
        "projection_2d_min_distance": "dimensions",
        "maxpro_criterion": "samples",
    }
    assert state.hidden_metrics(numeric) == ("numeric_min_distance",)
    design = api.sample(2, flag, "sobol", seed=0)
    report = api.evaluate(design)
    table = state.report_table(
        report, inapplicable=state.inapplicable_metrics(flag, 2), not_applicable="—"
    )
    assert "None" not in table["value"]


def test_comparison_of_one_boolean_dimension_has_no_undefined_metrics() -> None:
    flag = api.Space.from_parameters((api.Boolean("flag"),))
    request = comparison.build_comparison(
        n_samples=2,
        space=flag,
        methods=["sobol", "lhs"],
        config_values={},
        seed_text="1",
    )
    result = comparison.run_comparison(request, {})
    assert comparison.inapplicable_metrics(result) == {
        "centered_discrepancy": "kinds",
        "projection_2d_min_distance": "dimensions",
        "numeric_min_distance": "columns",
    }
    assert comparison.hidden_metrics(result) == ()
    for focus in comparison.FOCUS_METRICS:
        assert comparison.assess(result, focus).excluded == ()
    table = comparison.metrics_table(result, comparison.assess(result))
    assert all(
        "None" not in str(value) for column in table.values() for value in column
    )


def test_frequency_bars_describe_their_level() -> None:
    design = _design()
    roles = ["existing"] * 3 + ["new"] * 9
    options = charts.MatrixOptions((0, 3), unit_cube=False)
    text = dataclasses.replace(
        charts.DEFAULT_CHART_TEXT, roles={"existing": "既存", "new": "新規"}
    )
    spec = charts.scatter_matrix_spec(design, options, roles=roles, text=text)
    altair.VConcatChart.from_dict(spec)
    solver = _cells(spec)[1][1]
    (description,) = [
        step["calculate"] for step in solver["transform"] if step["as"] == "description"
    ]
    assert "datum.level" in description
    assert "datum.start" not in description and "datum.end" not in description
    assert '"solver: "' in description
    assert "datum.role_label" in description  # the translated role
    # Numeric histograms keep their range description.
    rate = _cells(spec)[0][0]
    (description,) = [
        step["calculate"] for step in rate["transform"] if step["as"] == "description"
    ]
    assert "datum.start" in description


def test_strata_table_follows_the_coordinates() -> None:
    space = api.Space.from_parameters(
        (api.Discrete("d", (*range(99), 10000)), api.Continuous("x", 0, 1))
    )
    design = api.sample(100, space, "lhs", seed=0)
    unit = charts.strata_table(design, [0, 1], unit_cube=True)
    assert unit["one point"] == [100, 100]
    real = charts.strata_table(design, [0, 1])
    assert real["empty"][0] == 98
    # Continuous strata are the same in both coordinates.
    assert real["one point"][1] == 100
