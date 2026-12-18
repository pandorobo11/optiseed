"""GUI support of continuous parameters on a log scale (``continuous-log``).

The sidebar table declares them with the kind ``continuous-log``; the
helpers turn such rows into ``Continuous(..., scale="log")`` and back, the
charts draw their real values on log axes and bin them equally in the
log-normalized coordinate, and the page generates and downloads designs of
such spaces exactly as the library does.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import augmentation, candidates, charts, state
from optiseed.gui.i18n import en, ja

LOG = api.Continuous("Re", 1e4, 1e8, scale="log")
SPACE = api.Space.from_parameters(
    (LOG, api.Continuous("rate", 0, 1), api.Integer("depth", 1, 4))
)
ROWS: dict[str, list[object]] = {
    "name": ["Re", "rate", "depth"],
    "kind": ["continuous-log", "continuous", "integer"],
    "lower": [1e4, 0.0, 1.0],
    "upper": [1e8, 1.0, 4.0],
    "levels": ["", "", ""],
}


# --- table ------------------------------------------------------------------------


def test_log_kind_is_a_parameter_kind_with_bounds() -> None:
    assert state.PARAMETER_KINDS[0] == "continuous"
    assert "continuous-log" in state.PARAMETER_KINDS
    assert state.KIND_COLUMNS["continuous-log"] == ("lower", "upper")


def test_table_builds_log_parameters_and_round_trips() -> None:
    space = state.parse_bounds_rows(ROWS)
    assert space == SPACE
    assert space.parameters[0] == LOG
    assert state.space_rows(space) == ROWS
    assert state.parse_bounds_rows(state.editor_rows(state.space_rows(space))) == space


def test_continuous_only_table_with_a_log_row_uses_parameters() -> None:
    # Without names, the log row still gets a parameter (and a default name).
    space = state.parse_bounds_rows(
        {
            "kind": ["continuous", "continuous-log"],
            "lower": [0.0, 1e-3],
            "upper": [1.0, 1.0],
        }
    )
    assert space.parameters == (
        api.Continuous("x0", 0, 1),
        api.Continuous("x1", 1e-3, 1, scale="log"),
    )
    assert not state.is_mixed(space)
    assert state.has_log_scale(space)
    # A linear table stays the bounds space it always was.
    linear = state.parse_bounds_rows({"lower": [0.0], "upper": [1.0]})
    assert linear == api.Space(np.array([[0.0, 1.0]]))
    assert not state.has_log_scale(linear)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"lower": 0.0, "upper": 10.0},
            "row 2: expected a positive lower bound for a continuous-log "
            "parameter, got lower=0.0",
        ),
        (
            {"lower": -1.0, "upper": 10.0},
            "row 2: expected a positive lower bound for a continuous-log "
            "parameter, got lower=-1.0",
        ),
        (
            {"lower": 10.0, "upper": 1.0},
            "row 2: expected lower < upper, got lower=10.0 >= upper=1.0",
        ),
        (
            {"lower": 1.0, "upper": None},
            "row 2: expected a finite number for upper, got an empty cell",
        ),
        (
            {"lower": None, "upper": None},
            "row 2: expected a finite number for lower, got an empty cell",
        ),
        (
            {"lower": 1.0, "upper": 2.0, "levels": "1, 2"},
            "row 2: expected levels to be empty for a continuous-log parameter, "
            "got '1, 2'",
        ),
    ],
)
def test_invalid_log_rows_are_rejected_with_their_row(
    row: dict[str, object], message: str
) -> None:
    rows: dict[str, list[object]] = {
        "name": ["a", "b"],
        "kind": ["continuous", "continuous-log"],
        "lower": [0.0, row.get("lower")],
        "upper": [1.0, row.get("upper")],
        "levels": ["", row.get("levels", "")],
    }
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        state.parse_bounds_rows(rows)


def test_unknown_kind_message_lists_the_log_kind() -> None:
    with pytest.raises(ValueError, match="'continuous', 'continuous-log', 'integer'"):
        state.cell_kind("log", 1)


def test_five_column_paste_with_a_log_row_builds_the_space() -> None:
    # A spreadsheet paste of five columns arrives as added rows of every column.
    pasted = "Re\tcontinuous-log\t1e4\t1e8\t\nrate\tcontinuous\t0\t1\t"
    added: list[dict[str, object]] = []
    for line in pasted.splitlines():
        row: dict[str, object] = dict(
            zip(state.BOUNDS_COLUMNS, line.split("\t"), strict=True)
        )
        row["lower"], row["upper"] = (
            float(line.split("\t")[2]),
            float(line.split("\t")[3]),
        )
        added.append(row)
    rows = state.apply_table_edits(
        state.uniform_rows(2, 0.0, 1.0),
        {"edited_rows": {}, "added_rows": added, "deleted_rows": [0, 1]},
    )
    assert state.misaligned_rows(rows) == []
    assert state.parse_bounds_rows(rows) == api.Space.from_parameters(
        (LOG, api.Continuous("rate", 0, 1))
    )


def test_switching_to_the_log_kind_keeps_the_bounds() -> None:
    rows = state.uniform_rows(1, 1.0, 10.0)
    switched = state.fold_table_edits(
        rows, {"edited_rows": {0: {"kind": "continuous-log"}}}
    )
    assert (switched["lower"], switched["upper"]) == ([1.0], [10.0])
    assert state.parse_bounds_rows(switched).parameters == (
        api.Continuous("x0", 1, 10, scale="log"),
    )


def test_log_kind_counts_as_declared_for_invalid_tables() -> None:
    bounds = state.BoundsInput({"kind": ["continuous-log"], "lower": [0.0]})
    assert bounds.declares_mixed()


def test_designs_are_stale_after_a_scale_change() -> None:
    linear = api.Space(np.array([[1.0, 100.0]]), ("x",))
    log = api.Space.from_parameters((api.Continuous("x", 1, 100, scale="log"),))
    linear_design = api.sample(4, linear, "sobol", seed=0)
    log_design = api.sample(4, log, "sobol", seed=0)
    assert not state.is_design_current(linear_design, log)
    assert not state.is_design_current(log_design, linear)
    assert state.is_design_current(log_design, log)
    # An invalid table hides a log design, as it hides a mixed one.
    assert not state.is_design_current(log_design, None)
    assert not state.is_design_current(linear_design, None, mixed_input=True)
    assert state.is_design_current(
        linear_design, api.Space(np.array([[1.0, 50.0]]), ("x",))
    )


def test_space_json_and_design_json_keep_the_log_scale(tmp_path: Path) -> None:
    data = state.space_json(SPACE)
    path = tmp_path / "space.json"
    api.save_space(SPACE, path)
    assert data == path.read_bytes()
    content = json.loads(data)
    assert content["schema_version"] == 2
    assert content["parameters"][0]["scale"] == "log"
    assert "scale" not in content["parameters"][1]
    loaded = state.space_from_file("space.json", data)
    assert loaded == SPACE
    assert state.space_rows(loaded)["kind"][0] == "continuous-log"

    design = api.sample(4, SPACE, "lhs", seed=1)
    from_design = state.space_from_file("design.json", state.design_json(design))
    assert from_design == SPACE
    assert state.parse_bounds_rows(state.space_rows(from_design)) == SPACE


def test_records_and_metrics_of_a_log_space_are_continuous() -> None:
    space = api.Space.from_parameters((LOG, api.Continuous("rate", 0, 1)))
    design = api.sample(4, space, "sobol", seed=0)
    table = state.records_table(design.points, space)
    assert table["Re"] == design.points[:, 0].tolist()
    # Every metric of a continuous space applies, log scale or not.
    assert state.inapplicable_metrics(space, 4) == {}


# --- other GUI helpers ------------------------------------------------------------


def test_constraint_placeholder_cuts_a_log_range_at_its_geometric_middle() -> None:
    text = candidates.constraint_placeholder(
        api.Space.from_parameters((LOG,)), comment="..."
    )
    assert text.splitlines()[0] == "Re <= 1e+06"
    # The placeholder is a valid constraint that keeps about half of the
    # log-uniform points.
    constraint = api.parse_constraint(
        text.splitlines()[0], api.Space.from_parameters((LOG,))
    )
    assert constraint is not None
    design = api.sample(64, api.Space.from_parameters((LOG,)), "lhs", seed=0)
    assert np.mean(design.points[:, 0] <= 1e6) == pytest.approx(0.5)


def test_design_upload_mismatch_names_the_scales() -> None:
    linear = api.Space(np.array([[1e4, 1e8]]), ("Re",))
    log = api.Space.from_parameters((LOG,))
    design = api.sample(2, linear, "sobol", seed=0)
    with pytest.raises(augmentation.SpaceMismatchError, match="scale='log'"):
        augmentation.read_points_file("design.json", state.design_json(design), log)


# --- charts -----------------------------------------------------------------------


def _x_scales(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        cell["encoding"]["x"]["scale"]
        for row in spec["vconcat"]
        for cell in row["hconcat"]
    ]


def test_matrix_uses_log_axes_for_log_dimensions_in_real_coordinates() -> None:
    design = api.sample(8, SPACE, "lhs", seed=0)
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions(dimensions=(0, 1)))
    histogram_re = spec["vconcat"][0]["hconcat"][0]
    scatter = spec["vconcat"][1]["hconcat"][0]
    histogram_rate = spec["vconcat"][1]["hconcat"][1]
    log_scale = {"type": "log", "domain": [1e4, 1e8], "nice": False}
    assert histogram_re["encoding"]["x"]["scale"] == log_scale
    assert scatter["encoding"]["x"]["scale"] == log_scale
    # Linear dimensions keep their scale; Vega-Lite 6 drops "zero" from a log
    # scale with a warning, so only linear scales carry it.
    assert scatter["encoding"]["y"]["scale"] == {
        "domain": [0.0, 1.0],
        "nice": False,
        "zero": False,
    }
    assert "type" not in histogram_rate["encoding"]["x"]["scale"]

    # The log dimension on the y axis, against an integer x axis.
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions(dimensions=(2, 0)))
    cell = spec["vconcat"][1]["hconcat"][0]
    assert cell["encoding"]["y"]["scale"] == log_scale
    assert "type" not in cell["encoding"]["x"]["scale"]


def test_unit_cube_coordinates_are_linear_and_log_normalized() -> None:
    design = api.sample(8, SPACE, "lhs", seed=0)
    spec = charts.scatter_matrix_spec(
        design, charts.MatrixOptions(dimensions=(0, 1), unit_cube=True)
    )
    assert all("type" not in scale for scale in _x_scales(spec))
    values = [record["d0"] for record in spec["data"]["values"]]
    assert values == SPACE.to_unit_cube(design.points)[:, 0].tolist()
    # A Latin hypercube fills equal bins evenly in log coordinates.
    bars = spec["vconcat"][0]["hconcat"][0]["data"]["values"]
    n_bins = len(bars)
    assert n_bins > 1
    assert [bar["count"] for bar in bars] == [8 // n_bins] * n_bins
    assert [bar["start"] for bar in bars] == [b / n_bins for b in range(n_bins)]


def test_log_histogram_bins_are_equal_in_log_coordinates() -> None:
    design = api.sample(8, SPACE, "lhs", seed=0)
    records = charts.histogram_records(design, 0, 4)
    starts = [record["start"] for record in records]
    ends = [record["end"] for record in records]
    assert starts[0] == 1e4 and ends[-1] == 1e8
    assert starts[1:] == ends[:-1]
    assert np.allclose(starts, [1e4, 1e5, 1e6, 1e7], rtol=1e-12)
    # Each decade holds two of the eight Latin hypercube points.
    assert [record["count"] for record in records] == [2, 2, 2, 2]
    for record in records:
        start, end = float(record["start"]), float(record["end"])
        inside = (design.points[:, 0] >= start) & (design.points[:, 0] <= end)
        assert np.count_nonzero(inside) == record["count"]
    # The real edges are the unit-cube edges mapped back to the space.
    unit = charts.histogram_records(design, 0, 4, unit_cube=True)
    assert [record["start"] for record in unit] == [0.0, 0.25, 0.5, 0.75]
    assert [r["count"] for r in unit] == [r["count"] for r in records]
    # Strata count in the same log-normalized bins.
    table = charts.strata_table(design, [0])
    assert table["one point"] == [8]


def test_log_histogram_edges_are_exact_for_close_bounds() -> None:
    space = api.Space.from_parameters((api.Continuous("t", 1.0, 1.5, scale="log"),))
    design = api.sample(3, space, "lhs", seed=0)
    records = charts.histogram_records(design, 0, 3)
    assert records[0]["start"] == 1.0
    assert records[-1]["end"] == 1.5
    expected = [1.5 ** (b / 3) for b in range(3)]
    assert np.allclose([r["start"] for r in records], expected, rtol=1e-12)


LOG_ONLY = api.Space.from_parameters((LOG,))


def _edge_designs() -> list[api.Design]:
    # Unscrambled Sobol' points lie on the bin edges (unit coordinates j / 8,
    # whose log normalization can round just below the edge, such as 0.75 to
    # 0.7499999999999999); Latin hypercube points lie inside the strata.
    sobol = api.SobolConfig(scramble=False)
    return [
        api.sample(8, LOG_ONLY, "sobol", config=sobol, seed=0),
        api.sample(8, SPACE, "sobol", config=sobol, seed=0),
        api.sample(8, LOG_ONLY, "lhs", seed=0),
        api.sample(8, SPACE, "lhs", seed=0),
    ]


@pytest.mark.parametrize("unit_cube", [False, True])
@pytest.mark.parametrize("n_bins", [4, 8])
@pytest.mark.parametrize("index", range(4))
def test_log_histogram_counts_points_on_edges_in_the_bin_above(
    index: int, n_bins: int, unit_cube: bool
) -> None:
    design = _edge_designs()[index]
    records = charts.histogram_records(design, 0, n_bins, unit_cube=unit_cube)
    assert [r["count"] for r in records] == [8 // n_bins] * n_bins
    # Each bar holds the points in [start, end) of the shown real edges.
    real = charts.histogram_records(design, 0, n_bins)
    values = design.points[:, 0]
    for b, record in enumerate(real):
        start, end = float(record["start"]), float(record["end"])
        inside = (values >= start) & ((values < end) | (b == n_bins - 1))
        assert np.count_nonzero(inside) == record["count"]


def test_log_histogram_regression_of_the_unscrambled_sobol_edge_point() -> None:
    design = _edge_designs()[0]
    # Before the fix, the point at unit coordinate 0.75 (normalized back to
    # 0.7499999999999999) fell into the third bin: [2, 2, 3, 1].
    records = charts.histogram_records(design, 0, 4)
    assert [r["count"] for r in records] == [2, 2, 2, 2]


@pytest.mark.parametrize("unit_cube", [False, True])
@pytest.mark.parametrize("index", range(4))
def test_log_strata_table_counts_points_on_edges_in_the_stratum_above(
    index: int, unit_cube: bool
) -> None:
    table = charts.strata_table(_edge_designs()[index], [0], unit_cube=unit_cube)
    assert (table["one point"], table["empty"], table["several points"]) == (
        [8],
        [0],
        [0],
    )


def test_log_strata_table_counts_roles_on_edges() -> None:
    design = _edge_designs()[0]
    roles = ["existing"] * 4 + ["new"] * 4
    table = charts.strata_table(design, [0], roles=roles)
    assert table["one point"] == [8]
    assert table["with existing"] == [4] and table["with new"] == [4]


@pytest.mark.parametrize("unit_cube", [False, True])
def test_log_comparison_histograms_count_edges_in_the_bin_above(
    unit_cube: bool,
) -> None:
    sobol = api.SobolConfig(scramble=False)
    design = api.sample(16, LOG_ONLY, "sobol", config=sobol, seed=0)
    spec = charts.comparison_spec([design, design], (0,), unit_cube=unit_cube)
    for panel in spec["vconcat"][0]["hconcat"]:
        counts = [r["count"] for r in panel["data"]["values"]]
        assert len(set(counts)) == 1 and sum(counts) == 16


def test_comparison_uses_log_axes() -> None:
    designs = [api.sample(8, SPACE, method, seed=0) for method in ("lhs", "sobol")]
    log_scale = {"type": "log", "domain": [1e4, 1e8], "nice": False}
    single = charts.comparison_spec(designs, (0,))
    panels = single["vconcat"][0]["hconcat"]
    assert [panel["encoding"]["x"]["scale"] for panel in panels] == [log_scale] * 2
    pair = charts.comparison_spec(designs, (1, 0))
    panel = pair["vconcat"][0]["hconcat"][0]
    assert panel["encoding"]["y"]["scale"] == log_scale
    assert "type" not in panel["encoding"]["x"]["scale"]
    unit = charts.comparison_spec(designs, (0,), unit_cube=True)
    assert "type" not in unit["vconcat"][0]["hconcat"][0]["encoding"]["x"]["scale"]


def test_nearest_neighbor_distances_use_log_coordinates() -> None:
    # A log space without other kinds: unit-cube distances.
    space = api.Space.from_parameters((LOG,))
    design = api.sample(3, space, "sobol", seed=0)
    spec = charts.nearest_neighbor_spec(design)
    assert spec is not None
    expected = charts.nearest_neighbor_distances(space.to_unit_cube(design.points))
    distances = [record["distance"] for record in spec["data"]["values"]]
    assert distances == expected.tolist()

    # A mixed space with a log column: the report's distance, log-normalized.
    mixed = api.Space.from_parameters((LOG, api.Categorical("c", ("a", "b"))))
    points = np.array([[1e4, 0], [1e6, 0], [1e8, 1]])
    coordinates = charts.mixed_distance_coordinates(mixed, points)
    assert coordinates[:, 0].tolist() == pytest.approx([0.0, 0.5, 1.0])
    distance = np.linalg.norm(coordinates[0] - coordinates[1])
    assert distance == pytest.approx(0.5)
    design = api.sample(6, mixed, "sobol", seed=0)
    nearest = charts.nearest_neighbor_distances(
        charts.mixed_distance_coordinates(mixed, design.points)
    )
    assert float(nearest.min()) == pytest.approx(api.evaluate(design).min_distance)


# --- catalogs ---------------------------------------------------------------------


def test_kind_help_explains_the_log_kind_in_both_languages() -> None:
    english = en.MESSAGES["sidebar.bounds.kind.help"]
    japanese = ja.MESSAGES["sidebar.bounds.kind.help"]
    assert "continuous-log" in english
    assert "orders of magnitude" in english and "positive" in english
    assert "continuous-log" in japanese
    assert "何桁" in japanese and "正の値" in japanese
    assert "six kinds" in en.MESSAGES["sidebar.bounds.help"]
    assert "6 種類" in ja.MESSAGES["sidebar.bounds.help"]


def test_kind_ids_are_ascii_identifiers() -> None:
    # The kind cells are pasted from spreadsheets and never translated.
    for kind in state.PARAMETER_KINDS:
        assert kind.isascii() and kind == kind.lower() and " " not in kind
