"""End-to-end tests of the GUI with mixed spaces, driven by ``AppTest``.

A mixed space is typed into the sidebar table (kind, bounds and comma-separated
levels) or loaded from a file. The designs, comparisons, augmentations and
selections made through the widgets must equal the library results, and
the tables show labels rather than codes.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import (
    APP_PATH,
    augmentation,
    candidates,
    comparison,
    runtime,
    selection,
    state,
)
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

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
REVERSED = api.Space.from_parameters(
    (
        *SPACE.parameters[:3],
        api.Categorical("solver", LABELS[::-1]),
        SPACE.parameters[4],
    )
)
MIDDLE_LEVEL = api.Space.from_parameters(
    (*SPACE.parameters[:2], api.Discrete("step", (0, 2, 3)), *SPACE.parameters[3:])
)
N_SAMPLES = 8


@pytest.fixture(autouse=True)
def _no_documentation_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DOCS_URL_ENV, raising=False)


@pytest.fixture
def media(monkeypatch: pytest.MonkeyPatch) -> list[MemoryMediaFileStorage]:
    """Record the in-memory media storage of each run, to read downloads."""
    storages: list[MemoryMediaFileStorage] = []

    class Recording(MemoryMediaFileStorage):
        def __init__(self, media_endpoint: str) -> None:
            super().__init__(media_endpoint)
            storages.append(self)

    monkeypatch.setattr(app_test, "MemoryMediaFileStorage", Recording)
    return storages


def _download_bytes(media: list[MemoryMediaFileStorage], button: Any) -> bytes:
    name = button.proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


def _space_json(space: api.Space, tmp_path: Path) -> bytes:
    path = tmp_path / "space.json"
    api.save_space(space, path)
    return path.read_bytes()


def _app(tmp_path: Path, space: api.Space = SPACE) -> AppTest:
    """Return the page with ``space`` loaded into the sidebar table."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.file_uploader(key="space:upload").upload(
        "space.json", _space_json(space, tmp_path), "application/json"
    ).run()
    app.number_input(key="n_samples").set_value(N_SAMPLES)
    app.text_input(key="seed").input("3").run()
    assert not app.exception
    assert _errors(app) == []
    return app


def _table_key(app: AppTest) -> str:
    return f"space:table:{app.session_state['space:version']}"


def _edit_table(app: AppTest, edits: dict[str, Any]) -> None:
    app.session_state[_table_key(app)] = {
        "edited_rows": {},
        "added_rows": [],
        "deleted_rows": [],
        **edits,
    }
    app.run()
    assert not app.exception


def _errors(app: AppTest) -> list[str]:
    return [error.value for error in app.error]


def _generate(app: AppTest) -> api.Design:
    app.button(key="generate").click().run()
    assert not app.exception
    assert _errors(app) == []
    design = app.session_state["design"]
    assert isinstance(design, api.Design)
    return design


def _chart_specs(element: Any) -> list[dict[str, Any]]:
    return [json.loads(chart.proto.spec) for chart in element.get("vega_lite_chart")]


# --- space editor -----------------------------------------------------------------


def test_loaded_mixed_space_fills_the_typed_table(tmp_path: Path) -> None:
    app = _app(tmp_path)
    assert app.session_state["space:rows"] == state.editor_rows(state.space_rows(SPACE))
    assert app.session_state["space:rows"]["kind"] == [
        "continuous",
        "integer",
        "discrete",
        "categorical",
        "boolean",
    ]
    assert _generate(app) == api.sample(N_SAMPLES, SPACE, "sobol", seed=3)


def test_kind_switch_clears_values_and_builds_the_space() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    version = app.session_state["space:version"]
    _edit_table(app, {"edited_rows": {1: {"kind": "categorical"}}})
    # A fresh editor shows the row without its bounds.
    assert app.session_state["space:version"] == version + 1
    rows = app.session_state["space:rows"]
    assert rows["kind"] == ["continuous", "categorical"]
    assert (rows["lower"], rows["upper"]) == ([0.0, None], [1.0, None])
    app.button(key="generate").click().run()
    assert _errors(app) == [
        "row 2: expected levels as comma-separated values such as a, b, c, got an "
        "empty cell"
    ]

    _edit_table(
        app,
        {
            "edited_rows": {1: {"levels": "lo, hi"}},
            "added_rows": [{"name": "x2", "kind": "boolean"}],
        },
    )
    assert app.session_state["space:version"] == version + 1  # nothing to clear
    app.text_input(key="seed").input("2").run()
    space = api.Space.from_parameters(
        (
            api.Continuous("x0", 0, 1),
            api.Categorical("x1", ("lo", "hi")),
            api.Boolean("x2"),
        )
    )
    assert _generate(app) == api.sample(state.DEFAULT_N_SAMPLES, space, "sobol", seed=2)

    # Back to continuous: the levels go, the bounds must be entered again.
    # (The editor keeps every edit since its base rows, as the browser does.)
    _edit_table(
        app,
        {
            "edited_rows": {1: {"levels": "lo, hi", "kind": "continuous"}},
            "added_rows": [{"name": "x2", "kind": "boolean"}],
        },
    )
    assert app.session_state["space:version"] == version + 2
    rows = app.session_state["space:rows"]
    assert rows["kind"] == ["continuous", "continuous", "boolean"]
    assert rows["levels"] == ["", "", ""]
    assert (rows["lower"][1], rows["upper"][1]) == (None, None)


@pytest.mark.parametrize(
    ("edit", "error", "fix"),
    [
        (
            {1: {"lower": 0.5}},
            "row 2: expected an integer for lower, got 0.5",
            {1: {"lower": 1.0}},
        ),
        (
            {2: {"levels": "[0, 1, 3]"}},
            "row 3: expected levels as comma-separated values such as 0, 0.5, 2, "
            "not a JSON array, got '[0, 1, 3]'",
            {2: {"levels": "0, 1, 3"}},
        ),
        (
            {3: {"levels": "a, a"}},
            "row 4: invalid labels for 'solver': expected unique names, got "
            "duplicates ['a']",
            {3: {"levels": "a, b, c"}},
        ),
        (
            {4: {"lower": 0.0}},
            "row 5: expected lower to be empty for a boolean parameter, got 0.0",
            {4: {"lower": None}},
        ),
    ],
)
def test_table_errors_name_the_row_and_column_until_corrected(
    tmp_path: Path, edit: dict[int, Any], error: str, fix: dict[int, Any]
) -> None:
    app = _app(tmp_path)
    _edit_table(app, {"edited_rows": edit})
    app.button(key="generate").click().run()
    assert not app.exception
    assert _errors(app) == [error]
    assert "design" not in app.session_state
    _edit_table(app, {"edited_rows": fix})
    assert _generate(app) == api.sample(N_SAMPLES, SPACE, "sobol", seed=3)


# --- generate -----------------------------------------------------------------------


def test_generated_design_shows_records_charts_and_downloads(
    tmp_path: Path, media: list[MemoryMediaFileStorage]
) -> None:
    app = _app(tmp_path)
    app.selectbox(key="method").set_value("maxpro").run()
    design = _generate(app)
    assert design == api.sample(N_SAMPLES, SPACE, "maxpro", seed=3)
    tab = app.tabs[0]
    points = tab.dataframe[0].value
    records = SPACE.to_records(design.points)
    assert list(points.columns) == list(SPACE.names)
    assert list(points["solver"]) == [r["solver"] for r in records]
    assert list(points["flag"]) == [r["flag"] for r in records]
    assert list(points["depth"]) == [r["depth"] for r in records]

    report = tab.dataframe[-1].value
    values = dict(zip(report["metric"], report["value"], strict=True))
    assert values["centered_discrepancy"] == "not applicable"
    assert values["min_distance"] == repr(api.evaluate(design).min_distance)
    assert values["numeric_min_distance"] == repr(
        api.evaluate(design).numeric_min_distance
    )
    assert "n_infeasible" not in values and "region_fraction" not in values
    captions = [caption.value for caption in tab.caption]
    assert (
        "Not applicable: `centered_discrepancy` is defined only for spaces whose "
        "dimensions are all continuous."
    ) in captions
    assert any("declaration order" in caption for caption in captions)
    # Only the three numeric dimensions are in the interval coverage table.
    strata = [frame.value for frame in tab.dataframe if "intervals" in frame.value]
    assert [list(table.iloc[:, 0]) for table in strata] == [["rate", "depth", "step"]]

    matrix, nearest = _chart_specs(tab)
    diagonal = [row["hconcat"][-1] for row in matrix["vconcat"]]
    assert [cell["mark"]["type"] for cell in diagonal] == [
        "rect",
        "rect",
        "rect",
        "bar",
        "bar",
    ]
    assert diagonal[3]["encoding"]["x"]["scale"] == {"domain": list(LABELS)}
    assert nearest["encoding"]["x"]["title"] == "nearest-neighbor distance (normalized)"

    downloads = {button.proto.label: button for button in tab.get("download_button")}
    path = tmp_path / "design.json"
    api.save_design(design, path)
    assert _download_bytes(media, downloads["Download result (JSON)"]) == (
        path.read_bytes()
    )
    api.save_points(design.points, path, space=SPACE)
    csv = _download_bytes(media, downloads["Download points (CSV)"])
    assert csv == path.read_bytes()
    assert csv.splitlines()[0] == b"rate,depth,step,solver,flag"


def test_unit_cube_coordinates_keep_levels(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _generate(app)
    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    assert not app.exception
    matrix = _chart_specs(app.tabs[0])[0]
    flag = matrix["vconcat"][4]["hconcat"][4]
    assert flag["encoding"]["x"]["scale"] == {"domain": ["false", "true"]}


# --- compare ------------------------------------------------------------------------


def _compare(app: AppTest) -> comparison.Comparison:
    app.button(key="compare_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["comparison"]
    assert isinstance(result, comparison.Comparison)
    return result


@pytest.mark.parametrize(
    ("edit", "changed"),
    [
        ({3: {"levels": "c, b, a"}}, REVERSED),
        ({2: {"levels": "0, 2, 3"}}, MIDDLE_LEVEL),
    ],
)
def test_comparison_is_not_reused_after_a_level_change(
    tmp_path: Path, edit: dict[int, Any], changed: api.Space
) -> None:
    app = _app(tmp_path)
    app.multiselect(key="compare:methods").set_value(["sobol", "lhs"]).run()
    first = _compare(app)
    tab = app.tabs[1]
    metrics = tab.dataframe[0].value
    assert list(metrics["centered_discrepancy ↓"]) == ["not applicable"] * 2
    captions = [caption.value for caption in tab.caption]
    assert any(caption.startswith("Not applicable:") for caption in captions)
    assert not any("Excluded" in caption for caption in captions)
    app.selectbox(key="compare:focus").set_value("Uniformity").run()
    captions = [caption.value for caption in app.tabs[1].caption]
    assert any(c.startswith("No focus metric is defined") for c in captions)
    cache = app.session_state["comparison_cache"]
    assert len(cache) == 2

    # Same names and bounds, other levels: the stored results are stale.
    _edit_table(app, {"edited_rows": edit})
    assert changed.names == SPACE.names
    assert np.array_equal(changed.bounds, SPACE.bounds)
    assert any(info.value.startswith("Inputs changed") for info in app.tabs[1].info)
    second = _compare(app)
    assert len(cache) == 4
    for old, new in zip(first.results, second.results, strict=True):
        assert new is not old
        assert new.design.space == changed
        assert new.design == api.sample(N_SAMPLES, changed, new.design.method, seed=3)
    (spec,) = _chart_specs(app.tabs[1])
    panel = spec["vconcat"][0]["hconcat"][0]
    assert panel["encoding"]["x"]["type"] == "quantitative"  # rate against depth


def test_comparison_plots_nominal_dimensions(tmp_path: Path) -> None:
    app = _app(tmp_path)
    app.multiselect(key="compare:methods").set_value(["sobol", "lhs"]).run()
    _compare(app)
    for x, y in ((3, 3), (0, 4)):
        app.selectbox(key="compare:x").set_value(x)
        app.selectbox(key="compare:y").set_value(y).run()
        assert not app.exception
        (spec,) = _chart_specs(app.tabs[1])
        panel = spec["vconcat"][0]["hconcat"][0]
        if x == y:
            assert panel["mark"]["type"] == "bar"
            assert panel["encoding"]["x"]["scale"] == {"domain": list(LABELS)}
        else:
            assert panel["encoding"]["y"]["scale"] == {"domain": ["false", "true"]}


# --- augment ------------------------------------------------------------------------


def _augment_tab(app: AppTest) -> Any:
    tab = app.tabs[2]
    assert tab.label == "Add points"
    return tab


def test_augment_takes_labels_in_the_points_table(tmp_path: Path) -> None:
    app = _app(tmp_path)
    key = f"augment:table:{app.session_state['augment:version']}"
    app.session_state[key] = {
        "edited_rows": {
            0: {"d0": 0.5, "d1": 2, "d2": 3.0, "d3": "c", "d4": True},
        },
        "added_rows": [{"d0": 0.25, "d1": 4, "d2": 0.0, "d3": "a", "d4": False}],
        "deleted_rows": [],
    }
    app.number_input(key="augment:n_new").set_value(4).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    existing = SPACE.from_records(
        [
            {"rate": 0.5, "depth": 2, "step": 3.0, "solver": "c", "flag": True},
            {"rate": 0.25, "depth": 4, "step": 0.0, "solver": "a", "flag": False},
        ]
    )
    result = app.session_state["augment_result"]
    assert result.design == api.augment(existing, 4, SPACE, "maxpro", seed=3)
    table = _augment_tab(app).dataframe[1].value
    assert list(table["solver"])[:2] == ["c", "a"]
    assert list(table["flag"])[:2] == [True, False]
    matrix, _ = _chart_specs(_augment_tab(app))
    flag = matrix["vconcat"][4]["hconcat"][4]
    assert flag["encoding"]["x"]["scale"] == {"domain": ["false", "true"]}
    assert flag["encoding"]["color"]["field"] == "bar"  # stacked by role

    # Reversing the categories keeps the labels of the table, not the codes.
    _edit_table(app, {"edited_rows": {3: {"levels": "c, b, a"}}})
    assert any(
        info.value.startswith("Inputs changed") for info in _augment_tab(app).info
    )
    app.button(key="augment_run").click().run()
    assert _errors(app) == []
    again = app.session_state["augment_result"].design
    assert REVERSED.to_records(again.points[: len(existing)]) == SPACE.to_records(
        existing
    )


def test_augment_reports_an_invalid_label(tmp_path: Path) -> None:
    app = _app(tmp_path)
    key = f"augment:table:{app.session_state['augment:version']}"
    app.session_state[key] = {
        "edited_rows": {0: {"d0": 0.5, "d1": 2.5, "d2": 3.0, "d3": "c", "d4": True}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert "row 1: expected an integer for depth, got 2.5" in _errors(app)


@pytest.mark.parametrize("kind", ["csv", "json"])
def test_augment_reads_mixed_uploads(tmp_path: Path, kind: str) -> None:
    app = _app(tmp_path)
    design = api.sample(5, SPACE, "lhs", seed=1)
    data = state.points_csv(design) if kind == "csv" else state.design_json(design)
    app.file_uploader(key="augment:upload").upload(
        f"existing.{kind}", data, "text/csv"
    ).run()
    assert not app.exception
    assert _errors(app) == []
    rows = app.session_state["augment:rows"]
    assert rows["d3"] == [r["solver"] for r in SPACE.to_records(design.points)]
    app.button(key="augment_run").click().run()
    assert _errors(app) == []
    result = app.session_state["augment_result"]
    assert result.design == api.augment(design.points, 16, SPACE, "maxpro", seed=3)


def test_uploaded_design_of_other_levels_offers_its_space(tmp_path: Path) -> None:
    app = _app(tmp_path)
    design = api.sample(5, REVERSED, "lhs", seed=1)
    app.file_uploader(key="augment:upload").upload(
        "existing.json", state.design_json(design), "application/json"
    ).run()
    (error,) = _errors(app)
    assert "differs from the space in the sidebar: the design has parameters" in error
    app.button(key="augment:load_space").click().run()
    assert not app.exception
    assert app.session_state["space:rows"]["levels"][3] == "c, b, a"
    assert app.session_state["augment:rows"]["d3"] == [
        r["solver"] for r in REVERSED.to_records(design.points)
    ]


# --- select -------------------------------------------------------------------------


def _select(app: AppTest) -> selection.SelectResult:
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["select_result"]
    assert isinstance(result, selection.SelectResult)
    return result


def test_select_from_a_constrained_pool_updates_after_level_changes(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    app.radio(key="select:source").set_value(candidates.GENERATE).run()
    placeholder = app.text_area(key="select:constraints").placeholder
    assert placeholder.startswith("rate + depth <= 3\n# ")
    text = "solver == 'a' and not flag"
    app.text_area(key="select:constraints").input(text)
    app.number_input(key="select:n").set_value(4).run()
    result = _select(app)
    constraint = api.parse_constraint(text, SPACE)
    pool = api.feasible_candidates(SPACE, constraint, 40, seed=3)
    assert result.pool is not None
    assert np.array_equal(result.pool.points, pool.points)
    assert result.selection == api.select(pool.points, 4, space=SPACE)
    table = app.tabs[3].dataframe[1].value
    assert set(table["solver"]) == {"a"}
    assert set(table["flag"]) == {False}
    matrix, _ = _chart_specs(app.tabs[3])
    solver = matrix["vconcat"][3]["hconcat"][3]
    assert solver["encoding"]["x"]["scale"] == {"domain": list(LABELS)}

    _edit_table(app, {"edited_rows": {3: {"levels": "c, b, a"}}})
    assert any(info.value.startswith("Inputs changed") for info in app.tabs[3].info)
    again = _select(app)
    assert again.pool is not None
    assert again.pool.space == REVERSED
    expected = api.feasible_candidates(
        REVERSED, api.parse_constraint(text, REVERSED), 40, seed=3
    )
    assert np.array_equal(again.pool.points, expected.points)
    assert app.session_state["select:pool"][0].space == REVERSED


def test_select_from_uploaded_mixed_candidates(tmp_path: Path) -> None:
    app = _app(tmp_path)
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    pool = api.sample(30, SPACE, "sobol", seed=0)
    csv = state.points_csv(pool)
    app.file_uploader(key="select:candidates:upload").upload(
        "candidates.csv", csv, "text/csv"
    ).run()
    app.text_area(key="select:constraints").input("flag").run()
    app.number_input(key="select:n").set_value(3).run()
    result = _select(app)
    passed = np.flatnonzero(pool.points[:, 4] == 1)
    expected = api.select(pool.points[passed], 3, space=SPACE)
    assert result.selection.indices.tolist() == passed[expected.indices].tolist()
    assert selection.selected_csv(result.selection) == state.array_csv(
        expected.points, SPACE
    )

    # The candidates are read again with the reversed levels: the labels
    # stay, so the codes change.
    _edit_table(app, {"edited_rows": {3: {"levels": "c, b, a"}}})
    stored = app.session_state["select:candidates:read"]
    assert stored[2] == REVERSED
    assert REVERSED.to_records(stored[3][0]) == SPACE.to_records(pool.points)


# --- language -------------------------------------------------------------------------


def test_language_switch_keeps_kinds_and_translates_not_applicable(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path)
    _edit_table(app, {"edited_rows": {0: {"upper": 2.0}}})
    _generate(app)
    rows_before = app.session_state["space:rows"]
    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    rows = app.session_state["space:rows"]
    assert rows["kind"] == rows_before["kind"]
    assert rows["upper"][0] == 2.0  # pending edits are carried over
    report = app.tabs[0].dataframe[-1].value
    assert "対象外" in list(report.iloc[:, 1])
    assert any(caption.value.startswith("対象外:") for caption in app.tabs[0].caption)
    # Generating in Japanese uses the same space.
    space = api.Space.from_parameters(
        (api.Continuous("rate", 0, 2), *SPACE.parameters[1:])
    )
    assert _generate(app) == api.sample(N_SAMPLES, space, "sobol", seed=3)
    app.radio(key="language").set_value("en").run()
    app.run()
    assert not app.exception
    assert app.session_state["space:rows"]["kind"] == rows_before["kind"]
    report = app.tabs[0].dataframe[-1].value
    assert "not applicable" in list(report.iloc[:, 1])


# --- review regressions -------------------------------------------------------------


def test_generated_design_is_stale_after_a_level_reorder(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _generate(app)
    tab = app.tabs[0]
    assert len(tab.get("download_button")) == 2
    # Names and bounds stay the same; only the order of the categories changes.
    _edit_table(app, {"edited_rows": {3: {"levels": "c, b, a"}}})
    tab = app.tabs[0]
    assert len(tab.get("download_button")) == 0
    assert len(tab.dataframe) == 0
    assert [info.value for info in tab.info] == [
        "The space changed — press Generate to generate points for the current space."
    ]
    assert _generate(app) == api.sample(N_SAMPLES, REVERSED, "sobol", seed=3)
    assert len(app.tabs[0].get("download_button")) == 2


def test_generated_design_is_stale_after_a_kind_switch() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _generate(app)
    # Continuous spaces keep showing the last design, as before.
    _edit_table(app, {"edited_rows": {1: {"upper": 2.0}}})
    assert len(app.tabs[0].get("download_button")) == 2
    _edit_table(app, {"edited_rows": {1: {"upper": 2.0, "kind": "integer"}}})
    assert len(app.tabs[0].get("download_button")) == 0
    assert app.tabs[0].info[0].value.startswith("The space changed")


def _points_key(app: AppTest, prefix: str = "augment") -> str:
    return f"{prefix}:table:{app.session_state[f'{prefix}:version']}"


def test_point_editor_follows_a_kind_switch_through_an_invalid_space() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.session_state[_points_key(app)] = {
        "edited_rows": {0: {"d0": 0.5, "d1": 0.2}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert not app.exception
    # Categorical without levels: the space is invalid and the editor hidden.
    _edit_table(app, {"edited_rows": {1: {"kind": "categorical"}}})
    _edit_table(app, {"edited_rows": {1: {"levels": "large, small"}}})
    assert app.session_state["augment:rows"]["d1"] == [None]
    assert (
        "row 1: expected one of ('large', 'small') for x1, got 0.2; the cell was "
        "cleared" in _errors(app)
    )
    app.session_state[_points_key(app)] = {
        "edited_rows": {0: {"d1": "large"}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.number_input(key="augment:n_new").set_value(3).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    space = api.Space.from_parameters(
        (api.Continuous("x0", 0, 1), api.Categorical("x1", ("large", "small")))
    )
    existing = space.from_records([{"x0": 0.5, "x1": "large"}])
    result = app.session_state["augment_result"]
    assert np.array_equal(result.design.points[:1], existing)
    assert result.design.points.shape == (4, 2)


def test_point_editor_keeps_typed_values_while_a_dimension_is_missing(
    tmp_path: Path,
) -> None:
    space = api.Space.from_parameters(
        (
            api.Categorical("solver", LABELS),
            api.Boolean("flag"),
            api.Continuous("rate", 0, 1),
        )
    )
    app = _app(tmp_path, space)
    app.session_state[_points_key(app)] = {
        "edited_rows": {0: {"d0": "b", "d1": True, "d2": 0.2}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert not app.exception
    _edit_table(app, {"deleted_rows": [2]})
    assert any("have 3 column(s)" in w.value for w in app.warning)
    _edit_table(app, {})  # the next run keeps the typed rows as well
    assert app.session_state["augment:rows"] == {
        "d0": ["b"],
        "d1": [True],
        "d2": [0.2],
    }
    app.file_uploader(key="space:upload").upload(
        "space.json", _space_json(space, tmp_path), "application/json"
    ).run()
    assert not app.exception
    assert app.session_state["augment:rows"] == {
        "d0": ["b"],
        "d1": [True],
        "d2": [0.2],
    }
    assert _errors(app) == []


def test_kind_switch_folded_by_a_callback_clears_values() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.session_state[_table_key(app)] = {
        "edited_rows": {1: {"kind": "boolean"}},
        "added_rows": [],
        "deleted_rows": [],
    }
    # The language change folds the edits into the base rows.
    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    rows = app.session_state["space:rows"]
    assert rows["kind"] == ["continuous", "boolean"]
    assert (rows["lower"][1], rows["upper"][1]) == (None, None)
    assert _errors(app) == []
    space = api.Space.from_parameters((api.Continuous("x0", 0, 1), api.Boolean("x1")))
    app.text_input(key="seed").input("2").run()
    assert _generate(app) == api.sample(state.DEFAULT_N_SAMPLES, space, "sobol", seed=2)


def test_value_entered_after_a_kind_switch_is_reported() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    version = app.session_state["space:version"]
    _edit_table(app, {"edited_rows": {1: {"kind": "integer"}}})
    assert app.session_state["space:version"] == version  # nothing to clear
    _edit_table(app, {"edited_rows": {1: {"kind": "integer", "levels": "1"}}})
    assert app.session_state["space:version"] == version
    app.button(key="generate").click().run()
    assert any("row 2" in error and "levels" in error for error in _errors(app))

    # The same for a row added on an earlier run.
    _edit_table(
        app,
        {
            "edited_rows": {1: {"kind": "integer"}},
            "added_rows": [{"name": "x2", "kind": "boolean"}],
        },
    )
    _edit_table(
        app,
        {
            "edited_rows": {1: {"kind": "integer"}},
            "added_rows": [{"name": "x2", "kind": "boolean", "lower": 1.0}],
        },
    )
    assert app.session_state["space:version"] == version
    app.button(key="generate").click().run()
    assert any("row 3" in error and "lower" in error for error in _errors(app))


@pytest.mark.parametrize(
    ("n_samples", "reasons"),
    [
        (
            2,
            [
                "Not applicable with fewer than two dimensions: "
                "`projection_2d_min_distance`.",
                "Not applicable: `numeric_min_distance` needs both numeric and "
                "categorical or boolean parameters.",
            ],
        ),
        (
            1,
            [
                "Not applicable with fewer than two dimensions: "
                "`projection_2d_min_distance`.",
                "Not applicable with fewer than two points: `min_distance`, "
                "`maxpro_criterion`.",
                "Not applicable: `numeric_min_distance` needs both numeric and "
                "categorical or boolean parameters.",
            ],
        ),
    ],
)
def test_metrics_of_a_single_boolean_say_why_they_are_not_applicable(
    tmp_path: Path, n_samples: int, reasons: list[str]
) -> None:
    flag = api.Space.from_parameters((api.Boolean("flag"),))
    app = _app(tmp_path, flag)
    app.number_input(key="n_samples").set_value(n_samples).run()
    _generate(app)
    report = app.tabs[0].dataframe[-1].value
    values = dict(zip(report.iloc[:, 0], report.iloc[:, 1], strict=True))
    assert "None" not in values.values()
    assert values["projection_2d_min_distance"] == "not applicable"
    captions = [caption.value for caption in app.tabs[0].caption]
    for reason in reasons:
        assert reason in captions

    app.multiselect(key="compare:methods").set_value(["sobol", "lhs"]).run()
    _compare(app)
    tab = app.tabs[1]
    captions = [caption.value for caption in tab.caption]
    assert not any("undefined for some method" in caption for caption in captions)
    for reason in reasons:
        assert reason in captions
    table = tab.dataframe[0].value
    assert not any(
        value is None or value == "None" for value in table.to_numpy().ravel()
    )

    app.radio(key="language").set_value("ja").run()
    captions = [caption.value for caption in app.tabs[0].caption]
    assert (
        "対象外: `projection_2d_min_distance` には 2 次元以上が必要です。" in captions
    )
    assert (
        "対象外: `numeric_min_distance` には、数値のパラメータとカテゴリ・真偽値の"
        "パラメータの両方が必要です。"
    ) in captions


def test_point_editor_converts_integers_to_fractional_levels() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _edit_table(app, {"edited_rows": {1: {"kind": "integer"}}})
    app.session_state[_points_key(app)] = {
        "edited_rows": {0: {"d0": 0.25, "d1": 1}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert not app.exception
    # Discrete without levels: the invalid space folds the edits as integers.
    _edit_table(app, {"edited_rows": {1: {"kind": "discrete"}}})
    assert app.session_state["augment:rows"]["d1"] == [1]
    # 1 == 1.0: the discrete column must still get float cells, so that a
    # fractional level is not truncated by an integer editor column.
    _edit_table(app, {"edited_rows": {1: {"kind": "discrete", "levels": "0, 0.5, 1"}}})
    assert [type(cell) for cell in app.session_state["augment:rows"]["d1"]] == [float]
    app.session_state[_points_key(app)] = {
        "edited_rows": {0: {"d0": 0.25, "d1": 0.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.number_input(key="augment:n_new").set_value(3).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["augment_result"]
    assert result.design.points[0].tolist() == [0.25, 0.5]


def _upload_existing(app: AppTest, design: api.Design, prefix: str) -> None:
    """Upload ``design`` as existing points of ``prefix`` and load its space."""
    app.file_uploader(key=f"{prefix}:upload").upload(
        "existing.json", state.design_json(design), "application/json"
    ).run()
    app.button(key=f"{prefix}:load_space").click().run()
    assert not app.exception


@pytest.mark.parametrize("prefix", ["augment", "select:existing"])
def test_loading_the_space_of_mixed_points_keeps_them(prefix: str) -> None:
    space = api.Space.from_parameters(
        (api.Boolean("flag"), api.Categorical("solver", LABELS))
    )
    design = api.sample(4, space, "lhs", seed=1)
    records = space.to_records(design.points)
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _upload_existing(app, design, prefix)
    rows = app.session_state[f"{prefix}:rows"]
    assert rows == {
        "d0": [r["flag"] for r in records],
        "d1": [r["solver"] for r in records],
    }
    assert _errors(app) == []
    app.text_input(key="seed").input("3").run()
    if prefix == "augment":
        # Six combinations: two remain.
        app.number_input(key="augment:n_new").set_value(2).run()
        app.button(key="augment_run").click().run()
        assert not app.exception
        assert _errors(app) == []
        result = app.session_state["augment_result"]
        assert result.design == api.augment(design.points, 2, space, "maxpro", seed=3)
    else:
        # Six combinations: select from all of them.
        pool = space.from_records(
            [{"flag": f, "solver": s} for f in (False, True) for s in LABELS]
        )
        app.radio(key="select:source").set_value(candidates.UPLOAD).run()
        app.file_uploader(key="select:candidates:upload").upload(
            "candidates.csv", state.array_csv(pool, space), "text/csv"
        ).run()
        app.number_input(key="select:n").set_value(2).run()
        app.button(key="select_run").click().run()
        assert not app.exception
        assert _errors(app) == []
        result = app.session_state["select_result"]
        assert result.combined.n_existing == 4
        assert np.array_equal(result.combined.points[:4], design.points)


def test_mixed_space_upload_fills_the_table(tmp_path: Path) -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.file_uploader(key="space:upload").upload(
        "space.json", _space_json(SPACE, tmp_path), "application/json"
    ).run()
    assert not app.exception
    assert (
        state.parse_bounds_rows(state.table_rows(app.session_state["space:rows"]))
        == SPACE
    )


def test_loaded_levels_show_as_comma_text_and_can_be_edited(tmp_path: Path) -> None:
    space = api.Space.from_parameters(
        (
            api.Discrete("step", (0, 0.5, 2)),
            api.Categorical("tool", ("低", "a, b", '12" pipe', " x ")),
        )
    )
    app = _app(tmp_path, space)
    rows = app.session_state["space:rows"]
    assert rows["levels"] == ["0, 0.5, 2", '低, "a, b", "12"" pipe", " x "']
    # Pasting the cells back unchanged keeps the space and its version.
    version = app.session_state["space:version"]
    _edit_table(app, {"edited_rows": {0: {"levels": rows["levels"][0]}}})
    _edit_table(app, {"edited_rows": {1: {"levels": rows["levels"][1]}}})
    assert app.session_state["space:version"] == version
    assert _generate(app) == api.sample(N_SAMPLES, space, "sobol", seed=3)
    # An edited cell builds the edited space.
    _edit_table(
        app, {"edited_rows": {0: {"levels": "0, 1, 3"}, 1: {"levels": '"a, b", 高, c'}}}
    )
    edited = api.Space.from_parameters(
        (
            api.Discrete("step", (0, 1, 3)),
            api.Categorical("tool", ("a, b", "高", "c")),
        )
    )
    assert _generate(app) == api.sample(N_SAMPLES, edited, "sobol", seed=3)
    # JSON is no longer accepted.
    _edit_table(app, {"edited_rows": {1: {"levels": '["a", "b"]'}}})
    app.button(key="generate").click().run()
    assert _errors(app) == [
        "row 2: expected levels as comma-separated values such as a, b, c, not a "
        """JSON array, got '["a", "b"]' (to keep the brackets in labels, quote """
        'the first one, such as "[low", high])'
    ]


def test_mixed_space_download_matches_save_space_and_loads_back(
    tmp_path: Path, media: list[MemoryMediaFileStorage]
) -> None:
    app = _app(tmp_path)
    (button,) = [
        b for b in app.sidebar.get("download_button") if b.key == "space:download"
    ]
    assert not button.proto.disabled
    data = _download_bytes(media, button)
    # Schema version 2, exactly as the library writes it.
    assert data == _space_json(SPACE, tmp_path)
    assert json.loads(data)["schema_version"] == 2
    expected = api.sample(N_SAMPLES, SPACE, "lhs", seed=3)

    # Loaded back into a fresh page, the file gives the same table and points.
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.file_uploader(key="space:upload").upload(
        "space.json", data, "application/json"
    ).run()
    assert not app.exception
    assert (
        state.parse_bounds_rows(state.table_rows(app.session_state["space:rows"]))
        == SPACE
    )
    app.number_input(key="n_samples").set_value(N_SAMPLES)
    app.text_input(key="seed").input("3")
    app.selectbox(key="method").set_value("lhs").run()
    assert _generate(app) == expected


def test_bound_change_keeps_the_labels_of_the_points(tmp_path: Path) -> None:
    space = api.Space.from_parameters(
        (api.Continuous("x0", 0, 1), api.Categorical("x1", LABELS))
    )
    design = api.sample(4, space, "lhs", seed=1)
    labels = [r["x1"] for r in space.to_records(design.points)]
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _upload_existing(app, design, "augment")
    version = app.session_state["augment:version"]
    _edit_table(app, {"edited_rows": {0: {"upper": 2.0}}})
    assert app.session_state["augment:rows"]["d1"] == labels
    assert app.session_state["augment:version"] == version
    assert _errors(app) == []
    app.text_input(key="seed").input("3").run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    wider = api.Space.from_parameters(
        (api.Continuous("x0", 0, 2), api.Categorical("x1", LABELS))
    )
    result = app.session_state["augment_result"]
    assert result.design == api.augment(
        design.points, state.DEFAULT_N_SAMPLES, wider, "maxpro", seed=3
    )


def test_empty_point_edits_do_not_reset_the_editor() -> None:
    space = api.Space.from_parameters(
        (api.Continuous("x0", 0, 1), api.Categorical("x1", LABELS))
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _upload_existing(app, api.sample(4, space, "lhs", seed=1), "augment")
    rows = app.session_state["augment:rows"]
    version = app.session_state["augment:version"]
    app.session_state[_points_key(app)] = {
        "edited_rows": {},
        "added_rows": [],
        "deleted_rows": [],
    }
    # A new column label folds the editor state, which holds no edit.
    _edit_table(app, {"edited_rows": {0: {"name": "rate"}}})
    assert app.session_state["augment:version"] == version
    assert app.session_state["augment:rows"] == rows


@pytest.mark.parametrize(
    "edits",
    [
        [{1: {"kind": "integer"}}, {1: {"kind": "integer", "upper": 1.5}}],
        [{1: {"kind": "categorical"}}],
    ],
)
def test_generated_design_stays_stale_while_a_mixed_space_is_invalid(
    edits: list[dict[int, dict[str, Any]]],
) -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _generate(app)
    for edit in edits[:-1]:
        # A valid integer space: Generate samples it.
        _edit_table(app, {"edited_rows": edit})
        assert len(app.tabs[0].get("download_button")) == 0
        assert app.tabs[0].info[0].value.startswith("The space changed")
    _edit_table(app, {"edited_rows": edits[-1]})
    assert len(app.tabs[0].get("download_button")) == 0
    assert len(app.tabs[0].dataframe) == 0
    # Pressing Generate would not help: the bounds are what to fix.
    assert [info.value for info in app.tabs[0].info] == [
        "Fix the parameters in the sidebar first."
    ]


def test_generated_continuous_design_stays_while_continuous_bounds_are_invalid() -> (
    None
):
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _generate(app)
    _edit_table(app, {"edited_rows": {1: {"upper": -1.0}}})
    assert len(app.tabs[0].get("download_button")) == 2


def _runtime_warnings(tab: Any) -> list[str]:
    return [w.value for w in tab.warning if "MaxPro may take" in w.value]


def test_mixed_space_shows_maxpro_warning_where_continuous_does_not(
    tmp_path: Path,
) -> None:
    mixed = api.Space.from_parameters(
        (
            api.Continuous("c0", 0, 1),
            api.Continuous("c1", 0, 1),
            api.Integer("i0", 1, 20),
            api.Categorical("k0", LABELS),
            api.Boolean("b0"),
        )
    )
    continuous = api.Space(np.tile([0.0, 1.0], (mixed.n_dim, 1)))

    # Same size (500 points, 5 dimensions): all-continuous stays below 5 s,
    # mixed exceeds it and advises turning off continuous.
    cont_app = _app(tmp_path, continuous)
    cont_app.selectbox(key="method").set_value("maxpro").run()
    cont_app.number_input(key="n_samples").set_value(500).run()
    assert _runtime_warnings(cont_app.tabs[0]) == []

    mixed_app = _app(tmp_path, mixed)
    mixed_app.selectbox(key="method").set_value("maxpro").run()
    mixed_app.number_input(key="n_samples").set_value(500).run()
    warnings = _runtime_warnings(mixed_app.tabs[0])
    assert len(warnings) == 1
    assert "turn off continuous" in warnings[0]

    # Compare methods and Add points use the same mixed estimate.
    assert len(_runtime_warnings(mixed_app.tabs[1])) == 1
    mixed_app.number_input(key="augment:n_new").set_value(500).run()
    # Without valid existing points, Add points cannot run.
    assert _runtime_warnings(mixed_app.tabs[2]) == []
    mixed_app.session_state["augment:rows"] = augmentation.point_rows(
        mixed.bounds.mean(axis=1, keepdims=True).T.round(), mixed.n_dim, space=mixed
    )
    mixed_app.run()
    assert len(_runtime_warnings(mixed_app.tabs[2])) == 1

    # Turning off continuous drops the 500-point mixed estimate below 5 s.
    mixed_app.checkbox(key="config:maxpro:continuous").set_value(False).run()
    assert _runtime_warnings(mixed_app.tabs[0]) == []

    # Without continuous parameters, the warning does not suggest turning off
    # continuous even while the continuous checkbox stays checked.
    discrete_only = api.Space.from_parameters(
        (
            *(api.Integer(f"i{i}", 1, 20) for i in range(6)),
            *(api.Categorical(f"k{i}", LABELS) for i in range(3)),
            api.Boolean("b0"),
        )
    )
    discrete_app = _app(tmp_path, discrete_only)
    discrete_app.selectbox(key="method").set_value("maxpro").run()
    discrete_app.number_input(key="n_samples").set_value(500).run()
    discrete_warnings = _runtime_warnings(discrete_app.tabs[0])
    assert len(discrete_warnings) == 1
    assert "turn off continuous" not in discrete_warnings[0]
    assert "swap iterations" in discrete_warnings[0]


def test_augment_warning_counts_repeated_points_of_a_finite_space_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, int]] = []

    def record(*args: object, **kwargs: int) -> None:
        if "n_existing" in kwargs:
            calls.append((kwargs["n_existing"], kwargs["n_distinct_existing"]))

    monkeypatch.setattr(runtime, "maxpro_slow_estimate", record)
    points = [[3.0, 1.0], [3.0, 1.0], [5.0, 0.0]]
    for first, expected in (
        (api.Integer("n", 0, 9), (3, 2)),
        # A space with a continuous parameter never runs out of points.
        (api.Continuous("n", 0, 9), (3, 3)),
    ):
        space = api.Space.from_parameters((first, api.Boolean("b")))
        app = _app(tmp_path, space)
        app.session_state["augment:rows"] = augmentation.point_rows(
            points, 2, space=space
        )
        app.run()
        assert not app.exception
        assert calls[-1] == expected
