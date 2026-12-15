"""End-to-end tests of the Streamlit page driven by ``AppTest``.

The points generated through the widgets must equal :func:`optiseed.api.sample`
with the same inputs exactly (``np.array_equal``).
"""

import csv
import dataclasses
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from gui_bounds import set_bounds, space_section, tab_downloads
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import APP_PATH, charts, comparison, state
from optiseed.gui.documentation import BUILD_COMMAND
from optiseed.gui.launcher import DOCS_URL_ENV

# Generous: the first run imports Streamlit and SciPy, and CI runners on
# Windows and macOS can be slow.
TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200\nangle, 0, 0.001"
SPACE = api.Space(
    np.array([[-5.0, 5.0], [100.0, 200.0], [0.0, 0.001]]),
    ("width", "height", "angle"),
)
N_SAMPLES = 6

# Widget values (by field) for every method; MaxPro is kept small for speed.
CONFIG_WIDGETS: dict[str, dict[str, Any]] = {
    "sobol": {"scramble": False},
    "lhs": {"optimization": "None", "scramble": True},
    "gfp": {"candidate_ratio": 3},
    "best-candidate": {"candidates_per_point": 4},
    "maxpro": {"swap_iterations": 30, "continuous": True, "max_iterations": 10},
}
CONFIGS: dict[str, api.Config] = {
    "sobol": api.SobolConfig(scramble=False),
    "lhs": api.LHSConfig(optimization=None, scramble=True),
    "gfp": api.GFPConfig(candidate_ratio=3),
    "best-candidate": api.BestCandidateConfig(candidates_per_point=4),
    "maxpro": api.MaxProConfig(swap_iterations=30, max_iterations=10),
}


DOCS_URL = "http://127.0.0.1:8765/"


@pytest.fixture(autouse=True)
def _no_documentation_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the page as if no manual were served, unless a test sets the URL."""
    monkeypatch.delenv(DOCS_URL_ENV, raising=False)


def _app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    assert not app.exception
    return app


def _fill(
    app: AppTest,
    *,
    method: str,
    seed: str,
    bounds: str = BOUNDS_TEXT,
    n_samples: int = N_SAMPLES,
    config: dict[str, Any] | None = None,
) -> None:
    app.selectbox(key="method").set_value(method).run()
    app.number_input(key="n_samples").set_value(n_samples)
    set_bounds(app, bounds)
    app.text_input(key="seed").input(seed)
    for name, value in (config or {}).items():
        key = f"config:{method}:{name}"
        if name == "swap_iterations":
            app.checkbox(key=f"{key}:auto").set_value(False).run()
        if isinstance(value, bool):
            app.checkbox(key=key).set_value(value)
        elif isinstance(value, int):
            app.number_input(key=key).set_value(value)
        else:
            app.selectbox(key=key).set_value(value)
    app.run()


def _chart_specs(app: AppTest) -> list[dict[str, Any]]:
    # Streamlit moves inline data into separate datasets; only the spec stays.
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def _matrix_rows(app: AppTest) -> list[list[dict[str, Any]]]:
    matrix = _chart_specs(app)[0]
    return [row["hconcat"] for row in matrix["vconcat"]]


def _table_key(app: AppTest) -> str:
    return f"space:table:{app.session_state['space:version']}"


def _continuous_rows(
    name: list[str], lower: list[float | None], upper: list[float | None]
) -> dict[str, list[Any]]:
    """Return the base rows of a bounds table of continuous dimensions."""
    return {
        "name": name,
        "kind": ["continuous"] * len(name),
        "lower": lower,
        "upper": upper,
        "levels": [""] * len(name),
    }


def _table(app: AppTest) -> dict[str, list[Any]]:
    """Return the base rows of the visible bounds table editor."""
    assert len(space_section(app).data_editor) == 1
    rows = app.session_state["space:rows"]
    assert isinstance(rows, dict)
    return rows


def _generate(app: AppTest) -> api.Design:
    app.button(key="generate").click().run()
    assert not app.exception
    assert [error.value for error in app.error] == []
    design = app.session_state["design"]
    assert isinstance(design, api.Design)
    return design


def _generate_tab(app: AppTest) -> Any:
    tab = app.tabs[0]
    assert tab.label == "Generate"
    return tab


@pytest.mark.parametrize("method", api.list_methods())
@pytest.mark.parametrize("seed", [0, 2**53 + 1, 2**63 - 1])
def test_generated_points_match_api(method: Any, seed: int) -> None:
    app = _app()
    _fill(app, method=method, seed=str(seed), config=CONFIG_WIDGETS[method])
    design = _generate(app)

    expected = api.sample(N_SAMPLES, SPACE, method, config=CONFIGS[method], seed=seed)
    assert np.array_equal(design.points, expected.points)
    assert design == expected
    assert any(str(seed) in element.value for element in app.markdown)


def test_maxpro_auto_swap_widget_sets_effective_budget() -> None:
    app = _app()
    _fill(app, method="maxpro", seed="7", n_samples=34, config={"continuous": False})
    key = "config:maxpro:swap_iterations"
    auto_key = f"{key}:auto"
    assert app.checkbox(key=auto_key).value is True
    assert app.number_input(key=key).proto.disabled
    design = _generate(app)
    assert design == api.sample(
        34,
        SPACE,
        "maxpro",
        config=api.MaxProConfig(swap_iterations=1020, continuous=False),
        seed=7,
    )

    app.checkbox(key=auto_key).set_value(False).run()
    assert not app.number_input(key=key).proto.disabled
    app.number_input(key=key).set_value(30).run()
    assert _generate(app).config == api.MaxProConfig(
        swap_iterations=30, continuous=False
    )
    app.checkbox(key=auto_key).set_value(True).run()
    assert app.number_input(key=key).proto.disabled
    assert _generate(app) == design


@pytest.mark.parametrize("method", ["sobol", "gfp", "best-candidate"])
def test_default_config_matches_api(method: Any) -> None:
    app = _app()
    _fill(app, method=method, seed="12345")
    design = _generate(app)

    expected = api.sample(N_SAMPLES, SPACE, method, seed=12345)
    assert np.array_equal(design.points, expected.points)
    assert design.config == api.make_config(method)


def test_blank_seed_records_reproducible_effective_seed() -> None:
    app = _app()
    _fill(app, method="lhs", seed="  ", n_samples=5)
    design = _generate(app)

    assert any(f"`{design.seed}`" in element.value for element in app.markdown)
    again = api.sample(5, design.space, "lhs", config=design.config, seed=design.seed)
    assert np.array_equal(design.points, again.points)


def test_unnamed_bounds_use_default_names() -> None:
    app = _app()
    _fill(app, method="sobol", seed="1", bounds="0, 1\n-5, 5", n_samples=4)
    design = _generate(app)
    assert design.space == api.Space(np.array([[0.0, 1.0], [-5.0, 5.0]]))


@pytest.mark.parametrize(
    ("seed", "bounds", "message"),
    [
        ("-1", BOUNDS_TEXT, "decimal integer"),
        (str(2**63), BOUNDS_TEXT, "below 2**63"),
        ("1.5", BOUNDS_TEXT, "decimal integer"),
        ("0", "1, 0", "lower < upper"),
        ("0", "a, 0, 1\n0, 1", "on every row or on none"),
        ("0", "", "at least one row"),
    ],
)
def test_invalid_input_shows_error(seed: str, bounds: str, message: str) -> None:
    app = _app()
    _fill(app, method="sobol", seed=seed, bounds=bounds)
    app.button(key="generate").click().run()

    assert not app.exception
    errors = [error.value for error in app.error]
    assert len(errors) == 1
    assert message in errors[0]
    assert "design" not in app.session_state


def test_failed_generate_hides_previous_design() -> None:
    app = _app()
    _fill(app, method="sobol", seed="7")
    _generate(app)
    app.text_input(key="seed").input("bad").run()
    app.button(key="generate").click().run()
    assert not app.exception
    assert len(app.error) == 1
    assert "design" not in app.session_state
    assert len(tab_downloads(app)) == 0


def test_page_shows_report_plot_and_downloads() -> None:
    app = _app()
    assert len(app.info) == 1  # prompt before the first design
    _fill(app, method="lhs", seed="3", n_samples=8)
    design = _generate(app)

    # Points, strata occupancy and quality report.
    assert len(_generate_tab(app).dataframe) == 3
    assert len(_generate_tab(app).get("download_button")) == 2
    assert len(app.info) == 0

    # Scatter-plot matrix and nearest-neighbor histogram.
    assert len(_chart_specs(app)) == 2
    assert [len(row) for row in _matrix_rows(app)] == [1, 2, 3]
    # At most six dimensions: all shown, without a dimension picker.
    assert len(_generate_tab(app).multiselect) == 0
    # Eight points: the target of five bins moves to the divisor 4.
    starts = [bar["start"] for bar in _matrix_rows(app)[1][1]["data"]["values"]]
    assert starts == pytest.approx([100.0 + 25.0 * k for k in range(4)])

    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    assert not app.exception
    starts = [bar["start"] for bar in _matrix_rows(app)[1][1]["data"]["values"]]
    assert starts == pytest.approx([k / 4 for k in range(4)])
    # Changing other widgets keeps the last design on screen.
    assert app.session_state["design"] == design


def test_names_with_special_characters_plot_without_error() -> None:
    app = _app()
    bounds = "x:y, 0, 1\nlength [m], -5, 5"
    _fill(app, method="sobol", seed="0", bounds=bounds, n_samples=4)
    design = _generate(app)
    assert design.space.names == ("x:y", "length [m]")
    assert len(_generate_tab(app).dataframe) == 2
    assert len(_generate_tab(app).get("download_button")) == 2
    rows = _matrix_rows(app)
    assert rows[1][0]["encoding"]["x"]["axis"]["title"] == "x:y"
    assert rows[1][0]["encoding"]["y"]["axis"]["title"] == "length [m]"


def test_one_dimensional_design_shows_only_histograms() -> None:
    app = _app()
    _fill(app, method="sobol", seed="0", bounds="0, 1", n_samples=4)
    _generate(app)
    rows = _matrix_rows(app)
    assert len(rows) == 1 and len(rows[0]) == 1
    assert rows[0][0]["mark"]["type"] == "rect"
    assert len(_chart_specs(app)) == 2  # plus the nearest-neighbor histogram


def test_single_point_skips_nearest_neighbor_histogram() -> None:
    app = _app()
    _fill(app, method="sobol", seed="0", n_samples=1)
    _generate(app)
    assert len(_chart_specs(app)) == 1


def test_many_dimensions_let_the_user_pick_plotted_dimensions() -> None:
    app = _app()
    bounds = "\n".join(f"v{k}, 0, {k + 1}" for k in range(7))
    _fill(app, method="lhs", seed="5", bounds=bounds, n_samples=10)
    _generate(app)

    picker = app.multiselect(key="plot_dimensions")
    assert picker.value == list(range(6))
    assert picker.proto.max_selections == 6
    assert len(_matrix_rows(app)) == 6

    picker.set_value([6, 2]).run()
    assert not app.exception
    rows = _matrix_rows(app)
    assert [len(row) for row in rows] == [1, 2]
    # Sorted by dimension index; names appear only as axis titles.
    assert rows[1][0]["encoding"]["x"]["field"] == "d2"
    assert rows[1][0]["encoding"]["x"]["axis"]["title"] == "v2"
    assert rows[1][0]["encoding"]["y"]["axis"]["title"] == "v6"

    app.multiselect(key="plot_dimensions").set_value([]).run()
    assert not app.exception
    assert [info.value for info in app.info] == [
        "Choose at least one dimension to plot."
    ]
    assert len(_chart_specs(app)) == 1  # nearest-neighbor histogram only


def test_many_points_show_strata_table_and_scatter_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(charts, "SCATTER_MARK_BUDGET", 300)
    app = _app()
    _fill(app, method="lhs", seed="2", n_samples=120, config=CONFIG_WIDGETS["lhs"])
    design = _generate(app)

    # About sqrt(120) ~ 11 bins: the divisors 10 and 12 tie, the finer wins.
    bars = _matrix_rows(app)[0][0]["data"]["values"]
    assert sum(bar["count"] for bar in bars) == 120
    assert bars[0]["end"] - bars[0]["start"] == pytest.approx(10.0 / 12)
    captions = [caption.value for caption in app.caption]
    assert any("12 equal-width bins" in text for text in captions)
    assert "Showing 100 of 120 points in scatter plots" in " ".join(captions)
    # Points, strata occupancy, quality report (dataframes have no test key).
    assert len(_generate_tab(app).dataframe) == 3
    strata = _generate_tab(app).dataframe[1].value
    assert list(strata["dimension"]) == list(design.space.names)
    assert list(strata["one point"]) == [120, 120, 120]
    assert list(strata["empty"]) == [0, 0, 0]


# --- bounds input ------------------------------------------------------------


def test_default_table_generates_default_space() -> None:
    app = _app()
    assert _table(app) == _continuous_rows(["x0", "x1"], [0.0, 0.0], [1.0, 1.0])
    assert len(app.sidebar.text_area) == 0
    app.text_input(key="seed").input("7").run()
    design = _generate(app)
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
    assert design == api.sample(state.DEFAULT_N_SAMPLES, space, "sobol", seed=7)


def test_table_edits_are_used() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"name": "width", "lower": -5.0, "upper": 5.0}},
        "added_rows": [{"name": "angle", "lower": 0.0, "upper": 0.001}, {}],
        "deleted_rows": [1],
    }
    app.number_input(key="n_samples").set_value(N_SAMPLES)
    app.text_input(key="seed").input("3").run()
    design = _generate(app)
    space = api.Space(np.array([[-5.0, 5.0], [0.0, 0.001]]), ("width", "angle"))
    assert design == api.sample(N_SAMPLES, space, "sobol", seed=3)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            {"upper": None},
            "row 2: expected a finite number for upper, got an empty cell",
        ),
        (
            {"name": "=x"},
            "expected names not starting with '=', '+', '-', '@', tab or "
            "carriage return, and no '=', '+', '-' or '@' after leading "
            "whitespace, quotes, ';', tab or a line break, got '=x'",
        ),
    ],
)
def test_table_errors_prevent_generation(edit: dict[str, object], message: str) -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {1: edit},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    app.button(key="generate").click().run()
    assert not app.exception
    assert [error.value for error in app.error] == [message]
    assert "design" not in app.session_state


def test_quick_fill_resets_table() -> None:
    app = _app()
    app.number_input(key="space:fill_n_dim").set_value(3)
    app.number_input(key="space:fill_lower").set_value(-2.5)
    app.number_input(key="space:fill_upper").set_value(4.0)
    app.button(key="space:fill").click().run()
    assert not app.exception
    assert _table(app) == _continuous_rows(
        ["x0", "x1", "x2"], [-2.5, -2.5, -2.5], [4.0, 4.0, 4.0]
    )
    app.text_input(key="seed").input("1").run()
    design = _generate(app)
    assert design.space == api.Space(np.full((3, 2), [-2.5, 4.0]))


def test_quick_fill_discards_previous_edits() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"lower": 0.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    app.button(key="space:fill").click().run()
    app.text_input(key="seed").input("1").run()
    design = _generate(app)
    assert design.space == api.Space(np.full((2, 2), [0.0, 1.0]))


@pytest.mark.parametrize("kind", ["space", "design"])
def test_file_load_replaces_table(tmp_path: Path, kind: str) -> None:
    path = tmp_path / f"{kind}.json"
    if kind == "space":
        api.save_space(SPACE, path)
    else:
        api.save_design(api.sample(3, SPACE, "lhs", seed=0), path)
    app = _app()
    set_bounds(app, "0, 1")
    app.run()
    app.file_uploader(key="space:upload").upload(
        path.name, path.read_bytes(), "application/json"
    ).run()
    assert not app.exception
    assert _table(app) == _continuous_rows(
        ["width", "height", "angle"], [-5.0, 100.0, 0.0], [5.0, 200.0, 0.001]
    )
    assert [success.value for success in app.success] == [
        f"Loaded 3 dimension(s) from {path.name}."
    ]
    app.number_input(key="n_samples").set_value(N_SAMPLES)
    app.text_input(key="seed").input("2").run()
    design = _generate(app)
    assert design == api.sample(N_SAMPLES, SPACE, "sobol", seed=2)


def test_invalid_file_shows_error_and_keeps_table() -> None:
    app = _app()
    before = _table(app)
    app.file_uploader(key="space:upload").upload(
        "bad.json", b'{"bounds": [[1, 0]]}', "application/json"
    ).run()
    assert not app.exception
    errors = [error.value for error in app.error]
    assert len(errors) == 1
    assert "invalid space in 'bad.json'" in errors[0]
    assert "lower < upper" in errors[0]
    assert _table(app) == before


def test_deleting_every_row_then_changing_language_keeps_table_usable() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {},
        "added_rows": [],
        "deleted_rows": [0, 1],
    }
    app.run()
    # A language change folds the edits into the table's base rows.
    app.radio(key="language").set_value("ja").run()
    app.radio(key="language").set_value("en").run()
    assert not app.exception
    assert _table(app) == _continuous_rows([""], [None], [None])
    app.button(key="generate").click().run()
    assert [error.value for error in app.error] == [
        "expected at least one row of bounds, got none"
    ]

    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"name": "w", "lower": -1.0, "upper": 1.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.text_input(key="seed").input("4").run()
    assert not app.exception
    design = _generate(app)
    space = api.Space(np.array([[-1.0, 1.0]]), ("w",))
    assert design == api.sample(state.DEFAULT_N_SAMPLES, space, "sobol", seed=4)


def test_uploaded_names_round_trip_to_generated_design(tmp_path: Path) -> None:
    space = api.Space(
        np.array([[0.0, 1.0], [-2.0, 2.0], [5.0, 6.0]]), (" x ", "a", " a")
    )
    path = tmp_path / "space.json"
    api.save_space(space, path)
    app = _app()
    app.file_uploader(key="space:upload").upload(
        path.name, path.read_bytes(), "application/json"
    ).run()
    assert not app.exception
    app.text_input(key="seed").input("6").run()
    design = _generate(app)
    assert design.space == space
    assert design == api.sample(state.DEFAULT_N_SAMPLES, space, "sobol", seed=6)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            b'{"bounds": [[0, 1]], "names": ["\\ud800"]}',
            "invalid space in 'odd.json': expected every name to be encodable as "
            "UTF-8, got '\\ud800'",
        ),
        (b"\xff", "expected UTF-8 text in 'odd.json', got 'utf-8' codec"),
    ],
)
def test_unreadable_upload_shows_error_and_keeps_table(
    data: bytes, message: str
) -> None:
    app = _app()
    before = _table(app)
    app.file_uploader(key="space:upload").upload(
        "odd.json", data, "application/json"
    ).run()
    assert not app.exception
    errors = [error.value for error in app.error]
    assert len(errors) == 1
    assert errors[0].startswith(message)
    assert "optiseed-gui-" not in errors[0]
    assert _table(app) == before
    app.text_input(key="seed").input("0").run()
    _generate(app)


def test_fractional_edit_after_integer_edits_and_language_change_is_kept() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"upper": 2}, 1: {"upper": 3}},
        "added_rows": [],
        "deleted_rows": [],
    }
    # A language change folds the integer edits into the base rows.
    app.radio(key="language").set_value("ja").run()
    app.radio(key="language").set_value("en").run()
    assert not app.exception
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"upper": 2.75}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.text_input(key="seed").input("7").run()
    assert not app.exception
    design = _generate(app)
    assert design.space.bounds[:, 1].tolist() == [2.75, 3.0]


def _space_download(app: AppTest) -> Any:
    (button,) = [
        b
        for b in space_section(app).get("download_button")
        if b.key == "space:download"
    ]
    return button


def _space_texts(app: AppTest, kind: str) -> list[str]:
    return [element.value for element in getattr(space_section(app), kind)]


def test_space_download_matches_save_space_and_loads_back(
    tmp_path: Path, media: list[MemoryMediaFileStorage]
) -> None:
    app = _app()
    set_bounds(app, BOUNDS_TEXT)
    app.run()
    button = _space_download(app)
    assert not button.proto.disabled
    assert button.proto.label == "Download space (JSON)"
    data = _download_bytes(media, button)
    path = tmp_path / "space.json"
    api.save_space(SPACE, path)
    assert data == path.read_bytes()
    assert api.load_space(path) == SPACE

    # The file loads back into the table through the uploader.
    app.button(key="space:fill").click().run()
    assert _table(app) == _continuous_rows(["x0", "x1"], [0.0, 0.0], [1.0, 1.0])
    app.file_uploader(key="space:upload").upload(
        "space.json", data, "application/json"
    ).run()
    assert not app.exception
    assert _table(app) == _continuous_rows(
        ["width", "height", "angle"], [-5.0, 100.0, 0.0], [5.0, 200.0, 0.001]
    )
    assert _download_bytes(media, _space_download(app)) == data
    app.number_input(key="n_samples").set_value(N_SAMPLES)
    app.text_input(key="seed").input("8").run()
    assert _generate(app) == api.sample(N_SAMPLES, SPACE, "sobol", seed=8)


def test_space_download_is_disabled_while_the_table_is_invalid() -> None:
    app = _app()
    assert not _space_download(app).proto.disabled
    app.session_state[_table_key(app)] = {
        "edited_rows": {1: {"lower": 2.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert not app.exception
    assert _space_download(app).proto.disabled
    assert (
        "The table is not a valid space yet: row 2: expected lower < upper, got "
        "lower=2.0 >= upper=1.0"
    ) in _space_texts(app, "caption")
    # The Generate tab points to the space section instead of asking to generate.
    assert [info.value for info in _generate_tab(app).info] == [
        "Fix the bounds in the search space first."
    ]
    # A failed Generate shows only its error.
    app.button(key="generate").click().run()
    assert [error.value for error in app.error] == [
        "row 2: expected lower < upper, got lower=2.0 >= upper=1.0"
    ]
    assert [info.value for info in _generate_tab(app).info] == []

    app.session_state[_table_key(app)] = {
        "edited_rows": {1: {"lower": 0.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert not _space_download(app).proto.disabled
    assert not any(
        text.startswith("The table is not a valid space")
        for text in _space_texts(app, "caption")
    )
    assert [info.value for info in _generate_tab(app).info] == [
        "Set the inputs and press Generate."
    ]


def test_space_section_is_above_the_tabs_and_open() -> None:
    app = _app()
    section = space_section(app)
    # Title, caption, then the section: before the tabs, out of the sidebar.
    assert app.main.children[2] is section
    assert section.proto.expanded
    # The number of points and the seed come first, side by side.
    assert [element.key for element in section.columns[0].number_input] == ["n_samples"]
    assert [element.key for element in section.columns[1].text_input] == ["seed"]
    assert len(section.data_editor) == 1
    # The sidebar keeps only the language selector and the manual's link.
    assert [element.key for element in app.sidebar.radio] == ["language"]
    assert len(app.sidebar.get("number_input")) == 0
    assert len(app.sidebar.text_input) == 0
    assert len(app.sidebar.data_editor) == 0


RUN_LABEL = " · 16 points · random seed"


@pytest.mark.parametrize(
    ("bounds", "label"),
    [
        ("a, 0, 1\nb, 0, 1", "Search space: 2 dimensions (a, b)"),
        ("a, 0, 1", "Search space: 1 dimension (a)"),
        ("0, 1\n0, 1\n0, 1", "Search space: 3 dimensions (x0, x1, x2)"),
        (
            "\n".join(f"d{dim}, 0, 1" for dim in range(8)),
            "Search space: 8 dimensions (d0, d1, d2, d3, d4, d5, …)",
        ),
        # Markdown in names is shown as it is.
        ("*a*, 0, 1\nb_c_, 0, 1", "Search space: 2 dimensions (\\*a\\*, b\\_c\\_)"),
    ],
)
def test_space_section_label_summarizes_the_space(bounds: str, label: str) -> None:
    app = _app()
    assert space_section(app).label == (
        "Search space: 2 dimensions (x0, x1)" + RUN_LABEL
    )
    assert not space_section(app).proto.icon
    set_bounds(app, bounds)
    app.run()
    assert not app.exception
    assert space_section(app).label == label + RUN_LABEL


@pytest.mark.parametrize(
    ("n_samples", "seed", "end"),
    [
        (12, "42", " · 12 points · seed 42"),
        (1, " 7 ", " · 1 point · seed 7"),
        (30, "", " · 30 points · random seed"),
        (30, "abc", " · 30 points · invalid seed"),
    ],
)
def test_space_section_label_gives_the_points_and_the_seed(
    n_samples: int, seed: str, end: str
) -> None:
    app = _app()
    app.number_input(key="n_samples").set_value(n_samples)
    app.text_input(key="seed").input(seed).run()
    assert not app.exception
    assert space_section(app).label == "Search space: 2 dimensions (x0, x1)" + end
    # An invalid seed does not mark the space invalid; Generate reports it.
    assert not space_section(app).proto.icon


def test_space_section_label_in_japanese() -> None:
    app = _app()
    app.radio(key="language").set_value("ja")
    app.number_input(key="n_samples").set_value(1)
    app.text_input(key="seed").input("42").run()
    # Japanese text uses full-width parentheses.
    names = "2 次元（x0, x1）"  # noqa: RUF001
    assert space_section(app).label == f"探索空間: {names} · 1 点 · シード 42"
    app.number_input(key="n_samples").set_value(30)
    app.text_input(key="seed").input("").run()
    assert space_section(app).label == f"探索空間: {names} · 30 点 · シードはランダム"
    set_bounds(app, "a, 1, 0")
    app.run()
    assert space_section(app).label == (
        "探索空間: まだ有効な空間ではありません · 30 点 · シードはランダム"
    )


def test_space_section_label_says_when_the_table_is_invalid() -> None:
    app = _app()
    set_bounds(app, "a, 1, 0")
    app.run()
    assert not app.exception
    section = space_section(app)
    assert section.label == "Search space: not a valid space yet" + RUN_LABEL
    assert section.proto.icon == ":material/error:"
    # Malformed edits make the label invalid too; the table reports them.
    app.session_state[_table_key(app)] = {"edited_rows": {"9": {"name": "x"}}}
    app.run()
    assert space_section(app).label == "Search space: not a valid space yet" + RUN_LABEL


@pytest.mark.parametrize(
    ("added_rows", "rows"),
    [
        # Bounds pasted at the name cell: "0", "1" (the 1 lands in kind and
        # is dropped).
        ([{"name": "0", "lower": None, "upper": None}], "3"),
        # A pasted header row, and a two-column paste below it.
        (
            [
                {"name": "name", "lower": None, "upper": None},
                {"name": "-1.5", "lower": 2.0, "upper": None},
            ],
            "3, 4",
        ),
    ],
)
def test_misaligned_paste_is_warned_about(
    added_rows: list[dict[str, Any]], rows: str
) -> None:
    app = _app()
    assert _space_texts(app, "warning") == []
    app.session_state[_table_key(app)] = {
        "edited_rows": {},
        "added_rows": added_rows,
        "deleted_rows": [],
    }
    app.run()
    assert not app.exception
    assert _space_texts(app, "warning") == [
        f"Row(s) {rows}: the name is a number or 'name', so a paste may be "
        "misaligned. Paste five columns (name, kind, lower, upper, levels) "
        "without a header row, starting at the first name cell."
    ]
    # A warning only: the validation error of the table is shown as well.
    assert _space_download(app).proto.disabled


def test_misaligned_paste_warning_does_not_block_a_valid_table() -> None:
    app = _app()
    set_bounds(app, "x1, 0, 1\n1e3, 0, 2")
    app.run()
    assert not app.exception
    assert _space_texts(app, "warning") == [
        "Row(s) 2: the name is a number or 'name', so a paste may be "
        "misaligned. Paste five columns (name, kind, lower, upper, levels) "
        "without a header row, starting at the first name cell."
    ]
    assert not _space_download(app).proto.disabled
    design = _generate(app)
    assert design.space.names == ("x1", "1e3")
    assert len(_generate_tab(app).get("download_button")) == 2


def test_ordinary_names_are_not_warned_about() -> None:
    app = _app()
    set_bounds(app, "x1, 0, 1\n1st, 0, 1\nangle 2, 0, 1\ninf, 0, 1")
    app.run()
    assert not app.exception
    assert _space_texts(app, "warning") == []
    assert not _space_download(app).proto.disabled


def test_app_path_points_to_bundled_page() -> None:
    assert APP_PATH == Path(api.__file__).parent / "gui" / "app.py"
    assert APP_PATH.is_file()


# --- documentation ---------------------------------------------------------


def _link_buttons(app: AppTest) -> dict[str | None, str]:
    return {button.key: button.proto.url for button in app.get("link_button")}


def test_documentation_links_follow_selected_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DOCS_URL_ENV, DOCS_URL.rstrip("/"))
    app = _app()
    assert _link_buttons(app) == {
        "docs:home": DOCS_URL + "index.html",
        "docs:method": DOCS_URL + "methods/sobol.html",
        "docs:augment:method": DOCS_URL + "methods/gfp.html",
        "docs:select": DOCS_URL + "select.html",
        "docs:select:constraints": DOCS_URL + "constraints.html",
    }
    app.selectbox(key="method").set_value("best-candidate").run()
    assert _link_buttons(app)["docs:method"] == (
        DOCS_URL + "methods/best-candidate.html"
    )
    app.selectbox(key="augment:method").set_value("maxpro").run()
    assert _link_buttons(app)["docs:augment:method"] == (
        DOCS_URL + "methods/maxpro.html"
    )


def test_served_manual_is_linked_from_the_sidebar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DOCS_URL_ENV, DOCS_URL)
    app = _app()
    sidebar_links = {
        button.key: button.proto.url for button in app.sidebar.get("link_button")
    }
    assert sidebar_links == {"docs:home": DOCS_URL + "index.html"}
    # The manual opens in a new browser tab; the page keeps its tabs.
    assert len(app.tabs) == 4
    assert len(app.sidebar.code) == 0
    assert app.get("iframe") == []


@pytest.mark.parametrize("value", [None, "file:///tmp/docs"])
def test_without_documentation_url_sidebar_shows_build_command(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv(DOCS_URL_ENV, value)
    app = _app()
    assert _link_buttons(app) == {}
    assert [code.value for code in app.sidebar.code] == [BUILD_COMMAND]
    assert any(
        "manual is not built" in caption.value for caption in app.sidebar.caption
    )
    assert len(app.warning) == 0
    assert len(app.tabs) == 4


# --- method comparison -------------------------------------------------------

COMPARED = ["sobol", "lhs", "maxpro"]


def _fill_comparison(
    app: AppTest,
    *,
    seed: str,
    methods: list[str] = COMPARED,
    bounds: str = BOUNDS_TEXT,
    n_samples: int = N_SAMPLES,
) -> None:
    app.number_input(key="n_samples").set_value(n_samples)
    set_bounds(app, bounds)
    app.text_input(key="seed").input(seed)
    app.multiselect(key="compare:methods").set_value(methods).run()
    for method in methods:
        for name, value in CONFIG_WIDGETS[method].items():
            key = f"compare:config:{method}:{name}"
            if name == "swap_iterations":
                app.checkbox(key=f"{key}:auto").set_value(False).run()
            if isinstance(value, bool):
                app.checkbox(key=key).set_value(value)
            elif isinstance(value, int):
                app.number_input(key=key).set_value(value)
            else:
                app.selectbox(key=key).set_value(value)
    app.run()
    assert not app.exception


def _compare(app: AppTest) -> Any:
    app.button(key="compare_run").click().run()
    assert not app.exception
    assert [error.value for error in app.error] == []
    return app.session_state["comparison"]


def _panels(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the panels of a comparison chart spec in display order."""
    return [panel for row in spec["vconcat"] for panel in row["hconcat"]]


def _compare_tab(app: AppTest) -> Any:
    tab = app.tabs[1]
    assert tab.label == "Compare methods"
    return tab


def test_tabs_share_the_space_section_inputs() -> None:
    app = _app()
    assert [tab.label for tab in app.tabs] == [
        "Generate",
        "Compare methods",
        "Augment",
        "Select",
    ]
    assert app.multiselect(key="compare:methods").value == api.list_methods()
    # Each method has its own config widgets, separate from the Generate tab.
    assert app.checkbox(key="compare:config:sobol:scramble").value is True
    assert app.checkbox(key="config:sobol:scramble").value is True
    assert "comparison" not in app.session_state


def test_comparison_matches_api_for_each_method() -> None:
    app = _app()
    _fill_comparison(app, seed="17")
    result = _compare(app)

    assert result.seed == 17 and not result.seed_drawn
    assert [r.method for r in result.results] == COMPARED
    for method_result in result.results:
        method = method_result.method
        expected = api.sample(N_SAMPLES, SPACE, method, config=CONFIGS[method], seed=17)
        assert np.array_equal(method_result.design.points, expected.points)
        assert method_result.design == expected
        assert method_result.report == api.evaluate(expected)

    tab = _compare_tab(app)
    assert any("`17`" in element.value for element in tab.markdown)
    table = tab.dataframe[0].value
    assert list(table["method"]) == COMPARED
    assert "covering_radius ↓" in table.columns
    assert "min_distance ↑" in table.columns
    assert "time [s]" in table.columns
    marked = [
        value for value in table["maxpro_criterion ↓"] if comparison.BEST_MARK in value
    ]
    assert len(marked) >= 1
    assert [button.proto.label for button in tab.get("download_button")] == [
        "Metrics (CSV)",
        "Summary (CSV)",
        "All (ZIP)",
        *(
            label
            for method in COMPARED
            for label in (f"{method} design (JSON)", f"{method} points (CSV)")
        ),
    ]

    # Small multiples: one scatter panel per method, dimensions 0 and 1.
    (spec,) = [json.loads(chart.proto.spec) for chart in tab.get("vega_lite_chart")]
    assert [panel["title"] for panel in _panels(spec)] == COMPARED
    assert _panels(spec)[0]["encoding"]["y"]["axis"]["title"] == "height"
    # The Generate tab is unaffected.
    assert "design" not in app.session_state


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
    """Return the content of a download button rendered by the last run."""
    name = button.proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


def test_comparison_downloads_match_library_writers(
    tmp_path: Path, media: list[MemoryMediaFileStorage]
) -> None:
    app = _app()
    methods = ["sobol", "lhs"]
    _fill_comparison(app, seed="5", methods=methods)
    result = _compare(app)
    downloads = {
        button.proto.label: button
        for button in _compare_tab(app).get("download_button")
    }
    keys = {button.key for button in downloads.values()}
    assert keys == {
        "compare_download_metrics",
        "compare_download_summary",
        "compare_download_zip",
        "compare_download:sobol",
        "compare_download:lhs",
        "compare_download_csv:sobol",
        "compare_download_csv:lhs",
    }

    archive = zipfile.ZipFile(
        io.BytesIO(_download_bytes(media, downloads["All (ZIP)"]))
    )
    assert archive.namelist() == [
        "metrics.csv",
        "summary.csv",
        "design-sobol.json",
        "points-sobol.csv",
        "design-lhs.json",
        "points-lhs.csv",
    ]
    metrics = _download_bytes(media, downloads["Metrics (CSV)"])
    assert metrics == comparison.metrics_csv(result)
    assert archive.read("metrics.csv") == metrics
    summary = _download_bytes(media, downloads["Summary (CSV)"])
    assert summary == comparison.summary_csv(result)
    assert archive.read("summary.csv") == summary
    for method_result in result.results:
        design = method_result.design
        method = design.method
        points = _download_bytes(media, downloads[f"{method} points (CSV)"])
        path = tmp_path / f"points-{method}.csv"
        api.save_points(design.points, path, space=design.space)
        assert points == path.read_bytes() == state.points_csv(design)
        assert archive.read(f"points-{method}.csv") == points
        design_bytes = _download_bytes(media, downloads[f"{method} design (JSON)"])
        assert archive.read(f"design-{method}.json") == design_bytes


def test_blank_seed_draws_one_shared_seed() -> None:
    app = _app()
    _fill_comparison(app, seed=" ", methods=["lhs", "gfp"])
    result = _compare(app)

    assert result.seed_drawn
    assert {r.design.seed for r in result.results} == {result.seed}
    for method_result in result.results:
        again = api.sample(
            N_SAMPLES,
            SPACE,
            method_result.method,
            config=method_result.design.config,
            seed=result.seed,
        )
        assert np.array_equal(method_result.design.points, again.points)
    assert any(
        f"`{result.seed}`" in element.value and "shared" in element.value
        for element in _compare_tab(app).markdown
    )


def test_changing_plot_options_does_not_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    _fill_comparison(app, seed="3", methods=["sobol", "gfp"])
    result = _compare(app)

    def no_sampling(*args: object, **kwargs: object) -> api.Design:
        raise AssertionError("plot options must not sample again")

    monkeypatch.setattr(api, "sample", no_sampling)
    app.selectbox(key="compare:x").set_value(2).run()
    app.radio(key="compare:coordinates").set_value("unit-cube").run()
    assert not app.exception
    assert app.session_state["comparison"] is result
    (spec,) = [
        json.loads(c.proto.spec) for c in _compare_tab(app).get("vega_lite_chart")
    ]
    assert _panels(spec)[0]["encoding"]["x"]["field"] == "d2"
    assert _panels(spec)[0]["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]

    # Same dimension twice: histograms of that dimension.
    app.selectbox(key="compare:y").set_value(2).run()
    (spec,) = [
        json.loads(c.proto.spec) for c in _compare_tab(app).get("vega_lite_chart")
    ]
    assert [panel["mark"]["type"] for panel in _panels(spec)] == ["rect", "rect"]

    # Pressing Compare again with the same inputs uses the cache.
    again = _compare(app)
    assert again == result


def test_one_dimensional_comparison_shows_histograms() -> None:
    app = _app()
    _fill_comparison(app, seed="0", methods=["sobol", "lhs"], bounds="0, 1")
    _compare(app)
    tab = _compare_tab(app)
    # No dimension pair to choose.
    assert not {"compare:x", "compare:y"} & {box.key for box in tab.selectbox}
    (spec,) = [json.loads(c.proto.spec) for c in tab.get("vega_lite_chart")]
    assert [panel["mark"]["type"] for panel in _panels(spec)] == ["rect", "rect"]


def test_comparison_shows_scatter_subset_caption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(charts, "SCATTER_MARK_BUDGET", 20)
    app = _app()
    _fill_comparison(app, seed="1", methods=["sobol", "lhs"], n_samples=16)
    _compare(app)
    captions = " ".join(caption.value for caption in _compare_tab(app).caption)
    assert "Showing 10 of 16 points" in captions


@pytest.mark.parametrize(
    ("seed", "bounds", "methods", "message"),
    [
        ("0", "1, 0", COMPARED, "lower < upper"),
        ("x", BOUNDS_TEXT, COMPARED, "decimal integer"),
        ("0", BOUNDS_TEXT, [], "at least one method"),
    ],
)
def test_invalid_comparison_input_shows_error(
    seed: str, bounds: str, methods: list[str], message: str
) -> None:
    app = _app()
    _fill_comparison(app, seed=seed, bounds=bounds, methods=methods)
    app.button(key="compare_run").click().run()
    assert not app.exception
    errors = [error.value for error in _compare_tab(app).error]
    assert len(errors) == 1
    assert message in errors[0]
    assert "comparison" not in app.session_state
    assert len(_compare_tab(app).get("progress")) == 0


def test_generate_and_compare_keep_separate_results() -> None:
    app = _app()
    _fill(app, method="lhs", seed="9", config=CONFIG_WIDGETS["lhs"])
    design = _generate(app)
    _fill_comparison(app, seed="9", methods=["lhs", "sobol"])
    result = _compare(app)
    assert result.results[0].design == design
    assert app.session_state["design"] == design
    # Generate tab: points, report; compare tab: metrics table.
    assert len(_generate_tab(app).dataframe) == 2
    assert len(_compare_tab(app).dataframe) == 1


def _compare_outputs(app: AppTest) -> tuple[int, int, int]:
    """Return the numbers of metric tables, charts and downloads of the tab."""
    tab = _compare_tab(app)
    return (
        len(tab.dataframe),
        len(tab.get("vega_lite_chart")),
        len(tab.get("download_button")),
    )


def _stale_message(app: AppTest) -> list[str]:
    return [
        info.value for info in _compare_tab(app).info if "Inputs changed" in info.value
    ]


def test_changed_bounds_hide_previous_comparison() -> None:
    app = _app()
    _fill_comparison(app, seed="2", methods=["sobol", "lhs"])
    _compare(app)
    assert _compare_outputs(app) == (1, 1, 7)
    assert _stale_message(app) == []

    set_bounds(app, "a, 0, 1\nb, 0, 1")

    app.run()
    assert not app.exception
    assert _compare_outputs(app) == (0, 0, 0)
    assert len(_stale_message(app)) == 1

    # Changing the bounds back shows the stored comparison again.
    set_bounds(app, BOUNDS_TEXT)
    app.run()
    assert _compare_outputs(app) == (1, 1, 7)

    set_bounds(app, "a, 0, 1\nb, 0, 1")

    app.run()
    result = _compare(app)
    assert result.results[0].design.space.n_dim == 2
    assert _compare_outputs(app) == (1, 1, 7)
    assert _stale_message(app) == []


def test_changed_config_or_seed_hides_previous_comparison() -> None:
    app = _app()
    _fill_comparison(app, seed="2", methods=["sobol", "lhs"])
    _compare(app)

    app.checkbox(key="compare:config:sobol:scramble").set_value(True).run()
    assert _compare_outputs(app) == (0, 0, 0)
    assert len(_stale_message(app)) == 1
    app.checkbox(key="compare:config:sobol:scramble").set_value(False).run()
    assert _compare_outputs(app) == (1, 1, 7)

    for change in ("seed", "n_samples", "methods"):
        if change == "seed":
            app.text_input(key="seed").input("3").run()
        elif change == "n_samples":
            app.number_input(key="n_samples").set_value(N_SAMPLES + 1).run()
        else:
            app.multiselect(key="compare:methods").set_value(["sobol"]).run()
        assert not app.exception
        assert _compare_outputs(app) == (0, 0, 0)
        assert len(_stale_message(app)) == 1
        _fill_comparison(app, seed="2", methods=["sobol", "lhs"])
        assert _compare_outputs(app) == (1, 1, 7)


def test_blank_seed_comparison_stays_current() -> None:
    app = _app()
    _fill_comparison(app, seed="", methods=["sobol", "lhs"])
    _compare(app)
    app.radio(key="compare:coordinates").set_value("unit-cube").run()
    assert _compare_outputs(app) == (1, 1, 7)
    assert _stale_message(app) == []


def test_failed_compare_clears_previous_comparison() -> None:
    app = _app()
    _fill_comparison(app, seed="2", methods=["sobol", "lhs"])
    _compare(app)

    app.text_input(key="seed").input("not a seed").run()
    # Invalid inputs alone hide the results.
    assert _compare_outputs(app) == (0, 0, 0)
    assert len(_stale_message(app)) == 1

    app.button(key="compare_run").click().run()
    assert not app.exception
    errors = [error.value for error in _compare_tab(app).error]
    assert len(errors) == 1 and "decimal integer" in errors[0]
    assert _compare_outputs(app) == (0, 0, 0)
    assert "comparison" not in app.session_state
    assert "comparison_request" not in app.session_state
    # The old result's download files are not kept in memory either.
    assert "comparison_files" not in app.session_state

    # The old results do not come back with the old inputs.
    app.text_input(key="seed").input("2").run()
    assert _compare_outputs(app) == (0, 0, 0)
    assert [c.value for c in _compare_tab(app).caption][-1] == (
        "Choose the methods and press Compare."
    )


def test_comparison_histograms_share_count_scale() -> None:
    app = _app()
    _fill_comparison(app, seed="17", methods=list(api.list_methods()), n_samples=32)
    result = _compare(app)
    app.selectbox(key="compare:y").set_value(0).run()
    assert not app.exception
    (spec,) = [
        json.loads(c.proto.spec) for c in _compare_tab(app).get("vega_lite_chart")
    ]
    n_bins = charts.histogram_bin_count(32, charts.COMPARISON_CELL)
    peaks = [
        max(int(bar["count"]) for bar in charts.histogram_records(r.design, 0, n_bins))
        for r in result.results
    ]
    assert len(set(peaks)) > 1  # the methods differ, so a shared scale matters
    domains = [panel["encoding"]["y"]["scale"]["domain"] for panel in _panels(spec)]
    assert domains == [[0, max(peaks)]] * len(api.list_methods())


def test_generate_report_is_not_recomputed_on_rerun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    _fill(app, method="sobol", seed="0", n_samples=4)
    design = _generate(app)
    report = api.evaluate(design)

    def no_evaluate(*args: object, **kwargs: object) -> api.QualityReport:
        raise AssertionError("reruns must not evaluate the design again")

    monkeypatch.setattr(api, "evaluate", no_evaluate)
    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    app.multiselect(key="compare:methods").set_value(["lhs"]).run()
    assert not app.exception
    assert app.session_state["design_report"][1] == report
    assert len(_generate_tab(app).dataframe) == 2


def test_repeats_input_defaults_to_one_and_reproduces_single_comparison() -> None:
    app = _app()
    repeats = app.number_input(key="compare:repeats")
    assert repeats.value == 1
    assert repeats.min == 1 and repeats.max == comparison.MAX_REPEATS
    _fill_comparison(app, seed="4", methods=["sobol", "lhs"])
    result = _compare(app)
    assert result.n_repeats == 1
    tab = _compare_tab(app)
    assert not any("Seeds of repeats" in element.value for element in tab.markdown)
    table = tab.dataframe[0].value
    assert list(table.columns[:3]) == ["method", "mean rank", "Pareto"]
    assert not any("±" in str(value) for value in table["min_distance ↑"])
    captions = " ".join(caption.value for caption in tab.caption)
    assert "relative to the compared methods only" in captions
    assert "repeat 1" not in captions


def test_two_repeats_name_the_single_derived_seed() -> None:
    app = _app()
    _fill_comparison(app, seed="4", methods=["sobol", "lhs"])
    app.number_input(key="compare:repeats").set_value(2).run()
    result = _compare(app)
    markdown = [element.value for element in _compare_tab(app).markdown]
    assert f"Seed of repeat 2 (derived): `{result.seeds[1]}`" in markdown
    assert not any("Seeds of repeats" in text for text in markdown)


def test_repeated_comparison_shows_means_assessment_and_downloads(
    media: list[MemoryMediaFileStorage],
) -> None:
    app = _app()
    _fill_comparison(app, seed="4", methods=["sobol", "lhs"])
    app.number_input(key="compare:repeats").set_value(3).run()
    result = _compare(app)
    assert result.n_repeats == 3
    assert result.seeds == comparison.repeat_seeds(4, 3)
    for method_result in result.results:
        method = method_result.method
        assert method_result.design == api.sample(
            N_SAMPLES, SPACE, method, config=CONFIGS[method], seed=4
        )

    tab = _compare_tab(app)
    assert any(
        "Seeds of repeats 2 to 3" in element.value
        and f"`{result.seeds[2]}`" in element.value
        for element in tab.markdown
    )
    table = tab.dataframe[0].value
    expected = comparison.metrics_table(result, comparison.assess(result))
    assert {column: list(table[column]) for column in table.columns} == expected
    assert all("±" in value for value in table["covering_radius ↓"])
    captions = " ".join(caption.value for caption in tab.caption)
    assert "means over 3 repeats" in captions
    assert "designs of repeat 1" in captions
    assert "no single method is best for every problem" in captions

    downloads = {b.proto.label: b for b in tab.get("download_button")}
    metrics = _download_bytes(media, downloads["Metrics (CSV)"])
    assert metrics == comparison.metrics_csv(result)
    assert len(metrics.decode().splitlines()) == 1 + 2 * 3
    assert _download_bytes(media, downloads["Summary (CSV)"]) == (
        comparison.summary_csv(result)
    )
    archive = zipfile.ZipFile(
        io.BytesIO(_download_bytes(media, downloads["All (ZIP)"]))
    )
    assert archive.read("design-lhs.json") == state.design_json(
        result.results[1].design
    )

    # Changing the focus recomputes the assessment and the summary only.
    app.selectbox(key="compare:focus").set_value("Uniformity").run()
    assert not app.exception
    assert app.session_state["comparison"] is result
    tab = _compare_tab(app)
    table = tab.dataframe[0].value
    uniformity = comparison.assess(result, "Uniformity")
    assert (
        list(table["mean rank"])
        == comparison.metrics_table(result, uniformity)["mean rank"]
    )
    downloads = {b.proto.label: b for b in tab.get("download_button")}
    summary = _download_bytes(media, downloads["Summary (CSV)"]).decode()
    assert summary == comparison.summary_csv(result, "Uniformity").decode()
    assert summary.splitlines()[1].endswith(",Uniformity")

    # Changing the repeats hides the result until Compare is pressed again.
    app.number_input(key="compare:repeats").set_value(2).run()
    assert _compare_outputs(app) == (0, 0, 0)
    assert len(_stale_message(app)) == 1


def test_comparison_caption_names_excluded_and_partial_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = iter(range(1000))
    evaluate = api.evaluate

    def flaky_evaluate(design: api.Design) -> api.QualityReport:
        report = evaluate(design)
        # Undefined in the first evaluation only (sobol, repeat 1).
        if next(calls) == 0:
            return dataclasses.replace(report, maxpro_criterion=None)
        return report

    monkeypatch.setattr(api, "evaluate", flaky_evaluate)
    app = _app()
    _fill_comparison(app, seed="8", methods=["sobol", "lhs"])
    app.number_input(key="compare:repeats").set_value(2).run()
    _compare(app)
    captions = " ".join(caption.value for caption in _compare_tab(app).caption)
    assert "Undefined because one or more repeats were undefined" in captions
    assert "`maxpro_criterion` for sobol" in captions
    assert "Excluded (undefined for some method): `maxpro_criterion`" in captions

    # A one-dimensional space has no projection_2d_min_distance; without
    # maxpro_criterion either, the Projection focus has nothing to assess.
    monkeypatch.setattr(
        api,
        "evaluate",
        lambda design: dataclasses.replace(evaluate(design), maxpro_criterion=None),
    )
    set_bounds(app, "a, 0, 1")
    app.run()
    _compare(app)
    app.selectbox(key="compare:focus").set_value("Projection").run()
    captions = " ".join(caption.value for caption in _compare_tab(app).caption)
    assert "No focus metric is defined for every method" in captions
    assert "mean rank" not in _compare_tab(app).dataframe[0].value.columns


def test_infinite_metric_in_repeats_does_not_crash() -> None:
    # Review reproduction: a nearly degenerate dimension makes the MaxPro
    # criterion of lhs infinite in both repeats.
    app = _app()
    _fill_comparison(
        app,
        seed="4",
        methods=["lhs"],
        bounds="1, 1.000000000000001\n0, 1",
        n_samples=8,
    )
    app.number_input(key="compare:repeats").set_value(2).run()
    result = _compare(app)
    assert {run[0].report.maxpro_criterion for run in result.runs} == {math.inf}
    table = _compare_tab(app).dataframe[0].value
    assert list(table["maxpro_criterion ↓"]) == ["inf"]
    assert all("±" in value for value in table["min_distance ↑"])


def test_infinite_and_finite_repeats_rank_infinity_worst(
    monkeypatch: pytest.MonkeyPatch, media: list[MemoryMediaFileStorage]
) -> None:
    evaluate = api.evaluate

    def infinite_lhs_first(design: api.Design) -> api.QualityReport:
        report = evaluate(design)
        if design.method == "lhs" and design.seed == 6:
            return dataclasses.replace(report, maxpro_criterion=math.inf)
        return report

    monkeypatch.setattr(api, "evaluate", infinite_lhs_first)
    app = _app()
    _fill_comparison(app, seed="6", methods=["sobol", "lhs"])
    app.number_input(key="compare:repeats").set_value(2).run()
    result = _compare(app)
    app.selectbox(key="compare:focus").set_value("Projection").run()
    lhs_values = [run[1].report.maxpro_criterion for run in result.runs]
    assert lhs_values[0] == math.inf and math.isfinite(lhs_values[1])
    tab = _compare_tab(app)
    table = tab.dataframe[0].value
    sobol_cell, lhs_cell = list(table["maxpro_criterion ↓"])
    assert lhs_cell == "inf"
    assert comparison.BEST_MARK in sobol_cell
    assessment = comparison.assess(result, "Projection")
    assert (
        list(table["mean rank"])
        == comparison.metrics_table(result, assessment)["mean rank"]
    )
    downloads = {b.proto.label: b for b in tab.get("download_button")}
    summary = _download_bytes(media, downloads["Summary (CSV)"]).decode()
    rows = list(csv.DictReader(io.StringIO(summary)))
    assert rows[1]["maxpro_criterion_mean"] == "inf"
    assert rows[1]["maxpro_criterion_sd"] == ""


def test_focus_change_reserializes_only_the_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, int] = {}

    def counting(module: Any, name: str) -> None:
        original = getattr(module, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls[name] = calls.get(name, 0) + 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    for module, name in (
        (state, "design_json"),
        (state, "points_csv"),
        (comparison, "metrics_csv"),
        (comparison, "summary_csv"),
    ):
        counting(module, name)
    app = _app()
    _fill_comparison(app, seed="3", methods=["sobol", "lhs"])
    _compare(app)
    expected = {"design_json": 2, "points_csv": 2, "metrics_csv": 1, "summary_csv": 1}
    assert calls == expected
    app.radio(key="compare:coordinates").set_value("unit-cube").run()
    assert calls == expected
    app.selectbox(key="compare:focus").set_value("Coverage").run()
    assert not app.exception
    assert calls == {**expected, "summary_csv": 2}
    app.selectbox(key="compare:focus").set_value("All metrics").run()
    assert calls == {**expected, "summary_csv": 3}


def test_focus_is_restored_when_the_results_are_shown_again() -> None:
    app = _app()
    _fill_comparison(app, seed="5", methods=["sobol", "lhs"])
    app.number_input(key="compare:repeats").set_value(2).run()
    result = _compare(app)
    app.selectbox(key="compare:focus").set_value("Uniformity").run()

    app.number_input(key="compare:repeats").set_value(3).run()
    assert _compare_outputs(app) == (0, 0, 0)
    app.number_input(key="compare:repeats").set_value(2).run()
    assert not app.exception
    assert _compare_outputs(app) == (1, 1, 7)
    assert app.session_state["comparison"] is result
    assert app.selectbox(key="compare:focus").value == "Uniformity"
    table = _compare_tab(app).dataframe[0].value
    uniformity = comparison.assess(result, "Uniformity")
    assert (
        list(table["mean rank"])
        == comparison.metrics_table(result, uniformity)["mean rank"]
    )


SIX_DIMENSIONS = "\n".join(f"x{i}, 0, 1" for i in range(6))


def _runtime_warnings(tab: Any) -> list[str]:
    return [w.value for w in tab.warning if "MaxPro may take" in w.value]


def test_generate_warns_before_a_slow_maxpro_run() -> None:
    app = _app()
    app.selectbox(key="method").set_value("maxpro").run()
    set_bounds(app, SIX_DIMENSIONS)
    app.run()
    tab = app.tabs[0]
    assert _runtime_warnings(tab) == []

    app.number_input(key="n_samples").set_value(1500).run()
    warnings = _runtime_warnings(app.tabs[0])
    assert len(warnings) == 1
    assert "varies by machine" in warnings[0]
    assert "turn off continuous" in warnings[0]
    # Other tabs only warn about their own MaxPro runs.
    assert _runtime_warnings(app.tabs[2]) == []

    # Without the continuous refinement the estimate drops below the threshold.
    app.checkbox(key="config:maxpro:continuous").set_value(False).run()
    assert _runtime_warnings(app.tabs[0]) == []

    app.checkbox(key="config:maxpro:continuous").set_value(True).run()
    app.selectbox(key="method").set_value("sobol").run()
    assert _runtime_warnings(app.tabs[0]) == []


def test_compare_warns_when_maxpro_is_selected_and_slow() -> None:
    app = _app()
    set_bounds(app, SIX_DIMENSIONS)
    app.run()
    assert _runtime_warnings(_compare_tab(app)) == []

    app.number_input(key="n_samples").set_value(1500).run()
    warnings = _runtime_warnings(_compare_tab(app))
    assert len(warnings) == 1 and "varies by machine" in warnings[0]

    app.checkbox(key="compare:config:maxpro:continuous").set_value(False).run()
    assert _runtime_warnings(_compare_tab(app)) == []

    app.checkbox(key="compare:config:maxpro:continuous").set_value(True).run()
    app.multiselect(key="compare:methods").set_value(["sobol", "lhs"]).run()
    assert _runtime_warnings(_compare_tab(app)) == []


def test_compare_warning_counts_repeats() -> None:
    app = _app()
    set_bounds(app, SIX_DIMENSIONS)
    app.number_input(key="n_samples").set_value(500).run()
    assert _runtime_warnings(_compare_tab(app)) == []

    app.number_input(key="compare:repeats").set_value(5).run()
    assert len(_runtime_warnings(_compare_tab(app))) == 1
