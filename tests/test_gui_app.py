"""End-to-end tests of the Streamlit page driven by ``AppTest``.

The points generated through the widgets must equal :func:`optiseed.api.sample`
with the same inputs exactly (``np.array_equal``).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from optiseed import api
from optiseed.gui import APP_PATH, charts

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
    app.text_area(key="bounds").input(bounds)
    app.text_input(key="seed").input(seed)
    for name, value in (config or {}).items():
        key = f"config:{method}:{name}"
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


def _generate(app: AppTest) -> api.Design:
    app.button(key="generate").click().run()
    assert not app.exception
    assert [error.value for error in app.error] == []
    design = app.session_state["design"]
    assert isinstance(design, api.Design)
    return design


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
        ("0", "a, 0, 1\n0, 1", "on every line or on none"),
        ("0", "", "at least one line"),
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


def test_page_shows_report_plot_and_downloads() -> None:
    app = _app()
    assert len(app.info) == 1  # prompt before the first design
    _fill(app, method="lhs", seed="3", n_samples=8)
    design = _generate(app)

    assert len(app.dataframe) == 2  # points and quality report
    assert len(app.get("download_button")) == 2
    assert len(app.info) == 0

    # Scatter-plot matrix and nearest-neighbour histogram.
    assert len(_chart_specs(app)) == 2
    assert [len(row) for row in _matrix_rows(app)] == [1, 2, 3]
    assert len(app.multiselect) == 0  # at most six dimensions: all shown
    starts = [bar["start"] for bar in _matrix_rows(app)[1][1]["data"]["values"]]
    assert starts == pytest.approx([100.0 + 12.5 * k for k in range(8)])
    assert len(app.get("dataframe")) == 2  # no strata table: one bin per point

    app.radio(key="plot_coordinates").set_value("Unit cube").run()
    assert not app.exception
    starts = [bar["start"] for bar in _matrix_rows(app)[1][1]["data"]["values"]]
    assert starts == pytest.approx([k / 8 for k in range(8)])
    # Changing other widgets keeps the last design on screen.
    assert app.session_state["design"] == design


def test_names_with_special_characters_plot_without_error() -> None:
    app = _app()
    bounds = "x:y, 0, 1\nlength [m], -5, 5"
    _fill(app, method="sobol", seed="0", bounds=bounds, n_samples=4)
    design = _generate(app)
    assert design.space.names == ("x:y", "length [m]")
    assert len(app.dataframe) == 2
    assert len(app.get("download_button")) == 2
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
    assert len(_chart_specs(app)) == 2  # plus the nearest-neighbour histogram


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
    assert len(_chart_specs(app)) == 1  # nearest-neighbour histogram only


def test_many_points_show_strata_table_and_scatter_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(charts, "SCATTER_MARK_BUDGET", 300)
    app = _app()
    _fill(app, method="lhs", seed="2", n_samples=120, config=CONFIG_WIDGETS["lhs"])
    design = _generate(app)

    # Three dimensions: 202-pixel cells show 101 bins of two pixels each.
    bars = _matrix_rows(app)[0][0]["data"]["values"]
    assert sum(bar["count"] for bar in bars) == 120
    assert bars[0]["end"] - bars[0]["start"] == pytest.approx(10.0 / 101)
    captions = [caption.value for caption in app.caption]
    assert any("101 equal-width bins" in text for text in captions)
    assert "Scatter plots: showing 100 of 120 points" in " ".join(captions)
    # Points, strata occupancy, quality report (dataframes have no test key).
    assert len(app.dataframe) == 3
    strata = app.dataframe[1].value
    assert list(strata["dimension"]) == list(design.space.names)
    assert list(strata["one point"]) == [120, 120, 120]
    assert list(strata["empty"]) == [0, 0, 0]


def test_app_path_points_to_bundled_page() -> None:
    assert APP_PATH == Path(api.__file__).parent / "gui" / "app.py"
    assert APP_PATH.is_file()
