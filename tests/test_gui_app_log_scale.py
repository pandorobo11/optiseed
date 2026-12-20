"""End-to-end tests of log-scale parameters in the GUI, driven by ``AppTest``.

A ``continuous-log`` row is typed into the sidebar table. The designs,
augmentations and selections made through the widgets must equal the
library results, the charts use log axes, and the space and result
downloads keep the scale.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from gui_bounds import table_space
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import APP_PATH, candidates, state
from optiseed.gui.i18n import en
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0
N_SAMPLES = 8
SPACE = api.Space.from_parameters(
    (api.Continuous("Re", 1e4, 1e8, scale="log"), api.Continuous("rate", 0, 1))
)
LOG_SCALE = {"type": "log", "domain": [1e4, 1e8], "nice": False}
# A paste of five columns over the two default rows (x0 and x1 from 0 to 1).
TYPED_ROWS: list[dict[str, Any]] = [
    {"name": "Re", "kind": "continuous-log", "lower": 1e4, "upper": 1e8},
    {"name": "rate", "kind": "continuous", "lower": 0.0, "upper": 1.0},
]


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


def _typed_app() -> AppTest:
    """Return the page with SPACE typed into the default table."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _edit_table(app, {"added_rows": TYPED_ROWS, "deleted_rows": [0, 1]})
    app.number_input(key="n_samples").set_value(N_SAMPLES)
    app.text_input(key="seed").input("3").run()
    assert not app.exception
    assert _errors(app) == []
    return app


def test_typed_log_parameter_generates_charts_and_downloads(
    media: list[MemoryMediaFileStorage], tmp_path: Path
) -> None:
    app = _typed_app()
    assert table_space(app) == SPACE
    app.selectbox(key="method").set_value("lhs").run()
    design = _generate(app)
    assert design == api.sample(N_SAMPLES, SPACE, "lhs", seed=3)
    tab = app.tabs[0]
    points = tab.dataframe[0].value
    assert list(points["Re"]) == design.points[:, 0].tolist()
    report = tab.dataframe[-1].value
    values = dict(zip(report["metric"], report["value"], strict=True))
    assert values["centered_discrepancy"] == repr(
        api.evaluate(design).centered_discrepancy
    )

    matrix, nearest = _chart_specs(tab)
    histogram = matrix["vconcat"][0]["hconcat"][0]
    scatter = matrix["vconcat"][1]["hconcat"][0]
    assert histogram["encoding"]["x"]["scale"] == LOG_SCALE
    assert scatter["encoding"]["x"]["scale"] == LOG_SCALE
    assert "type" not in scatter["encoding"]["y"]["scale"]
    starts = [bar["start"] for bar in histogram["data"]["values"]]
    assert starts[0] == 1e4
    assert np.allclose(np.diff(np.log10(starts)), 4 / len(starts))
    assert nearest["encoding"]["x"]["title"] == en.MESSAGES["chart.nearest_neighbor"]
    # Every equal interval holds one point of the Latin hypercube.
    strata = [frame.value for frame in tab.dataframe if "intervals" in frame.value]
    assert list(strata[0].iloc[:, 0]) == ["Re", "rate"]

    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    assert not app.exception
    matrix = _chart_specs(app.tabs[0])[0]
    histogram = matrix["vconcat"][0]["hconcat"][0]
    assert histogram["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
    assert "type" not in histogram["encoding"]["x"]["scale"]

    downloads = {b.proto.label: b for b in app.tabs[0].get("download_button")}
    path = tmp_path / "design.json"
    api.save_design(design, path)
    data = _download_bytes(media, downloads["Download result (JSON)"])
    assert data == path.read_bytes()
    assert json.loads(data)["space"]["parameters"][0]["scale"] == "log"
    api.save_points(design.points, path, space=SPACE)
    assert _download_bytes(media, downloads["Download points (CSV)"]) == (
        path.read_bytes()
    )

    # The result file loads back into the table with its log kind.
    fresh = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    fresh.run()
    fresh.file_uploader(key="space:upload").upload(
        "design.json", data, "application/json"
    ).run()
    assert not fresh.exception
    assert fresh.session_state["space:rows"]["kind"] == ["continuous-log", "continuous"]
    rows = state.table_rows(fresh.session_state["space:rows"])
    assert state.parse_bounds_rows(rows) == SPACE


def test_space_download_keeps_the_log_scale_and_loads_back(
    media: list[MemoryMediaFileStorage], tmp_path: Path
) -> None:
    app = _typed_app()
    (button,) = [
        b for b in app.sidebar.get("download_button") if b.key == "space:download"
    ]
    data = _download_bytes(media, button)
    path = tmp_path / "space.json"
    api.save_space(SPACE, path)
    assert data == path.read_bytes()

    fresh = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    fresh.run()
    fresh.file_uploader(key="space:upload").upload(
        "space.json", data, "application/json"
    ).run()
    assert not fresh.exception
    assert fresh.session_state["space:rows"] == state.editor_rows(
        state.space_rows(SPACE)
    )
    fresh.number_input(key="n_samples").set_value(N_SAMPLES)
    fresh.text_input(key="seed").input("3").run()
    assert _generate(fresh) == api.sample(N_SAMPLES, SPACE, "sobol", seed=3)


def test_invalid_log_bounds_are_explained_and_hide_the_design() -> None:
    app = _typed_app()
    _generate(app)
    assert len(app.tabs[0].get("download_button")) == 2
    # The editor keeps every edit since its base rows, as the browser does.
    _edit_table(
        app,
        {
            "added_rows": [{**TYPED_ROWS[0], "lower": 0.0}, TYPED_ROWS[1]],
            "deleted_rows": [0, 1],
        },
    )
    captions = [caption.value for caption in app.sidebar.caption]
    assert (
        "The table is not a valid space yet: row 1: expected a positive lower "
        "bound for a continuous-log parameter, got lower=0.0"
    ) in captions
    assert len(app.tabs[0].get("download_button")) == 0


def test_scale_switch_makes_the_design_stale() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    _edit_table(app, {"edited_rows": {0: {"lower": 1.0, "upper": 100.0}}})
    _generate(app)
    assert len(app.tabs[0].get("download_button")) == 2
    _edit_table(
        app,
        {"edited_rows": {0: {"lower": 1.0, "upper": 100.0, "kind": "continuous-log"}}},
    )
    # The bounds stay; only the scale changes.
    assert table_space(app).parameters[0] == api.Continuous("x0", 1, 100, scale="log")
    assert len(app.tabs[0].get("download_button")) == 0
    assert app.tabs[0].info[0].value.startswith("The space changed")
    space = api.Space.from_parameters(
        (api.Continuous("x0", 1, 100, scale="log"), api.Continuous("x1", 0, 1))
    )
    assert _generate(app) == api.sample(
        state.DEFAULT_N_SAMPLES, space, "sobol", seed=app.session_state["design"].seed
    )


def test_augment_and_select_work_in_log_coordinates() -> None:
    app = _typed_app()
    key = f"augment:table:{app.session_state['augment:version']}"
    app.session_state[key] = {
        "edited_rows": {0: {"d0": 1e5, "d1": 0.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.number_input(key="augment:n_new").set_value(4).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["augment_result"]
    assert result.design == api.augment([[1e5, 0.5]], 4, SPACE, "maxpro", seed=3)
    matrix, _ = _chart_specs(app.tabs[2])
    assert matrix["vconcat"][1]["hconcat"][0]["encoding"]["x"]["scale"] == LOG_SCALE

    app.radio(key="select:source").set_value(candidates.GENERATE).run()
    placeholder = app.text_area(key="select:constraints").placeholder
    assert placeholder.startswith("Re + rate <= 1e+06\n# ")
    text = "Re <= 1e6"
    app.text_area(key="select:constraints").input(text)
    app.number_input(key="select:n").set_value(4).run()
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    selected = app.session_state["select_result"]
    pool = api.feasible_candidates(SPACE, api.parse_constraint(text, SPACE), 40, seed=3)
    assert selected.pool is not None
    assert np.array_equal(selected.pool.points, pool.points)
    assert selected.selection == api.select(pool.points, 4, space=SPACE)


def test_japanese_page_keeps_the_log_kind() -> None:
    app = _typed_app()
    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    # Pending edits are carried over with the kind id, which is not translated.
    assert app.session_state["space:rows"]["kind"] == ["continuous-log", "continuous"]
    assert _generate(app) == api.sample(N_SAMPLES, SPACE, "sobol", seed=3)
    matrix = _chart_specs(app.tabs[0])[0]
    assert matrix["vconcat"][0]["hconcat"][0]["encoding"]["x"]["scale"] == LOG_SCALE
