"""End-to-end tests of the GUI's English/Japanese switching (``AppTest``)."""

# ruff: noqa: RUF001 (Japanese text uses full-width parentheses)

import csv
import io
import json
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from gui_bounds import set_bounds, space_section, table_space, text_space
from streamlit.proto.WidgetStates_pb2 import WidgetState
from streamlit.runtime.context import ContextProxy
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import APP_PATH, comparison, i18n
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200"
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))

ENGLISH_TABS = ["Generate", "Compare methods", "Augment", "Select"]
JAPANESE_TABS = ["生成", "手法の比較", "追加配置", "選択"]


@pytest.fixture(autouse=True)
def _no_documentation_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DOCS_URL_ENV, raising=False)


def _app(query: dict[str, str] | None = None) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.query_params.update(query or {})
    app.run()
    assert not app.exception
    return app


def _set_locale(monkeypatch: pytest.MonkeyPatch, locale: str | None) -> None:
    monkeypatch.setattr(ContextProxy, "locale", property(lambda self: locale))


def _tab_labels(app: AppTest) -> list[str]:
    return [tab.label for tab in app.tabs]


def _assert_language(app: AppTest, language: i18n.Language) -> None:
    assert app.radio(key="language").value == language
    assert _tab_labels(app) == (JAPANESE_TABS if language == "ja" else ENGLISH_TABS)
    assert app.number_input(key="n_samples").label == i18n.translate(
        language, "sidebar.n_samples"
    )
    assert app.caption[0].value == i18n.translate(language, "page.caption")


def _fill_and_generate(app: AppTest) -> api.Design:
    set_bounds(app, BOUNDS_TEXT)
    app.text_input(key="seed").input("11")
    app.number_input(key="n_samples").set_value(9)
    app.selectbox(key="method").set_value("lhs").run()
    app.button(key="generate").click().run()
    assert not app.exception
    design = app.session_state["design"]
    assert isinstance(design, api.Design)
    return design


def test_default_is_english() -> None:
    app = _app()
    _assert_language(app, "en")
    selector = app.radio(key="language")
    assert selector.label == "Language / 言語"
    assert selector.options == ["English", "日本語"]


@pytest.mark.parametrize("value", ["ja", "JA"])
def test_query_parameter_selects_japanese(value: str) -> None:
    app = _app({"lang": value})
    _assert_language(app, "ja")


def test_environment_selects_japanese(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    _assert_language(_app(), "ja")


def test_locale_selects_japanese(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_locale(monkeypatch, "ja-JP")
    _assert_language(_app(), "ja")


def test_query_parameter_wins_over_environment_and_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    _set_locale(monkeypatch, "ja-JP")
    _assert_language(_app({"lang": "en"}), "en")


def test_invalid_values_fall_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "klingon")
    _set_locale(monkeypatch, "de-DE")
    _assert_language(_app({"lang": "fr"}), "en")
    # An invalid query parameter falls through to the environment.
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    _assert_language(_app({"lang": ""}), "ja")


def test_selector_switches_language_and_keeps_inputs_and_results() -> None:
    app = _app()
    design = _fill_and_generate(app)
    app.radio(key="plot_coordinates").set_value("unit-cube").run()

    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    _assert_language(app, "ja")
    assert app.query_params["lang"] == "ja"
    # Inputs, the generated design and the plot choice are kept.
    assert table_space(app) == text_space(BOUNDS_TEXT)
    assert app.text_input(key="seed").value == "11"
    assert app.number_input(key="n_samples").value == 9
    assert app.selectbox(key="method").value == "lhs"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.session_state["design"] is design
    assert app.subheader[0].value == "9 点（lhs）"
    assert app.radio(key="plot_coordinates").options == ["実座標", "単位超立方体"]
    assert "範囲" in [markdown.value for markdown in space_section(app).markdown]

    app.radio(key="language").set_value("en").run()
    _assert_language(app, "en")
    assert app.query_params["lang"] == "en"
    assert app.session_state["design"] is design
    assert app.subheader[0].value == "9 points (lhs)"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.radio(key="plot_coordinates").options == ["Real", "Unit cube"]


def test_selector_wins_over_query_parameter() -> None:
    app = _app({"lang": "ja"})
    app.radio(key="language").set_value("en").run()
    _assert_language(app, "en")
    # The selector keeps its value on later runs.
    app.run()
    _assert_language(app, "en")


def test_generated_points_do_not_depend_on_language() -> None:
    english = _fill_and_generate(_app())
    japanese = _fill_and_generate(_app({"lang": "ja"}))
    assert np.array_equal(english.points, japanese.points)
    expected = api.sample(9, SPACE, "lhs", config=api.LHSConfig(), seed=11)
    assert np.array_equal(japanese.points, expected.points)


def _chart_specs(app: AppTest) -> list[dict[str, Any]]:
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def test_generate_tab_in_japanese() -> None:
    app = _app({"lang": "ja"})
    tab = app.tabs[0]
    assert tab.caption[0].value.startswith("制約が必要な場合は")
    assert app.button(key="generate").label == "生成"
    assert tab.info[0].value == "入力を設定して「生成」を押してください。"
    assert app.text_input(key="seed").label == "シード"
    assert app.text_input(key="seed").help.startswith("0 から 2^63 - 1")
    _fill_and_generate(app)
    markdown = [element.value for element in app.markdown]
    assert "実効シード: `11`" in markdown
    assert "**最近傍距離**" in markdown
    matrix, nearest = _chart_specs(app)[:2]
    histogram = matrix["vconcat"][0]["hconcat"][0]["encoding"]
    assert histogram["y"]["axis"]["title"] == "度数"
    assert [item["title"] for item in histogram["tooltip"]] == [
        "始点",
        "終点",
        "点",
        "役割",
    ]
    assert nearest["encoding"]["x"]["title"] == "最近傍距離（単位超立方体）"
    # Dimension names and CSV contents stay as they are.
    assert matrix["vconcat"][1]["hconcat"][0]["encoding"]["y"]["axis"]["title"] == (
        "height"
    )
    downloads = {button.proto.label for button in app.get("download_button")}
    assert {"計画をダウンロード（JSON）", "点をダウンロード（CSV）"} <= downloads


def test_errors_in_japanese_keep_the_library_message() -> None:
    app = _app({"lang": "ja"})
    app.text_input(key="seed").input("not a seed")
    app.button(key="generate").click().run()
    assert len(app.error) == 1
    message = app.error[0].value
    assert message.startswith("エラー: ")
    assert "expected" in message  # The library's English message.


def test_maxpro_warning_in_japanese() -> None:
    app = _app({"lang": "ja"})
    app.selectbox(key="method").set_value("maxpro").run()
    app.number_input(key="n_samples").set_value(3000).run()
    warnings = [warning.value for warning in app.tabs[0].warning]
    assert len(warnings) == 1
    assert warnings[0].startswith("この計画の MaxPro には約 ")
    assert "continuous をオフにするか" in warnings[0]
    app.checkbox(key="config:maxpro:continuous").set_value(False).run()
    app.number_input(key="n_samples").set_value(200000).run()
    warnings = [warning.value for warning in app.tabs[0].warning]
    assert "分かかる可能性があります" in warnings[0]
    assert "点の数か swap_iterations を減らしてください" in warnings[0]


def test_bounds_file_message_in_japanese() -> None:
    app = _app({"lang": "ja"})
    space = api.Space(np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]), ("a", "b", "c"))
    data = json.dumps(
        {"bounds": space.bounds.tolist(), "names": list(space.names)}
    ).encode()
    app.file_uploader(key="space:upload").upload(
        "space.json", data, "application/json"
    ).run()
    assert not app.exception
    assert [element.value for element in app.success] == [
        "space.json から 3 次元を読み込みました。"
    ]
    app.file_uploader(key="space:upload").upload(
        "broken.json", b"{", "application/json"
    ).run()
    assert app.error[0].value.startswith("エラー: ")


def test_bounds_table_messages_in_japanese() -> None:
    app = _app({"lang": "ja"})
    (button,) = [
        b
        for b in space_section(app).get("download_button")
        if b.key == "space:download"
    ]
    assert button.proto.label == "探索空間をダウンロード（JSON）"
    assert space_section(app).expander[0].label == "表の一括入力・読み込み・保存"
    app.session_state[_table_key(app)] = {
        "edited_rows": {1: {"name": "2", "upper": None}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    assert not app.exception
    assert [element.value for element in space_section(app).warning] == [
        "2 行目: 名前が数値か 'name' なので、貼り付けがずれている可能性が"
        "あります。5 列（name, kind, lower, upper, levels）を見出し行なしで、"
        "最初の name のセルから貼り付けてください。"
    ]
    assert (
        "表はまだ有効な探索空間ではありません: row 2: expected a finite number for "
        "upper, got an empty cell"
    ) in [element.value for element in space_section(app).caption]
    assert app.tabs[0].info[0].value == "先に探索空間の範囲を修正してください。"


def _switch(app: AppTest, language: i18n.Language) -> None:
    app.radio(key="language").set_value(language).run()
    assert not app.exception
    _assert_language(app, language)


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


def test_language_change_keeps_pending_table_edits() -> None:
    # The editor's translated help gives it a new identity in the browser,
    # which drops its edits; they are folded into its base rows first.
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"name": "width", "upper": 9.0}},
        "added_rows": [{"name": "angle", "lower": 0.0, "upper": 0.5}],
        "deleted_rows": [1],
    }
    app.run()
    version = app.session_state["space:version"]
    _switch(app, "ja")
    assert app.session_state["space:version"] == version + 1
    assert app.session_state["space:rows"] == _continuous_rows(
        ["width", "angle"], [0.0, 0.0], [9.0, 0.5]
    )
    app.text_input(key="seed").input("4")
    app.button(key="generate").click().run()
    space = api.Space(np.array([[0.0, 9.0], [0.0, 0.5]]), ("width", "angle"))
    assert app.session_state["design"] == api.sample(16, space, "sobol", seed=4)

    # Edits made in Japanese survive the switch back to English.
    app.session_state[_table_key(app)] = {
        "edited_rows": {1: {"lower": 0.25}},
        "added_rows": [{"name": "depth", "lower": 1.0, "upper": 2.0}],
        "deleted_rows": [0],
    }
    app.run()
    _switch(app, "en")
    assert app.session_state["space:rows"] == _continuous_rows(
        ["angle", "depth"], [0.25, 1.0], [0.5, 2.0]
    )
    app.button(key="generate").click().run()
    space = api.Space(np.array([[0.25, 0.5], [1.0, 2.0]]), ("angle", "depth"))
    assert app.session_state["design"] == api.sample(16, space, "sobol", seed=4)


def test_language_change_reports_malformed_table_edits() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {5: {"upper": 2.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    version = app.session_state["space:version"]
    app.radio(key="language").set_value("ja").run()
    assert app.session_state["space:version"] == version
    assert space_section(app).error[0].value.startswith("エラー: ")


def _resent(app: AppTest, element: Any) -> str:
    """Return the label the browser is told to show, checking it is sent."""
    assert element.proto.set_value
    return str(element.proto.raw_value)


def test_language_change_resends_translated_option_values() -> None:
    # The browser keeps the label it showed and sends it back; after a
    # language change that label is no longer an option, so the widget would
    # fall back to its default on the next rerun. The values are sent again.
    app = _app({"lang": "ja"})
    _fill_and_generate(app)
    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    app.radio(key="select:source").set_value("upload").run()
    _switch(app, "en")
    assert _resent(app, app.radio(key="plot_coordinates")) == "Unit cube"
    assert _resent(app, app.radio(key="select:source")) == "Upload CSV or JSON"
    # The next rerun keeps them, and does not send them again.
    app.number_input(key="n_samples").set_value(10).run()
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert not app.radio(key="plot_coordinates").proto.set_value
    assert app.radio(key="select:source").value == "upload"
    assert table_space(app) == text_space(BOUNDS_TEXT)


def _download(media: list[MemoryMediaFileStorage], key: str, app: AppTest) -> bytes:
    (button,) = [b for b in app.get("download_button") if b.key == key]
    name = button.proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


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


def test_language_change_keeps_compare_focus(
    media: list[MemoryMediaFileStorage],
) -> None:
    app = _app({"lang": "ja"})
    app.text_input(key="seed").input("2")
    app.multiselect(key="compare:methods").set_value(["sobol", "lhs"]).run()
    app.button(key="compare_run").click().run()
    result = app.session_state["comparison"]
    focus = app.selectbox(key="compare:focus")
    assert focus.options == ["すべての指標", "被覆", "射影", "一様性"]
    focus.set_value("Uniformity").run()

    _switch(app, "en")
    assert _resent(app, app.selectbox(key="compare:focus")) == "Uniformity"
    # The next rerun, such as a plot change, keeps the focus.
    app.radio(key="compare:coordinates").set_value("unit-cube").run()
    assert app.selectbox(key="compare:focus").value == "Uniformity"
    summary = _download(media, "compare_download_summary", app)
    assert summary == comparison.summary_csv(result, "Uniformity")
    rows = list(csv.DictReader(io.StringIO(summary.decode())))
    assert {row["focus"] for row in rows} == {"Uniformity"}


def test_tab_changes_do_not_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tab that tracks its state reruns the script when clicked, which stops
    # a computation in progress and discards its result. The tabs stay
    # untracked, as before the language selector.
    import streamlit

    calls: list[dict[str, Any]] = []
    tabs = streamlit.tabs

    def recording_tabs(labels: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return tabs(labels, **kwargs)

    monkeypatch.setattr(streamlit, "tabs", recording_tabs)
    app = _app()
    _switch(app, "ja")
    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs.get("on_change", "ignore") == "ignore"
        assert kwargs.get("key") is None
        assert kwargs.get("bind") is None


class _StaleWidget:
    """Make a widget send ``label`` as the browser does with a stale label."""

    def __init__(self, element: Any, label: str) -> None:
        def widget_state(_: Any) -> WidgetState:
            state = WidgetState()
            state.id = element.id
            if element.type == "radio":
                state.string_value = label
            else:  # A segmented control.
                state.string_array_value.data[:] = [label]
            return state

        element.__class__ = type(
            "Stale", (type(element),), {"_widget_state": property(widget_state)}
        )


POOL_CSV = b"width,height\n0,150\n1,120\n-2,180\n4,101\n"


def _upload_pool(app: AppTest) -> None:
    app.radio(key="select:source").set_value("upload").run()
    app.file_uploader(key="select:candidates:upload").upload(
        "pool.csv", POOL_CSV, "text/csv"
    ).run()
    assert not app.exception
    assert app.session_state["select:candidates:file"] == ("pool.csv", POOL_CSV)


@pytest.mark.parametrize(
    ("source", "coordinates"),
    [
        # Labels of the language before the change, which the browser sends
        # until it has shown the new one (a quick second change overtakes it).
        ("Upload CSV or JSON", "Unit cube"),
        # A label of no option is ignored, not replaced with the default.
        ("Elsewhere", "Nowhere"),
    ],
)
def test_stale_option_labels_keep_inputs(source: str, coordinates: str) -> None:
    app = _app()
    _fill_and_generate(app)
    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    _upload_pool(app)

    _switch(app, "ja")
    _StaleWidget(app.radio(key="select:source"), source)
    _StaleWidget(app.radio(key="plot_coordinates"), coordinates)
    version = app.session_state["space:version"]
    app.run()
    assert not app.exception
    _assert_language(app, "ja")
    assert app.radio(key="select:source").value == "upload"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert table_space(app) == text_space(BOUNDS_TEXT)
    assert app.session_state["space:version"] == version
    assert app.session_state["select:candidates:file"] == ("pool.csv", POOL_CSV)
    assert (
        app.radio(key="select:source").proto.raw_value
        == "CSV または JSON をアップロード"
    )

    # Switching back at once: the browser still sends the Japanese labels.
    _switch(app, "en")
    _StaleWidget(app.radio(key="select:source"), "CSV または JSON をアップロード")
    _StaleWidget(app.radio(key="plot_coordinates"), "単位超立方体")
    app.run()
    assert not app.exception
    assert app.radio(key="select:source").value == "upload"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.session_state["select:candidates:file"] == ("pool.csv", POOL_CSV)
    app.number_input(key="select:n").set_value(2)
    app.button(key="select_run").click().run()
    assert not app.exception
    assert app.session_state["select_result"].selection.indices.shape == (2,)


def test_stale_labels_of_the_previous_language_choose_their_option() -> None:
    # A click in the English page that reaches the script only after the
    # change to Japanese sends English labels of options other than the
    # current ones; they choose those options, not only the labels of the
    # language now shown.
    app = _app()
    _fill_and_generate(app)
    assert app.radio(key="plot_coordinates").value == "real"
    assert app.radio(key="select:source").value == "generate"

    _switch(app, "ja")
    _StaleWidget(app.radio(key="plot_coordinates"), "Unit cube")
    _StaleWidget(app.radio(key="select:source"), "Upload CSV or JSON")
    app.run()
    assert not app.exception
    _assert_language(app, "ja")
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.radio(key="select:source").value == "upload"


def test_back_and_forward_follow_the_query_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app({"lang": "ja"})
    _fill_and_generate(app)
    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    _switch(app, "en")
    assert app.query_params["lang"] == "en"

    # Back restores ?lang=ja: the page follows the URL, keeping the inputs.
    app.query_params["lang"] = "ja"
    app.run()
    assert not app.exception
    _assert_language(app, "ja")
    assert _resent(app, app.radio(key="plot_coordinates")) == "単位超立方体"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.text_input(key="seed").value == "11"
    # Later runs keep it.
    app.run()
    _assert_language(app, "ja")

    # Forward restores ?lang=en.
    app.query_params["lang"] = "en"
    app.run()
    _assert_language(app, "en")
    assert app.radio(key="plot_coordinates").value == "unit-cube"

    # A URL without the parameter shows the default language again.
    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    del app.query_params["lang"]
    app.run()
    assert not app.exception
    _assert_language(app, "ja")
    assert "lang" not in app.query_params
