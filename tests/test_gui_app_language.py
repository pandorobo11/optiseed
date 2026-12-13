"""End-to-end tests of the GUI's English/Japanese switching (``AppTest``)."""

# ruff: noqa: RUF001 (Japanese text uses full-width parentheses)

import json
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from streamlit.runtime.context import ContextProxy
from streamlit.testing.v1 import AppTest

from optiseed import api
from optiseed.gui import APP_PATH, i18n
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
    assert app.sidebar.header[0].value == i18n.translate(language, "sidebar.header")
    assert app.caption[0].value == i18n.translate(language, "page.caption")


def _fill_and_generate(app: AppTest) -> api.Design:
    app.segmented_control(key="space:mode").set_value("text").run()
    app.text_area(key="space:text").input(BOUNDS_TEXT)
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
    assert app.segmented_control(key="space:mode").value == "text"
    assert app.text_area(key="space:text").value == BOUNDS_TEXT
    assert app.text_input(key="seed").value == "11"
    assert app.number_input(key="n_samples").value == 9
    assert app.selectbox(key="method").value == "lhs"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.session_state["design"] is design
    assert app.subheader[0].value == "9 点（lhs）"
    assert app.radio(key="plot_coordinates").options == ["実座標", "単位超立方体"]
    assert app.segmented_control(key="space:mode").options == ["表", "テキスト"]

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
