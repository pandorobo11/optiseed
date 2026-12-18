"""End-to-end tests of the Compare methods, Augment and Select tabs in Japanese.

The tabs are driven with ``AppTest`` in Japanese, and language round trips
with every tab's results on show must keep every input and result.
"""

# ruff: noqa: RUF001 (Japanese text uses full-width parentheses)

import json
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from gui_bounds import set_bounds, table_space, text_space
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import APP_PATH, comparison, i18n, selection, state
from optiseed.gui.documentation import BUILD_COMMAND
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200"
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
EXISTING = np.array([[-4.0, 110.0], [0.0, 150.0], [3.5, 190.0]])
EXISTING_CSV = state.array_csv(EXISTING, SPACE)
POOL = np.array(
    [[x, y] for x in (-5.0, -2.5, 0.0, 2.5, 5.0) for y in (100.0, 150.0, 200.0)]
)
POOL_CSV = state.array_csv(POOL, SPACE)
CONSTRAINT = "width + height <= 160"
DOCS_URL = "http://127.0.0.1:8123/"

JAPANESE_ROLES = {
    "design": "生成した点",
    "existing": "既存の点",
    "new": "新しい点",
    "selected": "選択した点",
    "candidate": "候補点",
}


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


def _download(media: list[MemoryMediaFileStorage], key: str, app: AppTest) -> bytes:
    (button,) = [b for b in app.get("download_button") if b.key == key]
    name = button.proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


def _app(language: i18n.Language = "ja") -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.query_params["lang"] = language
    app.run()
    set_bounds(app, BOUNDS_TEXT)
    app.text_input(key="seed").input("7").run()
    assert not app.exception
    return app


def _switch(app: AppTest, language: i18n.Language) -> None:
    app.radio(key="language").set_value(language).run()
    assert not app.exception
    assert app.radio(key="language").value == language


def _texts(tab: Any, kind: str) -> list[str]:
    return [element.value for element in getattr(tab, kind)]


def _specs(tab: Any) -> list[dict[str, Any]]:
    return [json.loads(chart.proto.spec) for chart in tab.get("vega_lite_chart")]


def _frame_columns(tab: Any) -> list[list[str]]:
    return [[str(column) for column in frame.value.columns] for frame in tab.dataframe]


def _downloads(tab: Any) -> list[str]:
    return [button.proto.label for button in tab.get("download_button")]


def _upload(app: AppTest, key: str, name: str, data: bytes) -> None:
    mime = "application/json" if name.endswith(".json") else "text/csv"
    app.file_uploader(key=key).upload(name, data, mime).run()
    assert not app.exception


def _role_label(expression: str, role: str) -> str:
    """Evaluate a role label expression of a chart for one role."""
    for part in expression.split(" : "):
        if f'=== "{role}" ?' in part:
            return str(json.loads(part.split(" ? ")[1]))
    return role


# --- Compare methods -------------------------------------------------------


def _compare(app: AppTest, repeats: int = 2) -> comparison.Comparison:
    app.multiselect(key="compare:methods").set_value(["sobol", "lhs", "maxpro"])
    app.number_input(key="compare:repeats").set_value(repeats).run()
    app.button(key="compare_run").click().run()
    assert not app.exception
    result = app.session_state["comparison"]
    assert isinstance(result, comparison.Comparison)
    return result


def test_compare_tab_in_japanese(media: list[MemoryMediaFileStorage]) -> None:
    app = _app()
    assert app.tabs[1].label == "手法の比較"
    assert app.tabs[1].caption[0].value.startswith("選んだ手法それぞれで")
    assert app.multiselect(key="compare:methods").label == "手法"
    assert app.number_input(key="compare:repeats").label == "試行回数"
    assert app.button(key="compare_run").label == "比較"
    assert "手法を選んで「比較」を押してください。" in _texts(app.tabs[1], "caption")
    assert [expander.label for expander in app.tabs[1].expander][:2] == [
        "手法の設定: sobol",
        "手法の設定: lhs",
    ]

    result = _compare(app)
    assert _texts(app.tabs[1], "subheader") == [
        "16 点、3 手法、2 回試行",
        "分布",
        "ダウンロード",
    ]
    markdown = _texts(app.tabs[1], "markdown")
    assert "使用したシード: `7`" in markdown
    seeds = f"`{result.seeds[1]}`"
    assert f"2 回目のシード（派生）: {seeds}" in markdown
    assert not any("〜" in text for text in markdown)
    focus = app.selectbox(key="compare:focus")
    assert focus.label == "重視する指標"
    assert focus.help.startswith("順位付けに使う品質指標を選びます。")
    # Display headers are translated; metric names and methods are not.
    assert _frame_columns(app.tabs[1])[0] == [
        "手法",
        "平均順位",
        "パレート",
        "centered_discrepancy ↓",
        "min_distance ↑",
        "covering_radius ↓",
        "projection_2d_min_distance ↑",
        "maxpro_criterion ↓",
        "時間 [秒]",
    ]
    assert list(app.tabs[1].dataframe[0].value["手法"]) == ["sobol", "lhs", "maxpro"]
    captions = _texts(app.tabs[1], "caption")
    assert any(text.startswith("↓ は小さいほど良く") for text in captions)
    assert any("値は 2 回の試行の平均 ± 標準偏差です。" in text for text in captions)
    assert any(text.startswith("評価には `centered_discrepancy`") for text in captions)
    assert (
        "グラフには 1 回目の試行（シード 7）で生成した点を表示しています。" in captions
    )
    assert any(
        text.startswith("品質指標（CSV）は手法と試行ごとに") for text in captions
    )
    assert _downloads(app.tabs[1])[:3] == [
        "品質指標（CSV）",
        "サマリー（CSV）",
        "すべて（ZIP）",
    ]
    assert "sobol の結果（JSON）" in _downloads(app.tabs[1])
    assert "maxpro の点データ（CSV）" in _downloads(app.tabs[1])
    # Downloads stay English and equal those of the English page.
    assert _download(media, "compare_download_summary", app) == (
        comparison.summary_csv(result)
    )
    assert _download(media, "compare_download_metrics", app) == (
        comparison.metrics_csv(result)
    )
    assert app.selectbox(key="compare:x").label == "x 軸"
    assert app.selectbox(key="compare:y").label == "y 軸"
    # A one-dimensional comparison shows histograms.
    app.selectbox(key="compare:y").set_value(0).run()
    assert "手法ごとの、範囲全体での width のヒストグラムです。" in _texts(
        app.tabs[1], "caption"
    )
    (spec,) = _specs(app.tabs[1])
    assert spec["vconcat"][0]["hconcat"][0]["encoding"]["y"]["axis"]["title"] == "度数"
    # Changed inputs hide the results.
    app.text_input(key="seed").input("8").run()
    assert _texts(app.tabs[1], "info") == [
        "入力が変更されました。現在の入力で手法を比較するには「比較」を押してください。"
    ]


def test_compare_progress_and_drawn_seed_in_japanese(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit

    texts: list[str] = []
    progress = streamlit.delta_generator.DeltaGenerator.progress

    def recording(self: Any, value: Any, text: str | None = None) -> Any:
        if text is not None:
            texts.append(text)
        return progress(self, value, text=text)

    monkeypatch.setattr(streamlit.delta_generator.DeltaGenerator, "progress", recording)
    app = _app()
    app.text_input(key="seed").input("").run()
    _compare(app)
    assert texts[0] == "sobol で生成しています（6 件中 1 件目、2 回中 1 回目）..."
    assert texts[-1] == ("maxpro で生成しています（6 件中 6 件目、2 回中 2 回目）...")
    seed = app.session_state["comparison"].seed
    assert f"使用したシード: `{seed}`（自動で選ばれ、すべての手法で共通）" in _texts(
        app.tabs[1], "markdown"
    )


# --- Augment ---------------------------------------------------------------


def _augment(app: AppTest) -> api.Design:
    _upload(app, "augment:upload", "points.csv", EXISTING_CSV)
    app.number_input(key="augment:n_new").set_value(5).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    design = app.session_state["augment_result"].design
    assert isinstance(design, api.Design)
    return design


def test_augment_tab_in_japanese() -> None:
    app = _app()
    assert app.tabs[2].label == "点の追加"
    assert app.tabs[2].caption[0].value.startswith("既存の点を変えずに")
    assert "**既存の点**" in _texts(app.tabs[2], "markdown")
    assert app.file_uploader(key="augment:upload").label == (
        "点データ（CSV）または結果（JSON）を読み込む"
    )
    assert app.number_input(key="augment:n_new").label == "新しい点の数"
    method = app.selectbox(key="augment:method")
    assert method.label == "手法"
    assert method.help.startswith("Sobol' と Latin hypercube（LHS）は")
    assert app.button(key="augment_run").label == "追加"
    assert app.button(key="augment:clear").label == "クリア"
    assert "既存の点を入力して「追加」を押してください。" in _texts(
        app.tabs[2], "caption"
    )

    _upload(app, "augment:upload", "points.csv", EXISTING_CSV)
    assert _texts(app.tabs[2], "success") == ["points.csv から 3 点を読み込みました。"]
    assert "既存の点 3 点。" in _texts(app.tabs[2], "caption")
    design = _augment(app)
    assert design == api.augment(EXISTING, 5, SPACE, "gfp", seed=7)
    assert _texts(app.tabs[2], "subheader")[0] == (
        "8 点: 既存の点 3 + 新しい点 5（gfp）"
    )
    captions = _texts(app.tabs[2], "caption")
    assert (
        "色: 既存の点は青、新しい点は赤です。ヒストグラムの棒は種別ごとに積み上げて"
        "います。 散布図では既存の点を白抜きの四角で表示します。"
    ) in captions
    assert "既存の点と新しい点を合わせた全体の品質です。" in captions
    # The role column and values stay identifiers; the report headers do not.
    columns = _frame_columns(app.tabs[2])
    assert columns[1][0] == "role"
    assert columns[-1] == ["指標", "値"]
    assert _downloads(app.tabs[2]) == [
        "結果（JSON）をダウンロード",
        "すべての点をダウンロード（CSV）",
        "新しい点をダウンロード（CSV）",
    ]
    matrix, nearest = _specs(app.tabs[2])
    histogram = matrix["vconcat"][0]["hconcat"][0]
    scatter = matrix["vconcat"][1]["hconcat"][0]
    # Roles stay ids in the data; legends and tooltips show their labels.
    assert scatter["encoding"]["stroke"]["scale"]["domain"] == ["existing", "new"]
    legend = scatter["encoding"]["stroke"]["legend"]["labelExpr"]
    assert _role_label(legend, "existing") == "既存の点"
    assert _role_label(legend, "new") == "新しい点"
    assert scatter["encoding"]["shape"]["legend"]["labelExpr"] == legend
    assert histogram["encoding"]["tooltip"][-1] == {
        "field": "role_label",
        "type": "nominal",
        "title": "種別",
    }
    assert histogram["transform"][0]["as"] == "role_label"
    assert nearest["encoding"]["tooltip"][-1]["field"] == "role_label"
    assert nearest["encoding"]["color"]["legend"]["labelExpr"] == legend

    app.number_input(key="augment:n_new").set_value(6).run()
    assert _texts(app.tabs[2], "info") == [
        "入力が変更されました。現在の入力で点を追加するには「追加」を押してください。"
    ]


def test_augment_upload_problems_in_japanese() -> None:
    app = _app()
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(4, other, "sobol", seed=0)
    _upload(app, "augment:upload", "old.json", state.design_json(previous))
    error = _texts(app.tabs[2], "error")[0]
    # The library message stays in English; the guidance is translated.
    assert error.startswith("エラー: the space of 'old.json'")
    assert error.endswith(
        "]]. 既存の点はサイドバーの探索空間に属している必要があります。ファイルの"
        "探索空間をサイドバーに読み込むか、サイドバーでパラメータを編集してください。"
    )
    assert app.button(key="augment:load_space").label == (
        "old.json の探索空間をサイドバーに読み込む"
    )
    assert app.button(key="augment:keep").label == "現在の表を維持"
    assert any(
        text.startswith("old.json は読み込まれていません。その探索空間を")
        for text in _texts(app.tabs[2], "caption")
    )
    _upload(app, "augment:upload", "broken.csv", b"width,height\nx,1\n")
    assert _texts(app.tabs[2], "error")[0].startswith("エラー: ")
    assert any(
        text.startswith("broken.csv は読み込まれていません。修正したファイルを")
        for text in _texts(app.tabs[2], "caption")
    )
    # Other dimensions: the points no longer fit the space.
    app.button(key="augment:keep").click().run()
    _upload(app, "augment:upload", "points.csv", EXISTING_CSV)
    set_bounds(app, "a, 0, 1")
    app.run()
    assert _texts(app.tabs[2], "warning") == [
        "既存の点は 2 列ですが、サイドバーの探索空間は 1 次元です。探索空間を元に"
        "戻すか、既存の点をクリアしてください。"
    ]
    assert app.button(key="augment:clear").label == "既存の点をクリア"
    # Invalid bounds.
    set_bounds(app, "a, 1, 0")
    app.run()
    assert (
        "既存の点を入力するには、サイドバーのパラメータを修正してください。"
        in _texts(app.tabs[2], "info")
    )


# --- Select ----------------------------------------------------------------


def _select_generated(app: AppTest) -> selection.SelectResult:
    app.text_area(key="select:constraints").input(CONSTRAINT)
    app.number_input(key="select:n").set_value(5).run()
    _upload(app, "select:existing:upload", "existing.csv", EXISTING_CSV)
    app.button(key="select_run").click().run()
    assert not app.exception
    result = app.session_state["select_result"]
    assert isinstance(result, selection.SelectResult)
    return result


def test_select_tab_generated_in_japanese() -> None:
    app = _app()
    assert app.tabs[3].label == "制約・候補から選択"
    assert (
        app.tabs[3].caption[0].value.startswith("サイドバーの探索空間で生成した候補点")
    )
    source = app.radio(key="select:source")
    assert source.label == "候補点"
    assert source.options == ["探索空間内に生成", "CSV または JSON をアップロード"]
    constraints = app.text_area(key="select:constraints")
    assert constraints.label == "制約（任意）"
    assert constraints.help.startswith("1 行に 1 条件を入力します")
    assert constraints.placeholder == (
        "width + height <= 150\n# 1 行に 1 条件。すべての行を満たす必要があります。"
        "数値パラメータどうしの線形の等式は == で書けます"
    )
    assert app.number_input(key="select:n").label == "選択する点の数"
    assert app.number_input(key="select:ratio").label == (
        "選択する点 1 つあたりの候補点の数"
    )
    assert app.number_input(key="select:max_candidates").label == "試す点の最大数"
    assert [expander.label for expander in app.tabs[3].expander] == ["探索の上限"]
    assert app.radio(key="select:sampler").label == "サンプリング方法"
    criterion = app.selectbox(key="select:criterion")
    assert criterion.label == "基準"
    assert criterion.options == ["maximin", "maxpro"]
    assert criterion.help.startswith("**maximin**: 各点を、すべての既存の点と")
    assert "**maxpro**: どのパラメータの組み合わせで見ても" in criterion.help
    captions = _texts(app.tabs[3], "caption")
    assert "**既存の点**（任意）" in _texts(app.tabs[3], "markdown")
    assert "入力を設定して「選択」を押してください。" in captions
    assert (
        "候補プール: サイドバーのシードで生成する候補点 160 個（空欄の場合は"
        "「選択」のたびに新しいシード）。"
    ) in captions
    app.selectbox(key="select:criterion").set_value("maxpro").run()
    assert "どのパラメータの組み合わせで見ても点が広がるように選びます。" in _texts(
        app.tabs[3], "caption"
    )
    app.selectbox(key="select:criterion").set_value("maximin").run()

    result = _select_generated(app)
    pool = result.pool
    assert pool is not None
    assert _texts(app.tabs[3], "subheader")[0] == (
        "生成した候補点 50 個から 5 点を選択（maximin、既存の点 3 点を考慮）"
    )
    captions = _texts(app.tabs[3], "caption")
    assert (
        "ランダムな点を試して候補点を 50 個生成しました"
        f"（試した {pool.n_evaluated:,} 点のうち {pool.n_accepted:,} 点が制約を満たす、"
        f"{100 * pool.feasible_fraction:.3g}%、シード 7）。"
    ) in captions
    assert any(text.startswith("行は選択した順です。index は") for text in captions)
    assert any(
        text.startswith("色: 既存の点は青、選択した点は赤です。選択されなかった")
        and text.endswith("散布図では既存の点を白抜きの四角で表示します。")
        for text in captions
    )
    assert "既存の点と選択した点を合わせた品質です。" in captions
    assert _frame_columns(app.tabs[3])[1][0] == "index"
    assert _frame_columns(app.tabs[3])[-1] == ["指標", "値"]
    assert _downloads(app.tabs[3]) == [
        "選択した点をダウンロード（CSV）",
        "選択した index をダウンロード（CSV）",
        "既存の点と選択した点をダウンロード（CSV）",
        "候補プールをダウンロード（CSV）",
    ]
    scatter = _specs(app.tabs[3])[0]["vconcat"][1]["hconcat"][0]["encoding"]
    assert scatter["stroke"]["scale"]["domain"] == ["candidate", "existing", "selected"]
    for role in ("existing", "selected", "candidate"):
        label = _role_label(scatter["stroke"]["legend"]["labelExpr"], role)
        assert label == JAPANESE_ROLES[role]


def test_select_tab_uploaded_in_japanese() -> None:
    app = _app()
    app.radio(key="select:source").set_value("upload").run()
    assert "候補点をアップロードして「選択」を押してください。" in _texts(
        app.tabs[3], "caption"
    )
    assert app.file_uploader(key="select:candidates:upload").label == (
        "候補点（CSV）または結果（JSON）を読み込む"
    )
    app.button(key="select_run").click().run()
    assert _texts(app.tabs[3], "error") == [
        "エラー: 先に候補点のファイル（CSV または結果 JSON）を"
        "アップロードしてください。"
    ]
    _upload(app, "select:candidates:upload", "pool.csv", POOL_CSV)
    assert "pool.csv から候補点 15 個。" in _texts(app.tabs[3], "caption")
    app.text_area(key="select:constraints").input(CONSTRAINT)
    app.number_input(key="select:n").set_value(3).run()
    assert "アップロードした候補点 15 個のうち 10 個が制約を満たします。" in _texts(
        app.tabs[3], "caption"
    )
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _texts(app.tabs[3], "subheader")[0] == (
        "アップロードした 15 個のうち制約を満たす候補点 10 個から 3 点を選択（maximin）"
    )
    assert any(
        text.startswith("行は選択した順です。") and "候補点ファイル" in text
        for text in _texts(app.tabs[3], "caption")
    )
    assert "色: 選択した点は赤です。" not in _texts(app.tabs[3], "caption")
    assert any(
        text.startswith("色: 選択した点は赤です。選択されなかった候補点")
        for text in _texts(app.tabs[3], "caption")
    )
    # A constraint error keeps the library message.
    app.text_area(key="select:constraints").input("width +").run()
    assert _texts(app.tabs[3], "error")[0].startswith("エラー: ")
    assert app.button(key="select_run").disabled
    # A design of another space offers to load it.
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.sample(4, other, "sobol", seed=0)
    app.text_area(key="select:constraints").input("").run()
    _upload(app, "select:candidates:upload", "old.json", state.design_json(design))
    error = _texts(app.tabs[3], "error")[0]
    assert error.startswith("エラー: the space of 'old.json'")
    assert error.endswith(
        "]]. 候補点はサイドバーの探索空間に属している必要があります。"
        "ファイルの探索空間をサイドバーに読み込むか、サイドバーでパラメータを"
        "編集してください。"
    )
    _switch(app, "en")
    assert _texts(app.tabs[3], "error")[0].endswith(
        "]]. The candidates must belong to the space in the sidebar; load the "
        "file's space into the sidebar or edit the parameters there."
    )
    _switch(app, "ja")
    assert app.button(key="select:candidates:load_space").label == (
        "old.json の探索空間をサイドバーに読み込む"
    )
    set_bounds(app, "a, 1, 0")
    app.run()
    assert (
        "old.json の候補点を読み込むには、サイドバーのパラメータを修正してください。"
        in _texts(app.tabs[3], "info")
    )


def test_strata_table_headers_in_japanese() -> None:
    app = _app()
    _upload(app, "augment:upload", "points.csv", EXISTING_CSV)
    app.number_input(key="augment:n_new").set_value(300).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert "**区間の埋まり具合（303 個の等幅の区間）**" in _texts(
        app.tabs[2], "markdown"
    )
    assert [
        "次元",
        "区間の数",
        "1 点の区間",
        "空の区間",
        "複数点の区間",
        "既存の点を含む区間",
        "新しい点を含む区間",
    ] in _frame_columns(app.tabs[2])
    _switch(app, "en")
    assert [
        "dimension",
        "intervals",
        "one point",
        "empty",
        "several points",
        "with existing",
        "with new",
    ] in _frame_columns(app.tabs[2])


# --- Manual links ----------------------------------------------------------


def _links(app: AppTest) -> dict[str | None, tuple[str, str]]:
    return {
        button.key: (button.proto.label, button.proto.url)
        for button in app.get("link_button")
    }


def test_manual_links_follow_the_language(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DOCS_URL_ENV, DOCS_URL)
    app = _app()
    assert _links(app) == {
        "docs:home": ("マニュアル", DOCS_URL + "ja/index.html"),
        "docs:method": ("sobol について", DOCS_URL + "ja/methods/sobol.html"),
        "docs:augment:method": ("gfp について", DOCS_URL + "ja/methods/gfp.html"),
        "docs:select": ("選択について", DOCS_URL + "ja/select.html"),
        "docs:select:constraints": ("制約の文法", DOCS_URL + "ja/constraints.html"),
    }
    _switch(app, "en")
    assert _links(app) == {
        "docs:home": ("Manual", DOCS_URL + "index.html"),
        "docs:method": ("About sobol", DOCS_URL + "methods/sobol.html"),
        "docs:augment:method": ("About gfp", DOCS_URL + "methods/gfp.html"),
        "docs:select": ("About selection", DOCS_URL + "select.html"),
        "docs:select:constraints": ("Constraint syntax", DOCS_URL + "constraints.html"),
    }


def test_unbuilt_manual_in_japanese() -> None:
    app = _app()
    assert app.get("link_button") == []
    assert [code.value for code in app.sidebar.code] == [BUILD_COMMAND]
    assert app.sidebar.caption[0].value.startswith(
        "マニュアルはまだビルドされていません。"
    )


# --- Language round trips with results ---------------------------------------


def _fill_every_tab(app: AppTest) -> dict[str, Any]:
    """Compute a result on every tab, and return the results."""
    app.selectbox(key="method").set_value("lhs").run()
    app.button(key="generate").click().run()
    app.radio(key="plot_coordinates").set_value("unit-cube").run()
    _compare(app)
    app.selectbox(key="compare:focus").set_value("Coverage").run()
    app.radio(key="compare:coordinates").set_value("unit-cube").run()
    app.selectbox(key="augment:method").set_value("maxpro").run()
    _augment(app)
    _select_generated(app)
    assert not app.exception
    return {
        key: app.session_state[key]
        for key in ("design", "comparison", "augment_result", "select_result")
    }


def _assert_kept(app: AppTest, results: dict[str, Any]) -> None:
    assert not app.exception
    for key, value in results.items():
        assert app.session_state[key] is value, key
    assert table_space(app) == text_space(BOUNDS_TEXT)
    assert app.text_input(key="seed").value == "7"
    assert app.selectbox(key="method").value == "lhs"
    assert app.radio(key="plot_coordinates").value == "unit-cube"
    assert app.multiselect(key="compare:methods").value == ["sobol", "lhs", "maxpro"]
    assert app.number_input(key="compare:repeats").value == 2
    assert app.selectbox(key="compare:focus").value == "Coverage"
    assert app.radio(key="compare:coordinates").value == "unit-cube"
    assert app.selectbox(key="augment:method").value == "maxpro"
    assert app.number_input(key="augment:n_new").value == 5
    assert app.radio(key="select:source").value == "generate"
    assert app.text_area(key="select:constraints").value == CONSTRAINT
    assert app.number_input(key="select:n").value == 5
    assert app.session_state["augment:rows"]["d0"] == EXISTING[:, 0].tolist()
    assert app.session_state["select:existing:rows"]["d1"] == EXISTING[:, 1].tolist()
    # Every result is still current: no tab asks to run again.
    for tab in app.tabs:
        assert not any("入力が変更されました" in text for text in _texts(tab, "info"))
        assert not any("Inputs changed" in text for text in _texts(tab, "info"))
    assert len(app.main.get("download_button")) == 2 + (3 + 2 * 3) + 3 + 4


def test_round_trips_keep_inputs_and_results_on_every_tab() -> None:
    app = _app("en")
    results = _fill_every_tab(app)
    english = {tab.label: _texts(tab, "subheader") for tab in app.tabs}
    _switch(app, "ja")
    _assert_kept(app, results)
    assert [tab.label for tab in app.tabs] == [
        "生成",
        "手法の比較",
        "点の追加",
        "制約・候補から選択",
    ]
    assert app.selectbox(key="compare:focus").proto.raw_value == "被覆"
    assert _texts(app.tabs[3], "subheader")[0].startswith("生成した候補点")
    _switch(app, "en")
    _assert_kept(app, results)
    assert {tab.label: _texts(tab, "subheader") for tab in app.tabs} == english
    _switch(app, "ja")
    _assert_kept(app, results)
    # The results still download, and a rerun of each tab gives the same one.
    app.button(key="select_run").click().run()
    assert np.array_equal(
        app.session_state["select_result"].selection.indices,
        results["select_result"].selection.indices,
    )


def test_round_trip_keeps_uploaded_candidates() -> None:
    app = _app("en")
    app.radio(key="select:source").set_value("upload").run()
    _upload(app, "select:candidates:upload", "pool.csv", POOL_CSV)
    app.number_input(key="select:n").set_value(3).run()
    app.button(key="select_run").click().run()
    result = app.session_state["select_result"]
    languages: tuple[i18n.Language, ...] = ("ja", "en", "ja")
    for language in languages:
        _switch(app, language)
        assert app.radio(key="select:source").value == "upload"
        assert app.session_state["select:candidates:file"] == ("pool.csv", POOL_CSV)
        assert app.session_state["select_result"] is result
        assert not _texts(app.tabs[3], "info")
    assert (
        _texts(app.tabs[3], "subheader")[0] == "候補点 15 個から 3 点を選択（maximin）"
    )


def test_selected_points_do_not_depend_on_language() -> None:
    picks = []
    for language in i18n.LANGUAGES:
        app = _app(language)
        picks.append(_select_generated(app).selection.indices.tolist())
        assert app.session_state["augment:rows"] == {"d0": [None], "d1": [None]}
    assert picks[0] == picks[1]
