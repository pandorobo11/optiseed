"""End-to-end tests of the Select tab with linear equality constraints.

An equality between continuous parameters leaves practically no volume, so the
pool comes from hit-and-run alone and the quality report is measured over the
generated candidates. Equalities of integer parameters keep the usual path.
"""

# ruff: noqa: RUF001 (Japanese text uses full-width parentheses)

from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from gui_bounds import SPACE_PREFIX, set_bounds, table_key
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import APP_PATH, selection, state
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "a, 0, 1\nb, 0, 1\nc, 0, 1"
SPACE = api.Space(np.array([[0.0, 1.0]] * 3), ("a", "b", "c"))
EQUALITY = "a + b + c == 1"
N_SELECT = 4
N_POOL = 10 * N_SELECT
SEED = 7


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


def _app(*, language: str | None = None) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    if language is not None:
        app.query_params["lang"] = language
    app.run()
    set_bounds(app, BOUNDS_TEXT)
    app.text_input(key="seed").input(str(SEED))
    app.number_input(key="select:n").set_value(N_SELECT).run()
    assert not app.exception
    return app


def _set_rows(app: AppTest, rows: list[dict[str, object]]) -> None:
    n_rows = len(app.session_state[f"{SPACE_PREFIX}:rows"]["name"])
    app.session_state[table_key(app)] = {
        "edited_rows": {},
        "added_rows": rows,
        "deleted_rows": list(range(n_rows)),
    }
    app.run()
    assert not app.exception


def _constrain(app: AppTest, text: str) -> None:
    app.text_area(key="select:constraints").input(text).run()
    assert not app.exception


def _errors(app: AppTest) -> list[str]:
    return [error.value for error in app.tabs[3].error]


def _captions(app: AppTest) -> list[str]:
    return [caption.value for caption in app.tabs[3].caption]


def _select(app: AppTest) -> selection.SelectResult:
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["select_result"]
    assert isinstance(result, selection.SelectResult)
    return result


def _failed_select(app: AppTest) -> str:
    app.button(key="select_run").click().run()
    assert not app.exception
    assert "select_result" not in app.session_state
    (error,) = _errors(app)
    return str(error)


def _download_bytes(
    app: AppTest, media: list[MemoryMediaFileStorage], label: str
) -> bytes:
    buttons: dict[str, Any] = {
        button.proto.label: button for button in app.tabs[3].get("download_button")
    }
    name = buttons[label].proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


def test_continuous_equality_end_to_end(media: list[MemoryMediaFileStorage]) -> None:
    app = _app()
    _constrain(app, EQUALITY)
    result = _select(app)
    pool = result.pool
    assert pool is not None
    expected = api.feasible_candidates(SPACE, EQUALITY, N_POOL, seed=SEED)
    np.testing.assert_array_equal(pool.points, expected.points)
    np.testing.assert_allclose(pool.points.sum(axis=1), 1.0, rtol=0, atol=1e-8)
    assert ((pool.points >= 0) & (pool.points <= 1)).all()
    assert pool.sampler == "hit-and-run"
    assert result.selection == api.select(pool.points, N_SELECT, space=SPACE)
    assert result.region == "pool"
    assert result.n_infeasible == 0
    assert result.report is not None
    assert result.report == api.evaluate_points(
        result.combined.points, space=SPACE, reference_points=pool.points
    )
    captions = _captions(app)
    assert (
        f"Generated {N_POOL} candidates by walking inside the constraints "
        f"(hit-and-run; {pool.n_accepted:,} of {pool.n_evaluated:,} tested points "
        f"feasible, {100 * pool.feasible_fraction:.3g}%; seed {SEED})."
    ) in captions
    assert (
        "The region that satisfies the constraints fills too little of the "
        "search space for the usual covering-radius check, as is always the "
        "case with a linear equality between `continuous` parameters. The "
        f"covering radius is measured over the {N_POOL} generated candidate(s) "
        "instead, which all satisfy the constraints. The share of the search "
        "space that satisfies the constraints is not available."
    ) in captions
    assert "All evaluated points satisfy the constraints." in captions
    assert not any("of the search space satisfies" in c for c in captions)
    table = app.tabs[3].dataframe[-1].value
    values = dict(zip(table["metric"], table["value"], strict=True))
    assert values["covering_radius"] == repr(result.report.covering_radius)
    for label, content in {
        "Download candidate pool (CSV)": state.array_csv(pool.points, SPACE),
        "Download selected points (CSV)": selection.selected_csv(result.selection),
        "Download selected indices (CSV)": selection.indices_csv(result.selection),
    }.items():
        assert _download_bytes(app, media, label) == content


def test_existing_point_off_the_plane_is_counted_as_violating() -> None:
    app = _app()
    _constrain(app, EQUALITY)
    existing = np.array([[0.5, 0.25, 0.25], [0.5, 0.5, 0.5]])
    app.file_uploader(key="select:existing:upload").upload(
        "existing.csv", state.array_csv(existing, SPACE), "text/csv"
    ).run()
    assert not app.exception
    result = _select(app)
    assert result.pool is not None
    assert result.region == "pool"
    assert result.n_infeasible == 1
    assert result.report == api.evaluate_points(
        result.combined.points, space=SPACE, reference_points=result.pool.points
    )
    assert (
        f"1 of the {N_SELECT + 2} evaluated points do not satisfy the "
        "constraints. Selected points always do; existing points are used as "
        "given."
    ) in _captions(app)


def test_continuous_equality_with_rejection_shows_the_library_error() -> None:
    app = _app()
    _constrain(app, EQUALITY)
    app.radio(key="select:sampler").set_value("rejection").run()
    assert _failed_select(app) == (
        "expected sampler 'auto' or 'hit-and-run' for an equality with a "
        "continuous parameter, got 'rejection'; change the sampler or use a range "
        "instead of `==`"
    )


def test_equality_with_a_log_parameter_shows_the_library_error() -> None:
    app = _app()
    _set_rows(
        app,
        [
            {"name": "a", "kind": "continuous", "lower": 0.0, "upper": 1.0},
            {"name": "b", "kind": "continuous-log", "lower": 0.01, "upper": 1.0},
        ],
    )
    _constrain(app, "a + b == 1")
    assert _failed_select(app) == (
        "expected only linear-scale continuous parameters for an equality with a "
        "continuous parameter, got 'b' (log-scale continuous); use a range instead "
        "of `==`, such as `0.99 <= a + b <= 1.01`"
    )


def test_integer_equality_in_a_mixed_space() -> None:
    app = _app()
    _set_rows(
        app,
        [
            {"name": "n", "kind": "integer", "lower": 1.0, "upper": 4.0},
            {"name": "m", "kind": "integer", "lower": 1.0, "upper": 4.0},
            {"name": "rate", "kind": "continuous-log", "lower": 0.01, "upper": 1.0},
            {"name": "solver", "kind": "categorical", "levels": "x, y"},
        ],
    )
    space = api.Space.from_parameters(
        (
            api.Integer("n", 1, 4),
            api.Integer("m", 1, 4),
            api.Continuous("rate", 0.01, 1, scale="log"),
            api.Categorical("solver", ("x", "y")),
        )
    )
    # The categorical comparison keeps its meaning next to the equality.
    constraint = 'n + m == 5\nsolver == "y"'
    _constrain(app, constraint)
    result = _select(app)
    pool = result.pool
    assert pool is not None
    expected = api.feasible_candidates(space, constraint, N_POOL, seed=SEED)
    np.testing.assert_array_equal(pool.points, expected.points)
    assert pool.sampler == "rejection"
    assert (pool.points[:, 0] + pool.points[:, 1] == 5).all()
    assert (pool.points[:, 3] == 1).all()
    assert result.region == "constraint"
    assert result.report is not None
    assert result.report == api.evaluate_points(
        result.combined.points, space=space, constraint=constraint
    )
    assert result.report.region_fraction is not None
    percent = f"{100 * result.report.region_fraction:.3g}"
    assert (
        f"About {percent}% of the search space satisfies the constraints (estimate)."
    ) in _captions(app)


def test_english_texts_explain_equalities() -> None:
    app = _app()
    assert app.text_area(key="select:constraints").help.endswith(
        "A linear equality between numeric parameters, e.g. `a + b + c == 1`, "
        "needs its own line and is met within a tiny tolerance. For a wider "
        "tolerance, write `0.999 <= a + b + c <= 1.001`."
    )
    assert any("`0 <= a - b <= 3`, `a + b + c == 1`." in c for c in _captions(app))


def test_japanese_texts_explain_equalities() -> None:
    app = _app(language="ja")
    assert app.text_area(key="select:constraints").help.endswith(
        "`a + b + c == 1` のような数値パラメータの線形の等式は、単独の行に"
        "書きます。等式はごくわずかな誤差を許して判定します。許容する誤差を"
        "広げるには `0.999 <= a + b + c <= 1.001` のように書きます。"
    )
    assert any("`0 <= a - b <= 3`、`a + b + c == 1`。" in c for c in _captions(app))
    assert app.radio(key="select:sampler").help.endswith(
        "`continuous` か `continuous-log` のパラメータを含む線形の等式には必ず"
        "点の列が必要なため、すべてのパラメータを `continuous` にしてください。"
        "このとき **自動** は最初から点の列を使い、**ランダムな点を試す** は"
        "エラーになります。"
    )
    _constrain(app, EQUALITY)
    result = _select(app)
    assert result.region == "pool"
    captions = _captions(app)
    assert (
        "制約を満たす範囲が探索空間に比べて小さすぎるため、通常の方法では"
        "被覆半径を測れません（`continuous` のパラメータの線形の等式では必ず"
        f"こうなります）。代わりに、生成した候補点 {N_POOL} 個（すべて制約を"
        "満たします）に対して被覆半径を測っています。探索空間のうち制約を"
        "満たす割合は求められません。"
    ) in captions
    assert "評価したすべての点が制約を満たしています。" in captions
