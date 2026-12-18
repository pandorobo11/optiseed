"""End-to-end tests of the Select tab's sampling method of a generated pool.

The **Search limit** expander chooses the ``sampler`` of
:class:`optiseed.api.FeasibleConfig`. The default (automatic) must keep the
rejection pools of earlier versions where rejection succeeds, every choice
must reach the library and invalidate the cached pool, and equalities and
narrow regions must work end to end.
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
from optiseed.gui import APP_PATH, i18n, selection, state
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200"
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
CONSTRAINT = "width + height / 50 <= 3"
N_SELECT = 4
SEED = 7

# Three mixture components on [0, 1] summing to one: a plane through the box.
MIXTURE_BOUNDS = "a, 0, 1\nb, 0, 1\nc, 0, 1"
MIXTURE_SPACE = api.Space(np.array([[0.0, 1.0]] * 3), ("a", "b", "c"))
MIXTURE = "a + b + c == 1"

# Seven parameters whose sum is tiny: rejection with a small limit finds too
# few points even in the tightened box, so automatic sampling switches.
NARROW_NAMES = tuple(f"x{i}" for i in range(7))
NARROW_BOUNDS = "\n".join(f"{name}, 0, 1" for name in NARROW_NAMES)
NARROW_SPACE = api.Space(np.array([[0.0, 1.0]] * 7), NARROW_NAMES)
NARROW = " + ".join(NARROW_NAMES) + " <= 0.05"
NARROW_LIMIT = 1024

EQUALITY_CAPTION = (
    "The constraints include a numeric linear equality, so the points that "
    "satisfy them form a lower-dimensional set (such as a plane) rather than a "
    "region with volume. The covering radius is therefore measured over the "
    "{n} generated candidate(s), which all satisfy the constraints, and the "
    "share of the search space that satisfies them is not shown."
)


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


def _app(bounds: str = BOUNDS_TEXT, *, language: str | None = None) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    if language is not None:
        app.query_params["lang"] = language
    app.run()
    set_bounds(app, bounds)
    app.text_input(key="seed").input(str(SEED))
    app.number_input(key="select:n").set_value(N_SELECT).run()
    assert not app.exception
    return app


def _tab(app: AppTest) -> Any:
    return app.tabs[3]


def _errors(app: AppTest) -> list[str]:
    return [error.value for error in _tab(app).error]


def _captions(app: AppTest) -> list[str]:
    return [caption.value for caption in _tab(app).caption]


def _constrain(app: AppTest, text: str) -> None:
    app.text_area(key="select:constraints").input(text).run()
    assert not app.exception


def _sample_with(app: AppTest, sampler: str) -> None:
    app.radio(key="select:sampler").set_value(sampler).run()
    assert not app.exception


def _select(app: AppTest) -> selection.SelectResult:
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["select_result"]
    assert isinstance(result, selection.SelectResult)
    return result


def _downloads(app: AppTest) -> dict[str, Any]:
    return {button.proto.label: button for button in _tab(app).get("download_button")}


def _download_bytes(media: list[MemoryMediaFileStorage], button: Any) -> bytes:
    name = button.proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


def test_sampler_widget_defaults_to_auto() -> None:
    app = _app()
    sampler = app.radio(key="select:sampler")
    assert sampler.value == "auto"
    assert sampler.label == "Sampling method"
    assert sampler.options == [
        "Automatic",
        "Test random points (rejection)",
        "Walk inside the constraints (hit-and-run)",
    ]
    assert sampler.help.startswith("Used only with constraints. **Automatic**")
    assert "each of the two methods may test" in (
        app.number_input(key="select:max_candidates").help
    )
    assert [expander.label for expander in _tab(app).expander] == ["Search limit"]


def test_default_auto_keeps_the_rejection_pool() -> None:
    app = _app()
    _constrain(app, CONSTRAINT)
    result = _select(app)
    assert result.pool is not None
    # The pool of the explicit rejection method, as before automatic sampling.
    before = api.feasible_candidates(
        SPACE,
        CONSTRAINT,
        10 * N_SELECT,
        seed=SEED,
        config=api.FeasibleConfig(sampler="rejection"),
    )
    np.testing.assert_array_equal(result.pool.points, before.points)
    assert result.pool.sampler == "rejection"
    assert (result.pool.n_evaluated, result.pool.n_accepted) == (
        before.n_evaluated,
        before.n_accepted,
    )
    assert (
        f"Generated {10 * N_SELECT} candidates by testing random points "
        f"({before.n_accepted:,} of {before.n_evaluated:,} tested points feasible, "
        f"{100 * before.feasible_fraction:.3g}%; seed {SEED})."
    ) in _captions(app)


@pytest.mark.parametrize("sampler", ["rejection", "hit-and-run"])
def test_sampler_reaches_the_library_and_invalidates_the_pool(
    monkeypatch: pytest.MonkeyPatch, sampler: str
) -> None:
    configs: list[api.FeasibleConfig | None] = []
    original = api.feasible_candidates

    def recording(*args: Any, **kwargs: Any) -> api.FeasibleCandidates:
        configs.append(kwargs.get("config"))
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "feasible_candidates", recording)
    app = _app()
    _constrain(app, CONSTRAINT)
    first = _select(app)
    assert [config.sampler for config in configs if config] == ["auto"]
    # Another method hides the result and regenerates the pool.
    _sample_with(app, sampler)
    assert not _tab(app).get("download_button")
    assert any("Inputs changed" in info.value for info in _tab(app).info)
    second = _select(app)
    assert [config.sampler for config in configs if config] == ["auto", sampler]
    assert second.pool is not None and second.pool is not first.pool
    expected = original(
        SPACE,
        CONSTRAINT,
        10 * N_SELECT,
        seed=SEED,
        config=api.FeasibleConfig(sampler=sampler),  # type: ignore[arg-type]
    )
    np.testing.assert_array_equal(second.pool.points, expected.points)
    assert second.pool.sampler == sampler
    # The same method reuses the pool on the next Select.
    assert _select(app).pool is second.pool
    assert len(configs) == 2


def test_sampler_does_not_matter_without_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = api.feasible_candidates

    def counting(*args: Any, **kwargs: Any) -> api.FeasibleCandidates:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "feasible_candidates", counting)
    app = _app()
    first = _select(app)
    _sample_with(app, "hit-and-run")
    # The whole space is sampled the same way: the result stays current.
    assert _tab(app).get("download_button")
    assert _select(app).pool is first.pool
    assert len(calls) == 1


def test_equality_constraint_end_to_end(media: list[MemoryMediaFileStorage]) -> None:
    app = _app(MIXTURE_BOUNDS)
    _constrain(app, MIXTURE)
    result = _select(app)
    pool = result.pool
    assert pool is not None
    expected = api.feasible_candidates(MIXTURE_SPACE, MIXTURE, 10 * N_SELECT, seed=SEED)
    np.testing.assert_array_equal(pool.points, expected.points)
    assert pool.sampler == "hit-and-run"
    np.testing.assert_allclose(pool.points.sum(axis=1), 1.0, atol=1e-9)
    assert ((pool.points >= 0) & (pool.points <= 1)).all()
    assert result.selection == api.select(pool.points, N_SELECT, space=MIXTURE_SPACE)
    np.testing.assert_allclose(result.selection.points.sum(axis=1), 1.0, atol=1e-9)
    assert (
        f"Generated {10 * N_SELECT} candidates by walking inside the constraints "
        f"(hit-and-run; {pool.n_accepted:,} of {pool.n_evaluated:,} tested points "
        f"feasible, {100 * pool.feasible_fraction:.3g}%; seed {SEED})."
    ) in _captions(app)
    # The plane has no volume: measured over the generated pool directly.
    assert result.region == "equality"
    assert result.report == api.evaluate_points(
        result.combined.points, space=MIXTURE_SPACE, reference_points=pool.points
    )
    captions = _captions(app)
    assert EQUALITY_CAPTION.format(n=10 * N_SELECT) in captions
    assert "All evaluated points satisfy the constraints." in captions
    assert not any("too small" in caption for caption in captions)
    assert not any("of the search space satisfies" in c for c in captions)
    report = _tab(app).dataframe[-1].value
    values = dict(zip(report["metric"], report["value"], strict=True))
    assert values["covering_radius"] == repr(result.report.covering_radius)
    downloads = _downloads(app)
    assert _download_bytes(
        media, downloads["Download candidate pool (CSV)"]
    ) == state.array_csv(pool.points, MIXTURE_SPACE)
    assert _download_bytes(
        media, downloads["Download selected indices (CSV)"]
    ) == selection.indices_csv(result.selection)
    assert _download_bytes(
        media, downloads["Download selected points (CSV)"]
    ) == state.array_csv(result.selection.points, MIXTURE_SPACE)


def test_equality_with_existing_points_counts_the_infeasible_ones() -> None:
    app = _app(MIXTURE_BOUNDS)
    _constrain(app, MIXTURE)
    existing = np.array([[0.0, 0.0, 0.0]])  # off the plane
    app.file_uploader(key="select:existing:upload").upload(
        "existing.csv", state.array_csv(existing, MIXTURE_SPACE), "text/csv"
    ).run()
    assert not app.exception
    result = _select(app)
    assert result.pool is not None
    assert result.region == "equality"
    assert result.n_infeasible == 1
    assert result.report == api.evaluate_points(
        result.combined.points,
        space=MIXTURE_SPACE,
        reference_points=result.pool.points,
    )
    captions = _captions(app)
    assert EQUALITY_CAPTION.format(n=10 * N_SELECT) in captions
    assert (
        f"1 of the {N_SELECT + 1} evaluated points do not satisfy the "
        "constraints. Selected points always do; existing points are used as "
        "given."
    ) in captions


def test_equality_with_rejection_shows_the_library_error() -> None:
    app = _app(MIXTURE_BOUNDS)
    _constrain(app, MIXTURE)
    _sample_with(app, "rejection")
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == [
        "expected hit-and-run for numeric equalities, got rejection"
    ]
    assert "select_result" not in app.session_state


def test_auto_switches_to_hit_and_run_in_a_narrow_region() -> None:
    app = _app(NARROW_BOUNDS)
    app.number_input(key="select:n").set_value(2).run()
    _constrain(app, NARROW)
    app.number_input(key="select:max_candidates").set_value(NARROW_LIMIT).run()
    result = _select(app)
    pool = result.pool
    assert pool is not None
    expected = api.feasible_candidates(
        NARROW_SPACE,
        NARROW,
        20,
        seed=SEED,
        config=api.FeasibleConfig(max_candidates=NARROW_LIMIT),
    )
    np.testing.assert_array_equal(pool.points, expected.points)
    assert pool.sampler == "both"
    # Both methods tested points: more than one limit in all.
    assert pool.n_evaluated > NARROW_LIMIT
    assert bool((pool.points.sum(axis=1) <= 0.05).all())
    assert (
        "Generated 20 candidates by testing random points and, as too few "
        "passed, walking inside the constraints (hit-and-run; "
        f"{pool.n_accepted:,} of {pool.n_evaluated:,} tested points feasible "
        f"across both methods, {100 * pool.feasible_fraction:.3g}%; seed {SEED})."
    ) in _captions(app)
    # Rejection alone gives up with the same limit.
    _sample_with(app, "rejection")
    app.button(key="select_run").click().run()
    assert not app.exception
    (error,) = _errors(app)
    assert error.startswith(
        f"expected 20 feasible points, got 0 from {NARROW_LIMIT} candidates"
    )


def _set_mixed_bounds(app: AppTest) -> None:
    n_rows = len(app.session_state[f"{SPACE_PREFIX}:rows"]["name"])
    app.session_state[table_key(app)] = {
        "edited_rows": {},
        "added_rows": [
            {"name": "width", "kind": "continuous", "lower": -5.0, "upper": 5.0},
            {"name": "height", "kind": "integer", "lower": 100.0, "upper": 200.0},
        ],
        "deleted_rows": list(range(n_rows)),
    }
    app.run()
    assert not app.exception


def test_hit_and_run_on_a_mixed_space_shows_the_library_error() -> None:
    app = _app()
    _set_mixed_bounds(app)
    _constrain(app, CONSTRAINT)
    # Automatic sampling stays with rejection on a mixed space.
    assert _select(app).pool is not None
    _sample_with(app, "hit-and-run")
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == [
        "expected text constraints and linear-scale continuous columns for "
        "hit-and-run or numeric equalities, got a callable or unsupported space"
    ]
    assert "select_result" not in app.session_state


def _set_log_bounds(app: AppTest) -> None:
    n_rows = len(app.session_state[f"{SPACE_PREFIX}:rows"]["name"])
    app.session_state[table_key(app)] = {
        "edited_rows": {},
        "added_rows": [
            {"name": "width", "kind": "continuous", "lower": -5.0, "upper": 5.0},
            {
                "name": "height",
                "kind": "continuous-log",
                "lower": 100.0,
                "upper": 200.0,
            },
        ],
        "deleted_rows": list(range(n_rows)),
    }
    app.run()
    assert not app.exception


def test_hit_and_run_on_a_log_scale_space_shows_the_library_error() -> None:
    app = _app()
    _set_log_bounds(app)
    _constrain(app, CONSTRAINT)
    # Automatic sampling stays with rejection on a log scale.
    result = _select(app)
    assert result.pool is not None
    assert result.pool.sampler == "rejection"
    _sample_with(app, "hit-and-run")
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == [
        "expected text constraints and linear-scale continuous columns for "
        "hit-and-run or numeric equalities, got a callable or unsupported space"
    ]
    assert "select_result" not in app.session_state


def test_sampler_help_names_numeric_equalities_and_linear_scale() -> None:
    help_text = _app().radio(key="select:sampler").help
    assert help_text == (
        "Used only with constraints. **Automatic** tests random points first "
        "and, if too few pass, switches to a chain of points that walks inside "
        "the linear constraints; with a numeric linear equality it uses the "
        "chain directly. **Test random points** never switches and does not "
        "allow numeric linear equalities. **Walk inside the constraints** "
        "always uses the chain. The chain, and so numeric linear equalities, "
        "needs every parameter to be `continuous` (linear scale): "
        "`continuous-log` and other kinds are not supported, and "
        "**Automatic** then only tests random points."
    )
    help_text = _app(language="ja").radio(key="select:sampler").help
    assert "数値パラメータどうしの線形の等式は使えません" in help_text
    assert (
        "すべてのパラメータが `continuous`（線形スケール）である必要があります。"
        "`continuous-log` などほかの種類には対応しておらず"
    ) in help_text
    for language in ("en", "ja"):
        for key in ("select.sampler.help", "select.constraints.placeholder"):
            text = i18n.translate(language, key)
            assert ("numeric linear" in text) or ("数値パラメータどうしの線形" in text)


def test_japanese_sampler_labels_and_caption() -> None:
    app = _app(MIXTURE_BOUNDS, language="ja")
    sampler = app.radio(key="select:sampler")
    assert sampler.label == "サンプリング方法"
    assert sampler.options == [
        "自動",
        "ランダムな点を試す（rejection）",
        "制約の内側を移動する（hit-and-run）",
    ]
    assert sampler.help.startswith("制約がある場合にだけ使います。")
    assert app.number_input(key="select:max_candidates").help.endswith(
        "2 つの方法がそれぞれこの数まで点を試すことがあります。"
    )
    assert "`a + b + c == 1`" in app.text_area(key="select:constraints").help
    _constrain(app, MIXTURE)
    pool = _select(app).pool
    assert pool is not None
    assert (
        f"制約の内側を移動して候補点を {10 * N_SELECT} 個生成しました"
        f"（hit-and-run、試した {pool.n_evaluated:,} 点のうち {pool.n_accepted:,} "
        f"点が制約を満たす、{100 * pool.feasible_fraction:.3g}%、シード {SEED}）。"
    ) in _captions(app)
    assert (
        "制約に数値パラメータどうしの線形の等式が含まれるため、制約を満たす点は"
        "体積のある範囲ではなく、平面のような低い次元の集合になります。そのため、"
        f"生成した候補点 {10 * N_SELECT} 個（すべて制約を満たします）に対して"
        "被覆半径を測り、探索空間のうち制約を満たす割合は表示しません。"
    ) in _captions(app)
    # The chosen method survives a language change.
    _sample_with(app, "rejection")
    app.query_params["lang"] = "en"
    app.run()
    assert not app.exception
    assert app.radio(key="select:sampler").value == "rejection"
    assert i18n.translate("en", "select.sampler.rejection") in (
        app.radio(key="select:sampler").options
    )
