"""End-to-end tests of the Select tab's generated pool and constraints.

The pool and selection made through the widgets must equal
:func:`optiseed.api.feasible_candidates` followed by :func:`optiseed.api.select`
with the same inputs, and uploaded candidates filtered by a constraint must
keep their file row numbers.
"""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

pytest.importorskip("streamlit")

from gui_bounds import set_bounds
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.gui import APP_PATH, candidates, i18n, selection, state
from optiseed.gui import app as gui_app
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200"
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
CONSTRAINT = "width + height / 50 <= 3"
GRID = np.array(
    [[x, y] for x in (-5.0, -2.5, 0.0, 2.5, 5.0) for y in (100.0, 150.0, 200.0)]
)
EXISTING = np.array([[-5.0, 100.0], [1.0, 120.0]])
N_SELECT = 4
SEED = 7
STALE = "Inputs changed"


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


def _all(points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    return np.ones(points.shape[0], dtype=bool)


def _app(seed: str = str(SEED)) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    set_bounds(app, BOUNDS_TEXT)
    app.text_input(key="seed").input(seed)
    app.number_input(key="select:n").set_value(N_SELECT).run()
    assert not app.exception
    return app


def _tab(app: AppTest) -> Any:
    tab = app.tabs[3]
    assert tab.label == "Constraints & Select"
    return tab


def _errors(app: AppTest) -> list[str]:
    return [error.value for error in _tab(app).error]


def _captions(app: AppTest) -> list[str]:
    return [caption.value for caption in _tab(app).caption]


def _infos(app: AppTest) -> list[str]:
    return [info.value for info in _tab(app).info]


def _downloads(app: AppTest) -> dict[str, Any]:
    return {button.proto.label: button for button in _tab(app).get("download_button")}


def _download_bytes(media: list[MemoryMediaFileStorage], button: Any) -> bytes:
    name = button.proto.url.rsplit("/", 1)[-1]
    return bytes(media[-1].get_file(name).content)


def _constrain(app: AppTest, text: str) -> None:
    app.text_area(key="select:constraints").input(text).run()
    assert not app.exception


def _select(app: AppTest) -> selection.SelectResult:
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["select_result"]
    assert isinstance(result, selection.SelectResult)
    return result


def _shown(app: AppTest) -> bool:
    return bool(_tab(app).get("download_button"))


def test_generate_is_the_default_source_and_samples_the_whole_space(
    media: list[MemoryMediaFileStorage],
) -> None:
    app = _app()
    assert app.radio(key="select:source").value == candidates.GENERATE
    assert "select:candidates:upload" not in [u.key for u in app.file_uploader]
    assert "Set the inputs and press Select." in _captions(app)
    assert f"Pool: {10 * N_SELECT} candidates" in " ".join(_captions(app))
    placeholder = app.text_area(key="select:constraints").placeholder
    assert placeholder.splitlines()[0] == "width + height <= 150"
    result = _select(app)
    pool = api.feasible_candidates(SPACE, _all, 10 * N_SELECT, seed=SEED)
    assert result.pool is not None
    np.testing.assert_array_equal(result.pool.points, pool.points)
    assert result.pool.constraint_text is None
    assert result.selection == api.select(pool.points, N_SELECT, space=SPACE)
    assert any(
        f"Generated {10 * N_SELECT} candidates in the full space (seed {SEED})."
        in caption
        for caption in _captions(app)
    )
    downloads = _downloads(app)
    assert set(downloads) == {
        "Download selected points (CSV)",
        "Download selected indices (CSV)",
        "Download candidate pool (CSV)",
    }
    pool_csv = _download_bytes(media, downloads["Download candidate pool (CSV)"])
    assert pool_csv == state.array_csv(pool.points, SPACE)
    # The selected indices are rows of the pool download.
    assert _download_bytes(
        media, downloads["Download selected indices (CSV)"]
    ) == selection.indices_csv(result.selection)
    np.testing.assert_array_equal(
        pool.points[result.selection.indices], result.selection.points
    )
    subheaders = [header.value for header in _tab(app).subheader]
    assert (
        f"{N_SELECT} of {10 * N_SELECT} generated candidates selected"
        in (subheaders[0])
    )
    # Without a constraint the whole space is evaluated, as before.
    assert result.region == "space"
    assert result.report == api.evaluate_points(result.selection.points, space=SPACE)
    assert result.report.centered_discrepancy is not None
    assert result.report.region_fraction is None
    assert not any("Measured" in caption for caption in _captions(app))
    report = _tab(app).dataframe[-1].value
    assert "not applicable" not in list(report["value"])
    assert "n_infeasible" not in list(report["metric"])


def test_generate_inside_constraints_matches_library() -> None:
    app = _app()
    _constrain(app, CONSTRAINT + "\n# comment")
    app.number_input(key="select:ratio").set_value(5).run()
    app.selectbox(key="select:criterion").set_value("maxpro").run()
    result = _select(app)
    text = CONSTRAINT + "\n# comment"
    pool = api.feasible_candidates(SPACE, text, 5 * N_SELECT, seed=SEED)
    assert result.pool is not None
    np.testing.assert_array_equal(result.pool.points, pool.points)
    assert result.pool.constraint_text == text
    assert (result.pool.n_accepted, result.pool.n_evaluated) == (
        pool.n_accepted,
        pool.n_evaluated,
    )
    expected = api.select(
        pool.points,
        N_SELECT,
        space=SPACE,
        config=api.SelectConfig(criterion="maxpro"),
    )
    assert result.selection == expected
    points = result.selection.points
    assert bool((points[:, 0] + points[:, 1] / 50 <= 3).all())
    assert any(
        f"Generated {5 * N_SELECT} candidates" in c
        and f"{pool.n_accepted:,} of {pool.n_evaluated:,} tested points feasible, "
        f"{100 * pool.feasible_fraction:.3g}%"
        in c
        and f"seed {SEED}" in c
        for c in _captions(app)
    )
    # Unselected pool points are drawn behind the selection.
    assert result.unselected.shape == (5 * N_SELECT - N_SELECT, 2)


def test_small_nonzero_feasible_fraction_not_rounded_to_zero() -> None:
    app = _app(seed="42")
    set_bounds(app, "x0, 0, 1")
    app.number_input(key="select:n").set_value(1).run()
    # A product of columns is not a linear row, so the sampling box stays the
    # whole range and the acceptance fraction stays tiny.
    _constrain(app, "x0 * x0 < 0.00000001")
    result = _select(app)
    assert result.pool is not None
    assert 0 < result.pool.feasible_fraction < 0.0005
    expected_pct = f"{100 * result.pool.feasible_fraction:.3g}%"
    assert expected_pct != "0%"
    assert any(
        f"{result.pool.n_accepted:,} of {result.pool.n_evaluated:,} tested points "
        f"feasible, {expected_pct}" in c
        for c in _captions(app)
    )


def test_existing_points_with_generated_pool() -> None:
    app = _app()
    _constrain(app, CONSTRAINT)
    app.file_uploader(key="select:existing:upload").upload(
        "existing.csv", state.array_csv(EXISTING, SPACE), "text/csv"
    ).run()
    result = _select(app)
    pool = api.feasible_candidates(SPACE, CONSTRAINT, 10 * N_SELECT, seed=SEED)
    expected = api.select(pool.points, N_SELECT, space=SPACE, existing=EXISTING)
    assert result.selection == expected
    assert result.selection.n_existing == 2
    assert len(_downloads(app)) == 4


def test_constrained_pool_is_evaluated_inside_the_constraint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = api.evaluate_points

    def counting(*args: Any, **kwargs: Any) -> api.QualityReport:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "evaluate_points", counting)
    app = _app()
    _constrain(app, CONSTRAINT)
    app.file_uploader(key="select:existing:upload").upload(
        "existing.csv", state.array_csv(EXISTING, SPACE), "text/csv"
    ).run()
    result = _select(app)
    assert len(calls) == 1
    combined = result.combined.points
    expected = original(combined, space=SPACE, constraint=CONSTRAINT)
    assert result.region == "constraint"
    assert result.report == expected
    # The second existing point (1 + 120 / 50 > 3) violates the constraint.
    assert expected.n_infeasible == 1
    assert expected.region_fraction is not None
    assert expected.centered_discrepancy is None
    captions = _captions(app)
    assert (
        "Measured inside the region that satisfies the constraints: the "
        "covering radius looks for empty gaps only there."
    ) in captions
    percent = f"{100 * expected.region_fraction:.3g}"
    assert (
        f"About {percent}% of the search space satisfies the constraints (estimate)."
    ) in captions
    assert (
        f"1 of the {N_SELECT + 2} evaluated points do not satisfy the constraints. "
        "Selected points always do; existing points are used as given."
    ) in captions
    report = _tab(app).dataframe[-1].value
    values = dict(zip(report["metric"], report["value"], strict=True))
    assert values["centered_discrepancy"] == "not applicable"
    assert values["covering_radius"] == repr(expected.covering_radius)
    # Region descriptors are captions, not rows of the metric table.
    assert not set(state.REGION_FIELDS) & set(values)
    assert "numeric_min_distance" not in values
    # Reruns, such as a language change, reuse the stored report.
    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    assert len(calls) == 1
    captions = [caption.value for caption in app.tabs[3].caption]
    assert (
        "制約を満たす範囲の中で品質を測っています。被覆半径は、その範囲の中の"
        "空白だけを対象にします。"
    ) in captions
    fraction = f"探索空間のおよそ {percent}% が制約を満たします（推定値）。"  # noqa: RUF001
    assert fraction in captions
    assert (
        f"評価した {N_SELECT + 2} 点のうち 1 点が制約を満たしていません。"
        "選択した点は必ず制約を満たします。既存の点はそのまま使います。"
    ) in captions
    assert any(
        caption.startswith("対象外: `centered_discrepancy` は点を探索空間全体と")
        for caption in captions
    )


def test_feasible_existing_points_are_reported_as_feasible() -> None:
    app = _app()
    _constrain(app, CONSTRAINT)
    result = _select(app)
    assert result.report is not None
    assert result.report.n_infeasible == 0
    assert "All evaluated points satisfy the constraints." in _captions(app)


def test_blank_seed_draws_and_shows_a_seed() -> None:
    app = _app(seed="")
    first = _select(app)
    assert first.pool is not None
    assert any(f"seed {first.pool.seed}" in c for c in _captions(app))
    pool = api.feasible_candidates(SPACE, _all, 10 * N_SELECT, seed=first.pool.seed)
    np.testing.assert_array_equal(first.pool.points, pool.points)
    # The result stays on show, and every Select draws a fresh pool.
    app.run()
    assert _shown(app)
    second = _select(app)
    assert second.pool is not None and second.pool is not first.pool


def test_pool_is_cached_by_its_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    original = api.feasible_candidates

    def counting(*args: Any, **kwargs: Any) -> api.FeasibleCandidates:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "feasible_candidates", counting)
    app = _app()
    _constrain(app, CONSTRAINT)
    first = _select(app)
    assert len(calls) == 1
    # Chart reruns and changes outside the pool's inputs do not regenerate it.
    app.run()
    app.selectbox(key="select:criterion").set_value("maxpro").run()
    second = _select(app)
    assert len(calls) == 1
    assert second.pool is first.pool
    app.number_input(key="select:ratio").set_value(4).run()
    _select(app)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change", ["constraint", "ratio", "seed", "source", "max_candidates", "n"]
)
def test_changed_generation_inputs_hide_previous_result(change: str) -> None:
    app = _app()
    _constrain(app, CONSTRAINT)
    _select(app)
    assert _shown(app)
    if change == "constraint":
        _constrain(app, CONSTRAINT + " ")
    elif change == "ratio":
        app.number_input(key="select:ratio").set_value(9).run()
    elif change == "seed":
        app.text_input(key="seed").input("8").run()
    elif change == "source":
        app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    elif change == "max_candidates":
        app.number_input(key="select:max_candidates").set_value(4096).run()
    else:
        app.number_input(key="select:n").set_value(N_SELECT + 1).run()
    assert not app.exception
    assert not _shown(app)
    if change == "source":
        app.file_uploader(key="select:candidates:upload").upload(
            "grid.csv", state.array_csv(GRID, SPACE), "text/csv"
        ).run()
    assert len([info for info in _infos(app) if STALE in info]) == 1


def test_invalid_constraint_blocks_select() -> None:
    app = _app()
    _constrain(app, CONSTRAINT)
    _select(app)
    _constrain(app, "width <= 1\nheigth >= 120")
    errors = _errors(app)
    assert len(errors) == 1
    assert errors[0].startswith("line 2, column 1: unknown name 'heigth'")
    assert app.button(key="select_run").disabled
    assert not _shown(app)
    assert len([info for info in _infos(app) if STALE in info]) == 1
    # Fixing the text enables Select again.
    _constrain(app, "width <= 1\nheight >= 120")
    assert _errors(app) == []
    assert not app.button(key="select_run").disabled
    assert _select(app).pool is not None


def test_unsatisfiable_constraint_reports_the_library_error() -> None:
    app = _app()
    _constrain(app, "width * width > 36")
    app.number_input(key="select:max_candidates").set_value(256).run()
    app.button(key="select_run").click().run()
    assert not app.exception
    errors = _errors(app)
    assert len(errors) == 1
    assert "expected 40 feasible points, got 0 from 256 candidates" in errors[0]
    assert "raise **Maximum points to test** (under **Search limit**)" in errors[0]
    assert "select_result" not in app.session_state


def test_unsatisfiable_linear_constraint_reports_the_library_error() -> None:
    app = _app()
    _constrain(app, "width > 6")
    app.number_input(key="select:max_candidates").set_value(256).run()
    app.button(key="select_run").click().run()
    assert not app.exception
    errors = _errors(app)
    assert len(errors) == 1
    assert errors[0] == (
        "the linear constraint lines appear to have no solution inside the bounds "
        "(0 of 256 tested candidates passed); check the constraints or parameter "
        "bounds"
    )
    assert "select_result" not in app.session_state


def test_pool_larger_than_budget_is_an_error() -> None:
    app = _app()
    app.number_input(key="select:max_candidates").set_value(10).run()
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == [
        "expected at most `max_candidates` (10) candidates, got 40. "
        + i18n.translate("en", "select.budget.hint")
    ]


def test_uploaded_candidates_filtered_by_constraint(
    media: list[MemoryMediaFileStorage],
) -> None:
    app = _app()
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    app.file_uploader(key="select:candidates:upload").upload(
        "grid.csv", state.array_csv(GRID, SPACE), "text/csv"
    ).run()
    _constrain(app, CONSTRAINT)
    mask = GRID[:, 0] + GRID[:, 1] / 50 <= 3
    assert (
        f"{int(mask.sum())} of {GRID.shape[0]} uploaded candidate(s) satisfy "
        "the constraints."
    ) in _captions(app)
    result = _select(app)
    local = api.select(GRID[mask], N_SELECT, space=SPACE)
    rows = np.flatnonzero(mask)[local.indices]
    assert result.selection.indices.tolist() == rows.tolist()
    np.testing.assert_array_equal(result.selection.points, GRID[rows])
    assert result.pool is None
    table = _tab(app).dataframe[1].value
    assert list(table["index"]) == rows.tolist()
    # The candidates passing the constraint are the evaluated region.
    assert result.region == "candidates"
    assert result.report == api.evaluate_points(
        result.selection.points, space=SPACE, reference_points=GRID[mask]
    )
    assert (
        f"Measured over the {int(mask.sum())} candidate(s): the covering radius "
        "is the largest distance from a candidate to its nearest point (exact)."
    ) in _captions(app)
    downloads = _downloads(app)
    assert "Download candidate pool (CSV)" not in downloads
    assert (
        _download_bytes(media, downloads["Download selected indices (CSV)"])
        == "".join(f"{line}\n" for line in ["index", *map(str, rows)]).encode()
    )
    subheaders = [header.value for header in _tab(app).subheader]
    assert (
        f"{N_SELECT} of {int(mask.sum())} candidates satisfying the constraints "
        f"(of {GRID.shape[0]}) selected"
    ) in subheaders[0]
    # Unselected passing candidates only are drawn behind the selection.
    assert result.unselected.shape == (int(mask.sum()) - N_SELECT, 2)
    # Without the constraint, the upload behaves as before.
    _constrain(app, "")
    assert len([info for info in _infos(app) if STALE in info]) == 1
    unfiltered = _select(app)
    assert unfiltered.selection == api.select(GRID, N_SELECT, space=SPACE)
    assert unfiltered.n_uploaded is None


def test_constraint_no_uploaded_candidate_satisfies() -> None:
    app = _app()
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    app.file_uploader(key="select:candidates:upload").upload(
        "grid.csv", state.array_csv(GRID, SPACE), "text/csv"
    ).run()
    _constrain(app, "width > 5")
    app.button(key="select_run").click().run()
    assert _errors(app) == [
        "expected at least one candidate satisfying the constraints, got none of 15"
    ]


def test_constraint_with_invalid_bounds() -> None:
    app = _app()
    _constrain(app, CONSTRAINT)
    set_bounds(app, "width, 5, -5")
    app.run()
    assert not app.exception
    assert _errors(app) == []
    app.button(key="select_run").click().run()
    assert _errors(app) == [i18n.translate("en", gui_app.INVALID_BOUNDS)]


def test_generate_and_augment_tabs_point_to_select() -> None:
    app = _app()
    for index in (0, 2):
        captions = [c.value for c in app.tabs[index].caption]
        assert i18n.translate("en", gui_app.CONSTRAINED_HINT) in captions


def _hint_shown(app: AppTest) -> bool:
    return i18n.translate("en", gui_app.UNCONSTRAINED_HINT) in _infos(app)


def test_unconstrained_pool_points_to_generate_and_augment() -> None:
    app = _app()
    assert _hint_shown(app)
    # A comment-only text has no conditions.
    _constrain(app, "# none yet")
    assert _hint_shown(app)
    _constrain(app, CONSTRAINT)
    assert not _hint_shown(app)
    # An invalid constraint shows its error instead.
    _constrain(app, "width +")
    assert not _hint_shown(app)
    _constrain(app, "")
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    assert not _hint_shown(app)


def test_unconstrained_hint_needs_valid_bounds() -> None:
    app = _app()
    set_bounds(app, "width, 5, -5")
    app.run()
    assert not app.exception
    assert not _hint_shown(app)


def _upload_grid(app: AppTest, points: npt.NDArray[np.float64] = GRID) -> None:
    app.file_uploader(key="select:candidates:upload").upload(
        "grid.csv", state.array_csv(points, SPACE), "text/csv"
    ).run()
    assert not app.exception


def test_source_round_trip_drops_the_uploaded_file() -> None:
    app = _app()
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    _upload_grid(app)
    _select(app)
    assert _shown(app)
    app.radio(key="select:source").set_value(candidates.GENERATE).run()
    assert "select:candidates:file" not in app.session_state
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    assert not app.exception
    # The uploader is empty again, and so are the candidates.
    assert not _shown(app)
    assert not any("candidate(s) from grid.csv" in c for c in _captions(app))
    app.button(key="select_run").click().run()
    assert "select_result" not in app.session_state
    assert _errors(app) == [i18n.translate("en", gui_app.NO_CANDIDATES)]


def test_comment_edit_makes_the_result_stale() -> None:
    app = _app()
    _select(app)
    assert _shown(app)
    _constrain(app, "# nothing yet")
    assert not _shown(app)
    assert len([info for info in _infos(app) if STALE in info]) == 1


def test_changed_filtered_out_row_makes_the_result_stale() -> None:
    app = _app()
    app.radio(key="select:source").set_value(candidates.UPLOAD).run()
    _upload_grid(app)
    _constrain(app, CONSTRAINT)
    _select(app)
    assert _shown(app)
    changed = GRID.copy()
    failing = int(np.flatnonzero(GRID[:, 0] + GRID[:, 1] / 50 > 3)[0])
    changed[failing, 1] = 199.0  # still filtered out
    assert changed[failing, 0] + changed[failing, 1] / 50 > 3
    _upload_grid(app, changed)
    assert not _shown(app)
    assert len([info for info in _infos(app) if STALE in info]) == 1


NARROW_BOUNDS = "x0, 0, 100\nx1, 0, 100"
NARROW_SPACE = api.Space(np.array([[0.0, 100.0], [0.0, 100.0]]))
NARROW = "abs(x0 - x1 - 70) < 0.001"
NARROW_EXISTING = np.array([[50.0, 50.0]])  # violates NARROW


def _narrow_app() -> AppTest:
    app = _app(seed="6")
    set_bounds(app, NARROW_BOUNDS)
    app.number_input(key="select:n").set_value(1).run()
    _constrain(app, NARROW)
    app.file_uploader(key="select:existing:upload").upload(
        "existing.csv", state.array_csv(NARROW_EXISTING, NARROW_SPACE), "text/csv"
    ).run()
    assert not app.exception
    return app


def test_region_too_small_for_probes_falls_back_to_the_pool(
    media: list[MemoryMediaFileStorage],
) -> None:
    # The fixed probe stream finds no point of this thin band, so the
    # constrained evaluation raises; the selection must survive it.
    with pytest.raises(ValueError, match="feasible probe"):
        api.evaluate_points(NARROW_EXISTING, space=NARROW_SPACE, constraint=NARROW)
    app = _narrow_app()
    result = _select(app)
    pool = api.feasible_candidates(NARROW_SPACE, NARROW, 10, seed=6)
    assert result.pool is not None
    np.testing.assert_array_equal(result.pool.points, pool.points)
    assert result.selection == api.select(
        pool.points, 1, space=NARROW_SPACE, existing=NARROW_EXISTING
    )
    assert result.region == "pool"
    assert result.n_infeasible == 1
    expected = api.evaluate_points(
        result.combined.points, space=NARROW_SPACE, reference_points=pool.points
    )
    assert result.report == expected
    downloads = _downloads(app)
    assert len(downloads) == 4
    assert _download_bytes(
        media, downloads["Download selected points (CSV)"]
    ) == selection.selected_csv(result.selection)
    assert len(_tab(app).dataframe) >= 2  # the selected points and the report
    captions = _captions(app)
    assert (
        "The region that satisfies the constraints fills too little of the "
        "search space for the usual covering-radius check, as is always the "
        "case with a linear equality between `continuous` parameters. The "
        "covering radius is measured over the 10 generated candidate(s) "
        "instead, which all satisfy the constraints. The share of the search "
        "space that satisfies the constraints is not available."
    ) in captions
    assert (
        "1 of the 2 evaluated points do not satisfy the constraints. "
        "Selected points always do; existing points are used as given."
    ) in captions
    assert not any("of the search space satisfies" in c for c in captions)
    report = _tab(app).dataframe[-1].value
    values = dict(zip(report["metric"], report["value"], strict=True))
    assert values["covering_radius"] == repr(expected.covering_radius)
    assert values["centered_discrepancy"] == "not applicable"
    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    captions = [caption.value for caption in app.tabs[3].caption]
    assert (
        "制約を満たす範囲が探索空間に比べて小さすぎるため、通常の方法では"
        "被覆半径を測れません（`continuous` のパラメータの線形の等式では必ず"  # noqa: RUF001
        "こうなります）。代わりに、生成した候補点 10 個（すべて制約を"  # noqa: RUF001
        "満たします）に対して被覆半径を測っています。探索空間のうち制約を"  # noqa: RUF001
        "満たす割合は求められません。"
    ) in captions
    assert (
        "評価した 2 点のうち 1 点が制約を満たしていません。"
        "選択した点は必ず制約を満たします。既存の点はそのまま使います。"
    ) in captions
    assert len(app.tabs[3].get("download_button")) == 4


def test_failed_evaluation_keeps_the_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(*args: Any, **kwargs: Any) -> api.QualityReport:
        raise ValueError("expected a report, got none.")

    monkeypatch.setattr(api, "evaluate_points", failing)
    app = _narrow_app()
    result = _select(app)
    assert result.report is None
    assert result.evaluation_error == "expected a report, got none."
    assert len(_downloads(app)) == 4
    warnings = [warning.value for warning in _tab(app).warning]
    assert (
        "The quality report could not be computed: expected a report, got none. "
        "The selection above is kept."
    ) in warnings
    captions = _captions(app)
    assert any(c.startswith("The region that satisfies") for c in captions)
    assert any(c.startswith("1 of the 2 evaluated points") for c in captions)
    app.radio(key="language").set_value("ja").run()
    assert not app.exception
    assert (
        "品質レポートを計算できませんでした: expected a report, got none. "
        "上の選択結果はそのまま使えます。"
    ) in [warning.value for warning in app.tabs[3].warning]
