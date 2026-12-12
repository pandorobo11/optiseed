"""End-to-end tests of the GUI's Augment tab driven by ``AppTest``.

The design produced through the widgets must equal :func:`optiseed.api.augment`
with the same inputs exactly.
"""

import json
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from optiseed import api
from optiseed.gui import APP_PATH, augmentation, charts, state
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200"
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
EXISTING = np.array([[-4.0, 110.0], [0.0, 150.0], [3.5, 190.0]])
CSV = b"width,height\n-4.0,110.0\n0.0,150.0\n3.5,190.0\n"
N_NEW = 5

STALE = "Inputs changed"


@pytest.fixture(autouse=True)
def _no_documentation_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DOCS_URL_ENV, raising=False)


def _app(bounds: str = BOUNDS_TEXT, seed: str = "7") -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.segmented_control(key="space:mode").set_value("Text").run()
    app.text_area(key="space:text").input(bounds)
    app.text_input(key="seed").input(seed)
    app.number_input(key="augment:n_new").set_value(N_NEW).run()
    assert not app.exception
    return app


def _tab(app: AppTest) -> Any:
    tab = app.tabs[2]
    assert tab.label == "Augment"
    return tab


def _upload(app: AppTest, name: str, data: bytes) -> None:
    mime = "application/json" if name.endswith(".json") else "text/csv"
    app.file_uploader(key="augment:upload").upload(name, data, mime).run()
    assert not app.exception


def _augment(app: AppTest) -> api.Design:
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["augment_result"]
    assert isinstance(result, augmentation.AugmentResult)
    return result.design


def _errors(app: AppTest) -> list[str]:
    return [error.value for error in _tab(app).error]


def _infos(app: AppTest) -> list[str]:
    return [info.value for info in _tab(app).info]


def _table_key(app: AppTest) -> str:
    return f"augment:table:{app.session_state['augment:version']}"


def _outputs(app: AppTest) -> tuple[int, int]:
    """Return the number of result dataframes and downloads in the tab."""
    tab = _tab(app)
    return len(tab.get("dataframe")) - 1, len(tab.get("download_button"))


def test_csv_upload_then_augment_matches_api() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    assert [s.value for s in _tab(app).success] == [
        "Loaded 3 point(s) from points.csv."
    ]
    assert app.session_state["augment:rows"] == {
        "d0": [-4.0, 0.0, 3.5],
        "d1": [110.0, 150.0, 190.0],
    }
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]
    app.selectbox(key="augment:method").set_value("best-candidate").run()
    app.number_input(
        key="augment:config:best-candidate:candidates_per_point"
    ).set_value(4).run()
    design = _augment(app)
    assert design == api.augment(
        EXISTING,
        N_NEW,
        SPACE,
        "best-candidate",
        config=api.BestCandidateConfig(candidates_per_point=4),
        seed=7,
    )
    assert design.n_existing == 3
    assert _outputs(app) == (2, 3)  # points and report (no strata); 3 downloads
    tab = _tab(app)
    downloads = {button.proto.label: button for button in tab.get("download_button")}
    assert set(downloads) == {
        "Download design (JSON)",
        "Download all points (CSV)",
        "Download new points (CSV)",
    }
    # The scatter matrix and histograms colour the two roles.
    specs = [json.loads(chart.proto.spec) for chart in tab.get("vega_lite_chart")]
    cell = specs[0]["vconcat"][1]["hconcat"][0]
    assert cell["encoding"]["color"]["scale"]["domain"] == ["existing", "new"]
    assert specs[1]["encoding"]["color"]["field"] == "role"
    assert "Colours: existing points grey" in " ".join(c.value for c in tab.caption)


def test_downloads_match_library_writers() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    design = _augment(app)
    assert state.design_json(design).startswith(b"{")
    loaded = json.loads(state.design_json(design))
    assert loaded["schema_version"] == 2 and loaded["n_existing"] == 3
    new_only = state.points_csv(design, start=3).decode().splitlines()
    assert len(new_only) == 1 + N_NEW and new_only[0] == "width,height"
    points_table = _tab(app).dataframe[1].value
    assert list(points_table.columns) == ["role", "width", "height"]
    assert list(points_table["role"]) == ["existing"] * 3 + ["new"] * N_NEW


def test_blank_seed_shows_effective_seed() -> None:
    app = _app(seed="")
    _upload(app, "points.csv", CSV)
    design = _augment(app)
    markdown = [m.value for m in _tab(app).markdown]
    assert f"Effective seed: `{design.seed}`" in markdown
    assert design == api.augment(EXISTING, N_NEW, SPACE, "gfp", seed=design.seed)
    # A blank seed stays current although every press draws a new one.
    app.radio(key="augment:plot_coordinates").set_value("Unit cube").run()
    assert _outputs(app) == (2, 3)
    assert not any(STALE in info for info in _infos(app))


def test_design_upload_with_matching_space_loads_all_points() -> None:
    previous = api.augment(EXISTING, 2, SPACE, "gfp", seed=1)
    app = _app()
    _upload(app, "design.json", state.design_json(previous))
    assert [s.value for s in _tab(app).success] == [
        "Loaded 5 point(s) from design.json."
    ]
    design = _augment(app)
    assert design.n_existing == 5
    assert design == api.augment(previous.points, N_NEW, SPACE, "gfp", seed=7)


def test_design_upload_with_other_space_offers_to_load_it() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(4, other, "sobol", seed=0)
    app = _app()
    _upload(app, "old.json", state.design_json(previous))
    errors = _errors(app)
    assert len(errors) == 1
    assert (
        "the space of 'old.json' differs from the space in the sidebar" in (errors[0])
    )
    assert app.session_state["augment:rows"] == {"d0": [None], "d1": [None]}
    # The error stays across reruns until it is resolved.
    app.run()
    assert len(_errors(app)) == 1

    app.button(key="augment:load_space").click().run()
    assert not app.exception
    assert _errors(app) == []
    assert app.segmented_control(key="space:mode").value == "Table"
    assert app.session_state["augment:rows"] == {
        "d0": previous.points[:, 0].tolist(),
        "d1": previous.points[:, 1].tolist(),
    }
    design = _augment(app)
    assert design == api.augment(previous.points, N_NEW, other, "gfp", seed=7)


def test_mismatched_design_loads_once_the_bounds_match() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(3, other, "sobol", seed=0)
    app = _app()
    _upload(app, "old.json", state.design_json(previous))
    assert len(_errors(app)) == 1
    app.text_area(key="space:text").input("a, 0, 1\nb, 0, 2").run()
    assert _errors(app) == []
    assert [s.value for s in _tab(app).success] == ["Loaded 3 point(s) from old.json."]


def test_table_entry_path() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": -4.0, "d1": 110.0}},
        "added_rows": [{"d0": 0.0, "d1": 150.0}, {"d0": 3.5, "d1": 190.0}, {}],
        "deleted_rows": [],
    }
    app.run()
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]
    app.selectbox(key="augment:method").set_value("maxpro").run()
    app.number_input(key="augment:config:maxpro:swap_iterations").set_value(30)
    app.number_input(key="augment:config:maxpro:max_iterations").set_value(10).run()
    design = _augment(app)
    assert design == api.augment(
        EXISTING,
        N_NEW,
        SPACE,
        "maxpro",
        config=api.MaxProConfig(swap_iterations=30, max_iterations=10),
        seed=7,
    )


def test_renaming_dimensions_keeps_points_and_new_dimension_count_warns() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    app.text_area(key="space:text").input("u, -5, 5\nv, 100, 200").run()
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]
    design = _augment(app)
    assert design.space.names == ("u", "v")
    assert np.array_equal(design.points[:3], EXISTING)

    app.text_area(key="space:text").input("u, -5, 5").run()
    assert not app.exception
    warnings = [w.value for w in _tab(app).warning]
    assert len(warnings) == 1 and "have 2 column(s)" in warnings[0]
    assert len(_tab(app).data_editor) == 0
    # Restoring the space shows the points again.
    app.text_area(key="space:text").input("u, -5, 5\nv, 100, 200").run()
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]

    app.text_area(key="space:text").input("u, -5, 5").run()
    app.button(key="augment:clear").click().run()
    assert app.session_state["augment:rows"] == {"d0": [None]}
    assert "0 existing point(s)." in [c.value for c in _tab(app).caption]


def test_table_edits_survive_a_dimension_change() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 1.0, "d1": 120.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    app.text_area(key="space:text").input("width, -5, 5").run()
    assert len(_tab(app).warning) == 1
    app.text_area(key="space:text").input(BOUNDS_TEXT).run()
    assert app.session_state["augment:rows"] == {"d0": [1.0], "d1": [120.0]}


def test_fractional_edits_after_the_documentation_view_are_kept() -> None:
    app = _app()
    # Integer edits, as the editor may send them, are folded as floats so the
    # editor's columns stay fractional.
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 1, "d1": 120}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    app.toggle(key="show_docs").set_value(True).run()
    app.toggle(key="show_docs").set_value(False).run()
    rows = app.session_state["augment:rows"]
    assert rows == {"d0": [1.0], "d1": [120.0]}
    assert all(type(cell) is float for cells in rows.values() for cell in cells)
    assert _augment(app).points[0].tolist() == [1.0, 120.0]
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 1.5, "d1": 120.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    design = _augment(app)
    assert design.points[0].tolist() == [1.5, 120.5]
    assert design == api.augment([[1.5, 120.5]], N_NEW, SPACE, "gfp", seed=7)


def test_removed_mismatched_design_is_not_loaded_later() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(3, other, "sobol", seed=0)
    app = _app()
    _upload(app, "points.csv", CSV)
    _upload(app, "old.json", state.design_json(previous))
    assert len(_errors(app)) == 1
    app.file_uploader(key="augment:upload").clear().run()
    assert not app.exception
    assert _errors(app) == []
    assert "augment:pending" not in app.session_state
    assert "augment:mismatch" not in app.session_state
    # The points loaded before stay; matching bounds do not load old.json.
    app.text_area(key="space:text").input("a, -5, 5\nb, 100, 200").run()
    assert [s.value for s in _tab(app).success] == []
    assert app.session_state["augment:rows"] == {
        "d0": EXISTING[:, 0].tolist(),
        "d1": EXISTING[:, 1].tolist(),
    }
    app.text_area(key="space:text").input("a, 0, 1\nb, 0, 2").run()
    assert [s.value for s in _tab(app).success] == []
    assert app.session_state["augment:rows"] == {
        "d0": EXISTING[:, 0].tolist(),
        "d1": EXISTING[:, 1].tolist(),
    }


def test_table_edits_survive_the_documentation_view() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 1.0, "d1": 120.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.selectbox(key="augment:method").set_value("maxpro").run()
    app.number_input(key="augment:config:maxpro:swap_iterations").set_value(30).run()
    app.toggle(key="show_docs").set_value(True).run()
    app.toggle(key="show_docs").set_value(False).run()
    assert not app.exception
    assert app.session_state["augment:rows"] == {"d0": [1.0], "d1": [120.0]}
    assert app.selectbox(key="augment:method").value == "maxpro"
    assert app.number_input(key="augment:config:maxpro:swap_iterations").value == 30
    assert app.number_input(key="augment:n_new").value == N_NEW


@pytest.mark.parametrize(
    ("change", "value"),
    [
        ("seed", "8"),
        ("n_new", N_NEW + 1),
        ("method", "maxpro"),
        ("config", 3),
        ("bounds", "width, -6, 5\nheight, 100, 200"),
        ("points", None),
    ],
)
def test_changed_inputs_hide_previous_result(change: str, value: Any) -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    _augment(app)
    assert _outputs(app) == (2, 3)
    if change == "seed":
        app.text_input(key="seed").input(value).run()
    elif change == "n_new":
        app.number_input(key="augment:n_new").set_value(value).run()
    elif change == "method":
        app.selectbox(key="augment:method").set_value(value).run()
    elif change == "config":
        app.number_input(key="augment:config:gfp:candidate_ratio").set_value(
            value
        ).run()
    elif change == "bounds":
        app.text_area(key="space:text").input(value).run()
    else:
        app.session_state[_table_key(app)] = {
            "edited_rows": {1: {"d0": 0.5}},
            "added_rows": [],
            "deleted_rows": [],
        }
        app.run()
    assert not app.exception
    assert _outputs(app) == (0, 0)
    assert len([info for info in _infos(app) if STALE in info]) == 1


def test_failed_augment_clears_previous_result() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    _augment(app)
    app.text_input(key="seed").input("not a seed").run()
    assert _outputs(app) == (0, 0)
    app.button(key="augment_run").click().run()
    assert not app.exception
    errors = _errors(app)
    assert len(errors) == 1 and "decimal integer" in errors[0]
    assert "augment_result" not in app.session_state
    app.text_input(key="seed").input("7").run()
    assert _outputs(app) == (0, 0)
    assert "Enter the existing points and press Augment." in [
        c.value for c in _tab(app).caption
    ]


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("pts.csv", b"a,b\n0,100\n", "'pts.csv'"),
        ("pts.csv", b"width,height\nnan,150\n", "expected a finite number"),
        ("pts.csv", b"width,height\n9,150\n", "within"),
        ("bad.json", b"{", "'bad.json'"),
    ],
)
def test_invalid_upload_shows_error(name: str, data: bytes, message: str) -> None:
    app = _app()
    _upload(app, name, data)
    errors = _errors(app)
    assert len(errors) == 1 and message in errors[0]
    assert app.session_state["augment:rows"] == {"d0": [None], "d1": [None]}


def test_augment_errors_are_shown_in_the_tab() -> None:
    app = _app()
    # No existing points.
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert "expected at least one existing point" in _errors(app)[0]

    # A point outside the bounds, entered in the table.
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 9.0, "d1": 150.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.button(key="augment_run").click().run()
    assert not app.exception
    errors = _errors(app)
    assert len(errors) == 1 and "bounds" in errors[0]


def test_partly_empty_row_is_reported() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 1.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    message = "row 1: expected a finite number for height, got an empty cell"
    assert _errors(app) == [message]
    # Clear stays available for a partly filled table.
    assert "Clear" in [button.label for button in _tab(app).button]
    # Augment does not repeat the error shown under the table.
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == [message]
    app.button(key="augment:clear").click().run()
    assert _errors(app) == []
    assert app.session_state["augment:rows"] == {"d0": [None], "d1": [None]}


def test_duplicate_exhaustion_error_is_shown() -> None:
    # Two representable values per dimension: every candidate repeats a point.
    lo = 1.0
    hi = float(np.nextafter(lo, 2.0))
    app = _app(bounds=f"a, {lo!r}, {hi!r}")
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": lo}},
        "added_rows": [{"d0": hi}],
        "deleted_rows": [],
    }
    app.run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    errors = _errors(app)
    assert len(errors) == 1
    with pytest.raises(ValueError) as expected:
        api.augment(
            [[lo], [hi]], N_NEW, api.Space(np.array([[lo, hi]]), ("a",)), "gfp", seed=7
        )
    assert errors[0] == str(expected.value)


def test_invalid_bounds_disable_the_points_input() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    app.text_area(key="space:text").input("width, 5, -5").run()
    assert not app.exception
    assert "Fix the bounds in the sidebar" in " ".join(_infos(app))
    assert len(_tab(app).data_editor) == 0
    app.button(key="augment_run").click().run()
    assert "fix the bounds first" in _errors(app)[0]
    # The points are kept for when the bounds are valid again.
    app.text_area(key="space:text").input(BOUNDS_TEXT).run()
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]


def test_upload_with_invalid_bounds_is_read_once_they_are_valid() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    _augment(app)
    app.text_area(key="space:text").input("width, 5, -5").run()
    _upload(app, "new.csv", b"width,height\n1.5,120.5\n")
    assert "Fix the bounds in the sidebar to read new.csv" in " ".join(_infos(app))
    assert app.session_state["augment:rows"] == {
        "d0": EXISTING[:, 0].tolist(),
        "d1": EXISTING[:, 1].tolist(),
    }
    app.text_area(key="space:text").input(BOUNDS_TEXT).run()
    assert not app.exception
    assert [s.value for s in _tab(app).success] == ["Loaded 1 point(s) from new.csv."]
    assert app.session_state["augment:rows"] == {"d0": [1.5], "d1": [120.5]}
    # The result of the old points is not shown for the new ones.
    assert _outputs(app) == (0, 0)
    assert len([info for info in _infos(app) if STALE in info]) == 1
    design = _augment(app)
    assert design == api.augment([[1.5, 120.5]], N_NEW, SPACE, "gfp", seed=7)


def test_only_augment_methods_are_offered() -> None:
    app = _app()
    assert app.selectbox(key="augment:method").options == api.list_augment_methods()


def test_other_tabs_are_unaffected() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    _augment(app)
    app.button(key="generate").click().run()
    assert not app.exception
    design = app.session_state["design"]
    assert design == api.sample(state.DEFAULT_N_SAMPLES, SPACE, "sobol", seed=7)
    assert app.session_state["augment_result"].design.n_existing == 3
    assert _outputs(app) == (2, 3)
    roles = charts.design_roles(app.session_state["augment_result"].design)
    assert roles.count("new") == N_NEW


def _rename(app: AppTest) -> None:
    app.text_area(key="space:text").input("u, -5, 5\nv, 100, 200").run()
    assert not app.exception


def test_edits_of_uploaded_points_survive_renaming_dimensions() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": 1.0}},
        "added_rows": [{"d0": 2.0, "d1": 130.0}],
        "deleted_rows": [1],
    }
    app.run()
    expected = [[1.0, 110.0], [3.5, 190.0], [2.0, 130.0]]
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]
    _rename(app)
    assert app.session_state["augment:rows"] == {
        "d0": [row[0] for row in expected],
        "d1": [row[1] for row in expected],
    }
    assert "3 existing point(s)." in [c.value for c in _tab(app).caption]
    design = _augment(app)
    assert design.space.names == ("u", "v")
    assert design.points[:3].tolist() == expected


def test_entered_points_survive_renaming_dimensions() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": -4.0, "d1": 110.0}},
        "added_rows": [{"d0": 0.0, "d1": 150.0}],
        "deleted_rows": [],
    }
    app.run()
    assert "2 existing point(s)." in [c.value for c in _tab(app).caption]
    _rename(app)
    assert "2 existing point(s)." in [c.value for c in _tab(app).caption]
    # Renaming back keeps them as well.
    app.text_area(key="space:text").input(BOUNDS_TEXT).run()
    assert "2 existing point(s)." in [c.value for c in _tab(app).caption]
    design = _augment(app)
    assert design.points[:2].tolist() == EXISTING[:2].tolist()


def _toggle_documentation(app: AppTest) -> None:
    app.toggle(key="show_docs").set_value(True).run()
    app.toggle(key="show_docs").set_value(False).run()
    assert not app.exception


def test_mismatched_design_is_dropped_by_the_documentation_view() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(3, other, "sobol", seed=0)
    app = _app()
    _upload(app, "points.csv", CSV)
    _upload(app, "old.json", state.design_json(previous))
    assert len(_errors(app)) == 1
    _toggle_documentation(app)
    # The uploader comes back empty, so the design it held is dropped.
    assert app.file_uploader(key="augment:upload").value is None
    assert "augment:pending" not in app.session_state
    assert "augment:mismatch" not in app.session_state
    assert _errors(app) == []
    assert any("old.json was not loaded" in info for info in _infos(app))
    app.text_area(key="space:text").input("a, 0, 1\nb, 0, 2").run()
    assert [s.value for s in _tab(app).success] == []
    assert app.session_state["augment:rows"] == {
        "d0": EXISTING[:, 0].tolist(),
        "d1": EXISTING[:, 1].tolist(),
    }


def test_upload_waiting_for_bounds_is_dropped_by_the_documentation_view() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    app.text_area(key="space:text").input("width, 5, -5").run()
    _upload(app, "new.csv", b"width,height\n1.5,120.5\n")
    assert "Fix the bounds in the sidebar to read new.csv" in " ".join(_infos(app))
    _toggle_documentation(app)
    assert app.file_uploader(key="augment:upload").value is None
    assert "augment:pending" not in app.session_state
    infos = " ".join(_infos(app))
    assert "new.csv was not loaded" in infos and "to read new.csv" not in infos
    app.text_area(key="space:text").input(BOUNDS_TEXT).run()
    assert [s.value for s in _tab(app).success] == []
    assert app.session_state["augment:rows"] == {
        "d0": EXISTING[:, 0].tolist(),
        "d1": EXISTING[:, 1].tolist(),
    }


def test_non_numeric_edits_are_cleared_with_an_error() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": True, "d1": 120.0}},
        "added_rows": [{"d0": "x", "d1": 130.0}],
        "deleted_rows": [],
    }
    app.run()
    _toggle_documentation(app)
    assert app.session_state["augment:rows"] == {
        "d0": [None, None],
        "d1": [120.0, 130.0],
    }
    errors = _errors(app)
    assert "row 1: expected a number for width, got True; the cell was cleared" in (
        errors
    )
    assert "row 2: expected a number for width, got 'x'; the cell was cleared" in (
        errors
    )
    # The partly empty rows stay invalid until they are completed.
    assert any("row 1: expected a finite number for width" in e for e in errors)
    app.button(key="augment_run").click().run()
    assert "augment_result" not in app.session_state


def test_clearing_the_table_keeps_a_selected_mismatched_design() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(3, other, "sobol", seed=0)
    app = _app()
    _upload(app, "points.csv", CSV)
    _upload(app, "old.json", state.design_json(previous))
    app.button(key="augment:clear").click().run()
    assert not app.exception
    # old.json is still selected in the uploader, so it keeps waiting.
    assert len(_errors(app)) == 1
    app.text_area(key="space:text").input("a, 0, 1\nb, 0, 2").run()
    assert [s.value for s in _tab(app).success] == ["Loaded 3 point(s) from old.json."]


def test_cleared_cell_is_reported_with_the_new_names_on_renaming() -> None:
    app = _app()
    app.session_state[_table_key(app)] = {
        "edited_rows": {0: {"d0": True, "d1": 120.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    _rename(app)
    assert "row 1: expected a number for u, got True; the cell was cleared" in (
        _errors(app)
    )


def test_failed_upload_blocks_augment_with_the_old_table() -> None:
    app = _app()
    _upload(app, "points.csv", CSV)
    _augment(app)
    assert _outputs(app)[1] > 0
    _upload(app, "bad.csv", b"width,height\n0,150\n6,150\n")
    errors = _errors(app)
    assert len(errors) == 1 and "within" in errors[0]
    # The old table stays, but neither it nor its result can be used while
    # bad.csv is selected.
    assert app.session_state["augment:rows"] == {
        "d0": EXISTING[:, 0].tolist(),
        "d1": EXISTING[:, 1].tolist(),
    }
    assert _outputs(app)[1] == 0
    app.run()
    assert _errors(app) == errors
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == errors
    assert "augment_result" not in app.session_state
    # The documentation view empties the uploader, which drops the failure.
    _toggle_documentation(app)
    assert _errors(app) == []
    assert any("bad.csv was not loaded" in info for info in _infos(app))
    _upload(app, "bad.csv", b"width,height\n0,150\n6,150\n")
    assert _errors(app) == errors
    app.button(key="augment:keep").click().run()
    assert _errors(app) == []
    design = _augment(app)
    assert design == api.augment(EXISTING, N_NEW, SPACE, "gfp", seed=7)


def test_mismatched_design_blocks_augment_with_the_old_table() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    previous = api.sample(3, other, "sobol", seed=0)
    app = _app()
    _upload(app, "points.csv", CSV)
    _augment(app)
    assert _outputs(app)[1] > 0
    _upload(app, "old.json", state.design_json(previous))
    errors = _errors(app)
    assert len(errors) == 1 and "the space of 'old.json' differs" in errors[0]
    assert _outputs(app)[1] == 0
    app.button(key="augment_run").click().run()
    assert not app.exception
    assert _errors(app) == errors
    assert "augment_result" not in app.session_state
    assert _outputs(app)[1] == 0
    app.button(key="augment:keep").click().run()
    assert _errors(app) == []
    assert "augment:mismatch" not in app.session_state
    design = _augment(app)
    assert design == api.augment(EXISTING, N_NEW, SPACE, "gfp", seed=7)
