"""End-to-end tests of the GUI's Select tab driven by ``AppTest``.

The selection made through the widgets must equal :func:`optiseed.api.select`
with the same inputs exactly, and the downloads must equal the files of the
command line and the library writers byte for byte.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("streamlit")

from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest, app_test

from optiseed import api
from optiseed.cli import main
from optiseed.gui import APP_PATH, charts, selection, state
from optiseed.gui.launcher import DOCS_URL_ENV

TIMEOUT = 120.0

BOUNDS_TEXT = "width, -5, 5\nheight, 100, 200"
SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
CANDIDATES = np.array(
    [[x, y] for x in (-5.0, -2.5, 0.0, 2.5, 5.0) for y in (100.0, 150.0, 200.0)]
)
EXISTING = np.array([[-5.0, 100.0], [1.0, 120.0]])
N_SELECT = 4

STALE = "Inputs changed"


@pytest.fixture(autouse=True)
def _no_documentation_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DOCS_URL_ENV, raising=False)


def _csv(points: np.ndarray, space: api.Space = SPACE) -> bytes:
    return state.array_csv(points, space)


def _app(bounds: str = BOUNDS_TEXT) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    app.run()
    app.segmented_control(key="space:mode").set_value("Text").run()
    app.text_area(key="space:text").input(bounds)
    app.text_input(key="seed").input("7")
    app.number_input(key="select:n").set_value(N_SELECT).run()
    assert not app.exception
    return app


def _tab(app: AppTest) -> Any:
    tab = app.tabs[3]
    assert tab.label == "Select"
    return tab


def _upload(app: AppTest, name: str, data: bytes) -> None:
    mime = "application/json" if name.endswith(".json") else "text/csv"
    app.file_uploader(key="select:candidates:upload").upload(name, data, mime).run()
    assert not app.exception


def _select(app: AppTest) -> selection.SelectResult:
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = app.session_state["select_result"]
    assert isinstance(result, selection.SelectResult)
    return result


def _errors(app: AppTest) -> list[str]:
    return [error.value for error in _tab(app).error]


def _infos(app: AppTest) -> list[str]:
    return [info.value for info in _tab(app).info]


def _captions(app: AppTest) -> list[str]:
    return [caption.value for caption in _tab(app).caption]


def _existing_table_key(app: AppTest) -> str:
    return f"select:existing:table:{app.session_state['select:existing:version']}"


def _downloads(app: AppTest) -> dict[str, Any]:
    return {button.proto.label: button for button in _tab(app).get("download_button")}


def _matrix_records(result: selection.SelectResult) -> list[dict[str, Any]]:
    """Return the scatter records of the tab's matrix for a result."""
    combined = result.combined
    spec = charts.scatter_matrix_spec(
        combined,
        charts.MatrixOptions(tuple(range(combined.space.n_dim))),
        roles=combined.roles(),
        background=result.unselected,
    )
    records: list[dict[str, Any]] = spec["data"]["values"]
    return records


def _outputs(app: AppTest) -> tuple[int, int]:
    """Return the number of result dataframes and downloads in the tab.

    The existing-points table editor is not counted.
    """
    tab = _tab(app)
    return len(tab.get("dataframe")) - 1, len(tab.get("download_button"))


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


def test_upload_and_select_matches_api() -> None:
    app = _app()
    assert "Upload the candidates and press Select." in _captions(app)
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    assert "15 candidate(s) from candidates.csv." in _captions(app)
    result = _select(app)
    expected = api.select(CANDIDATES, N_SELECT, space=SPACE)
    assert result.selection == expected
    assert np.array_equal(result.selection.indices, expected.indices)
    assert np.array_equal(result.selection.points, expected.points)
    tab = _tab(app)
    table = tab.dataframe[1].value  # after the existing-points editor
    assert list(table.columns) == ["index", "width", "height"]
    assert list(table["index"]) == expected.indices.tolist()
    assert table[["width", "height"]].to_numpy().tolist() == expected.points.tolist()
    # Points and quality report (no strata), two downloads (no existing points).
    assert _outputs(app) == (2, 2)
    report = tab.dataframe[-1].value
    assert (
        list(report["value"])
        == state.report_table(api.evaluate_points(expected.points, space=SPACE))[
            "value"
        ]
    )
    assert set(_downloads(app)) == {
        "Download selected points (CSV)",
        "Download selected indices (CSV)",
    }
    # Streamlit moves inline data into separate datasets; only the spec stays.
    specs = [json.loads(chart.proto.spec) for chart in tab.get("vega_lite_chart")]
    records = _matrix_records(result)
    roles = [record["role"] for record in records]
    assert roles == ["candidate"] * (15 - N_SELECT) + ["selected"] * N_SELECT
    cell = specs[0]["vconcat"][1]["hconcat"][0]
    assert cell["encoding"]["color"]["scale"]["domain"] == ["candidate", "selected"]
    assert "opacity" in cell["encoding"]
    assert any("unselected candidates faint blue" in c for c in _captions(app))
    # The seed is not used: changing it keeps the result.
    app.text_input(key="seed").input("8").run()
    assert _outputs(app) == (2, 2)


def test_downloads_equal_cli_and_library_writers(
    tmp_path: Path, media: list[MemoryMediaFileStorage]
) -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.selectbox(key="select:criterion").set_value("maxpro").run()
    _select(app)
    space_file = tmp_path / "space.json"
    api.save_space(SPACE, space_file)
    candidates_file = tmp_path / "candidates.csv"
    candidates_file.write_bytes(_csv(CANDIDATES))
    out = tmp_path / "out.csv"
    indices = tmp_path / "indices.csv"
    assert (
        main(
            [
                "select",
                str(candidates_file),
                "--space",
                str(space_file),
                "--n",
                str(N_SELECT),
                "--criterion",
                "maxpro",
                "--out",
                str(out),
                "--indices-out",
                str(indices),
            ]
        )
        == 0
    )
    downloads = _downloads(app)
    assert _download_bytes(media, downloads["Download selected points (CSV)"]) == (
        out.read_bytes()
    )
    assert _download_bytes(media, downloads["Download selected indices (CSV)"]) == (
        indices.read_bytes()
    )


def test_existing_points_and_maxpro(media: list[MemoryMediaFileStorage]) -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.file_uploader(key="select:existing:upload").upload(
        "existing.csv", _csv(EXISTING), "text/csv"
    ).run()
    assert "Loaded 2 point(s) from existing.csv." in [
        s.value for s in _tab(app).success
    ]
    assert "2 existing point(s)." in _captions(app)
    app.selectbox(key="select:criterion").set_value("maxpro").run()
    assert selection.CRITERION_HELP["maxpro"] in _captions(app)
    result = _select(app)
    expected = api.select(
        CANDIDATES,
        N_SELECT,
        space=SPACE,
        existing=EXISTING,
        config=api.SelectConfig(criterion="maxpro"),
    )
    assert result.selection == expected
    assert result.selection.n_existing == 2
    combined = np.vstack([EXISTING, expected.points])
    assert result.report == api.evaluate_points(combined, space=SPACE)
    downloads = _downloads(app)
    assert set(downloads) == {
        "Download selected points (CSV)",
        "Download selected indices (CSV)",
        "Download existing and selected points (CSV)",
    }
    assert _download_bytes(
        media, downloads["Download existing and selected points (CSV)"]
    ) == _csv(combined)
    specs = [json.loads(c.proto.spec) for c in _tab(app).get("vega_lite_chart")]
    cell = specs[0]["vconcat"][1]["hconcat"][0]
    assert cell["encoding"]["color"]["scale"]["domain"] == [
        "candidate",
        "existing",
        "selected",
    ]
    # The nearest-neighbour chart covers the existing and selected points.
    assert specs[1]["encoding"]["color"]["scale"]["domain"] == [
        "existing",
        "selected",
    ]


def test_existing_points_entered_in_the_table() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.session_state[_existing_table_key(app)] = {
        "edited_rows": {0: {"d0": -5.0, "d1": 100.0}},
        "added_rows": [{"d0": 1.0, "d1": 120.0}],
        "deleted_rows": [],
    }
    app.run()
    result = _select(app)
    assert result.selection == api.select(
        CANDIDATES, N_SELECT, space=SPACE, existing=EXISTING
    )


def test_design_json_candidates() -> None:
    design = api.sample(12, SPACE, "sobol", seed=0)
    app = _app()
    _upload(app, "pool.json", state.design_json(design))
    assert "12 candidate(s) from pool.json." in _captions(app)
    result = _select(app)
    assert result.selection == api.select(design.points, N_SELECT, space=SPACE)


def test_mismatched_design_offers_its_space() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.sample(8, other, "sobol", seed=0)
    app = _app()
    _upload(app, "pool.json", state.design_json(design))
    errors = _errors(app)
    assert len(errors) == 1
    assert (
        "the space of 'pool.json' differs from the space in the sidebar" in (errors[0])
    )
    assert errors[0].endswith(selection.CANDIDATES_HINT)
    app.button(key="select_run").click().run()
    assert _errors(app) == errors  # not repeated
    assert "select_result" not in app.session_state
    app.button(key="select:candidates:load_space").click().run()
    assert not app.exception
    assert _errors(app) == []
    result = _select(app)
    assert result.selection == api.select(design.points, N_SELECT, space=other)


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("pool.csv", b"a,b\n0,100\n", "'pool.csv'"),
        ("pool.csv", b"width,height\n9,150\n", "within"),
        ("pool.json", b"{", "'pool.json'"),
    ],
)
def test_invalid_candidates_show_an_error(name: str, data: bytes, message: str) -> None:
    app = _app()
    _upload(app, name, data)
    errors = _errors(app)
    assert len(errors) == 1 and message in errors[0]
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == errors
    assert "select_result" not in app.session_state


def test_candidates_outside_new_bounds_show_an_error() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _select(app)
    app.text_area(key="space:text").input("width, -4, 5\nheight, 100, 200").run()
    errors = _errors(app)
    assert len(errors) == 1 and "within" in errors[0]
    assert _outputs(app) == (0, 0)


def test_too_many_points_to_select_shows_the_api_error() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.number_input(key="select:n").set_value(16).run()
    app.button(key="select_run").click().run()
    assert not app.exception
    errors = _errors(app)
    with pytest.raises(ValueError) as expected:
        api.select(CANDIDATES, 16, space=SPACE)
    assert errors == [str(expected.value)]
    assert "select_result" not in app.session_state


def test_select_without_candidates_or_with_invalid_bounds() -> None:
    app = _app()
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == [
        "expected candidates (upload a points CSV or design JSON), got none"
    ]
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.text_area(key="space:text").input("width, 5, -5").run()
    assert any("to read the candidates of candidates.csv" in i for i in _infos(app))
    app.button(key="select_run").click().run()
    assert "fix the bounds first" in _errors(app)[0]
    app.text_area(key="space:text").input(BOUNDS_TEXT).run()
    assert _select(app).selection == api.select(CANDIDATES, N_SELECT, space=SPACE)


def test_partly_empty_existing_row_blocks_select_without_repeating() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.session_state[_existing_table_key(app)] = {
        "edited_rows": {0: {"d0": 1.0}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    message = "row 1: expected a finite number for height, got an empty cell"
    assert _errors(app) == [message]
    app.button(key="select_run").click().run()
    assert _errors(app) == [message]
    assert "select_result" not in app.session_state


@pytest.mark.parametrize(
    "change", ["n", "criterion", "bounds", "existing", "candidates"]
)
def test_changed_inputs_hide_previous_result(change: str) -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _select(app)
    assert _outputs(app) == (2, 2)
    if change == "n":
        app.number_input(key="select:n").set_value(N_SELECT + 1).run()
    elif change == "criterion":
        app.selectbox(key="select:criterion").set_value("maxpro").run()
    elif change == "bounds":
        app.text_area(key="space:text").input("width, -6, 5\nheight, 100, 200").run()
    elif change == "existing":
        app.session_state[_existing_table_key(app)] = {
            "edited_rows": {0: {"d0": 0.0, "d1": 150.0}},
            "added_rows": [],
            "deleted_rows": [],
        }
        app.run()
    else:
        changed = CANDIDATES.copy()
        changed[0, 0] = -4.0
        _upload(app, "candidates.csv", _csv(changed))
    assert not app.exception
    assert _outputs(app) == (0, 0)
    assert len([info for info in _infos(app) if STALE in info]) == 1


def test_candidates_survive_the_documentation_view() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.selectbox(key="select:criterion").set_value("maxpro").run()
    _select(app)
    app.toggle(key="show_docs").set_value(True).run()
    app.toggle(key="show_docs").set_value(False).run()
    assert not app.exception
    assert app.file_uploader(key="select:candidates:upload").value is None
    assert app.selectbox(key="select:criterion").value == "maxpro"
    assert app.number_input(key="select:n").value == N_SELECT
    assert "Candidates loaded from candidates.csv." in _captions(app)
    assert "15 candidate(s) from candidates.csv." in _captions(app)
    # The result still belongs to the inputs.
    assert _outputs(app) == (2, 2)
    app.button(key="select:candidates:clear").click().run()
    assert "select:candidates:file" not in app.session_state
    assert _outputs(app) == (0, 0)


def test_removing_the_upload_drops_the_candidates() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    app.file_uploader(key="select:candidates:upload").clear().run()
    assert not app.exception
    assert "select:candidates:file" not in app.session_state
    assert "Upload the candidates and press Select." in _captions(app)


def test_existing_points_edits_survive_the_documentation_view() -> None:
    app = _app()
    app.session_state[_existing_table_key(app)] = {
        "edited_rows": {0: {"d0": 1, "d1": 120}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    app.toggle(key="show_docs").set_value(True).run()
    app.toggle(key="show_docs").set_value(False).run()
    rows = app.session_state["select:existing:rows"]
    assert rows == {"d0": [1.0], "d1": [120.0]}
    assert all(type(cell) is float for cells in rows.values() for cell in cells)
    # The Augment tab keeps its own points.
    assert app.session_state["augment:rows"] == {"d0": [None], "d1": [None]}


def test_scatter_subsampling_keeps_every_selected_point() -> None:
    space = api.Space(np.array([[0.0, 1.0]] * 3), ("a", "b", "c"))
    pool = api.sample(12_000, space, "sobol", seed=0).points
    app = _app(bounds="a, 0, 1\nb, 0, 1\nc, 0, 1")
    _upload(app, "pool.csv", _csv(pool, space))
    result = _select(app)
    roles = [record["role"] for record in _matrix_records(result)]
    assert roles.count("selected") == N_SELECT
    assert 0 < roles.count("candidate") < pool.shape[0] - N_SELECT
    assert any(
        "Scatter plots: showing" in c and "unselected candidates" in c
        for c in _captions(app)
    )
    assert result.n_candidates == 12_000


def test_other_tabs_are_unaffected() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _select(app)
    app.button(key="generate").click().run()
    assert not app.exception
    assert app.session_state["design"] == api.sample(
        state.DEFAULT_N_SAMPLES, SPACE, "sobol", seed=7
    )
    app.file_uploader(key="augment:upload").upload(
        "existing.csv", _csv(EXISTING), "text/csv"
    ).run()
    app.button(key="augment_run").click().run()
    assert not app.exception
    design = app.session_state["augment_result"].design
    assert design == api.augment(
        EXISTING, state.DEFAULT_N_SAMPLES, SPACE, "gfp", seed=7
    )
    # The Select tab keeps its result and has no existing points of Augment.
    assert _outputs(app) == (2, 2)
    assert app.session_state["select:existing:rows"] == {
        "d0": [None],
        "d1": [None],
    }


def test_documentation_link(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DOCS_URL_ENV, "http://127.0.0.1:8000")
    app = _app()
    links = {
        button.proto.id: button.proto.url for button in _tab(app).get("link_button")
    }
    assert "http://127.0.0.1:8000/select.html" in links.values()


BAD_EXISTING = b"width,height\n0,150\n6,150\n"


def _upload_existing(app: AppTest, name: str, data: bytes) -> None:
    app.file_uploader(key="select:existing:upload").upload(name, data, "text/csv").run()
    assert not app.exception


def test_failed_existing_upload_blocks_select_until_dismissed() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _select(app)
    assert _outputs(app) == (2, 2)
    _upload_existing(app, "bad.csv", BAD_EXISTING)
    errors = _errors(app)
    assert len(errors) == 1 and "within" in errors[0]
    # The previous result and its downloads are hidden at once.
    assert _outputs(app) == (0, 0)
    # The error stays while bad.csv is selected, and Select does not run
    # with the empty table (which would pick (0, 150), already run).
    app.run()
    assert _errors(app) == errors
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == errors
    assert "select_result" not in app.session_state
    assert _outputs(app) == (0, 0)
    # Keeping the current table dismisses the error.
    app.button(key="select:existing:keep").click().run()
    assert _errors(app) == []
    result = _select(app)
    assert result.selection == api.select(CANDIDATES, N_SELECT, space=SPACE)


@pytest.mark.parametrize("action", ["replace", "remove"])
def test_failed_existing_upload_ends_with_the_upload(action: str) -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _upload_existing(app, "bad.csv", BAD_EXISTING)
    assert len(_errors(app)) == 1
    if action == "replace":
        _upload_existing(app, "existing.csv", _csv(EXISTING))
        expected: np.ndarray | None = EXISTING
    else:
        app.file_uploader(key="select:existing:upload").clear().run()
        expected = None
    assert _errors(app) == []
    result = _select(app)
    assert result.selection == api.select(
        CANDIDATES, N_SELECT, space=SPACE, existing=expected
    )


def test_existing_points_mismatch_hint_does_not_mention_augment() -> None:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.sample(3, other, "sobol", seed=0)
    app = _app()
    app.file_uploader(key="select:existing:upload").upload(
        "old.json", state.design_json(design), "application/json"
    ).run()
    errors = _errors(app)
    assert len(errors) == 1 and "space" in errors[0]
    assert "augment" not in errors[0].lower()


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("pool.csv", b"width,height\n0,150\n9,150\n"),
        (
            "pool.json",
            state.design_json(
                api.sample(4, api.Space(np.array([[0.0, 1.0]] * 2)), "sobol", seed=0)
            ),
        ),
    ],
)
def test_failed_candidates_are_not_read_again(
    monkeypatch: pytest.MonkeyPatch, name: str, data: bytes
) -> None:
    from optiseed.gui import augmentation

    app = _app()
    calls: list[str] = []
    read = augmentation.read_points_file

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[0])
        return read(*args, **kwargs)

    monkeypatch.setattr(augmentation, "read_points_file", counting)
    _upload(app, name, data)
    error = _errors(app)
    assert len(error) == 1 and calls == [name]
    # Unrelated reruns reuse the failed read.
    app.number_input(key="select:n").set_value(N_SELECT + 1).run()
    app.run()
    assert _errors(app) == error
    assert calls == [name]
    # A changed space reads the file again.
    app.text_area(key="space:text").input("width, -10, 10\nheight, 100, 200").run()
    assert len(calls) == 2


def _upload_mismatched_existing(app: AppTest) -> list[str]:
    other = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.sample(3, other, "sobol", seed=0)
    app.file_uploader(key="select:existing:upload").upload(
        "old.json", state.design_json(design), "application/json"
    ).run()
    assert not app.exception
    errors = _errors(app)
    assert len(errors) == 1 and "the space of 'old.json' differs" in errors[0]
    return errors


def test_mismatched_existing_design_blocks_select_until_dismissed() -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _upload_existing(app, "existing.csv", _csv(EXISTING))
    _select(app)
    assert _outputs(app) == (2, 3)
    errors = _upload_mismatched_existing(app)
    # The previous result and its downloads are hidden at once.
    assert _outputs(app) == (0, 0)
    app.run()
    assert _errors(app) == errors
    app.button(key="select_run").click().run()
    assert not app.exception
    assert _errors(app) == errors
    assert "select_result" not in app.session_state
    assert _outputs(app) == (0, 0)
    # The space of the design can still be loaded instead.
    assert app.button(key="select:existing:load_space").label.startswith(
        "Load the space of old.json"
    )
    # Keeping the current table dismisses the error.
    app.button(key="select:existing:keep").click().run()
    assert _errors(app) == []
    result = _select(app)
    assert result.selection == api.select(
        CANDIDATES, N_SELECT, space=SPACE, existing=EXISTING
    )


@pytest.mark.parametrize("action", ["remove", "documentation"])
def test_mismatched_existing_design_block_ends_with_the_upload(action: str) -> None:
    app = _app()
    _upload(app, "candidates.csv", _csv(CANDIDATES))
    _upload_mismatched_existing(app)
    if action == "remove":
        app.file_uploader(key="select:existing:upload").clear().run()
    else:
        app.toggle(key="show_docs").set_value(True).run()
        app.toggle(key="show_docs").set_value(False).run()
    assert not app.exception
    assert _errors(app) == []
    result = _select(app)
    assert result.selection == api.select(CANDIDATES, N_SELECT, space=SPACE)


def _live_read_failures(name: str) -> list[BaseException]:
    import gc

    gc.collect()
    return [
        obj
        for obj in gc.get_objects()
        if isinstance(obj, ValueError) and f"'{name}'" in str(obj)
    ]


def _contains_exception(value: object) -> bool:
    import types

    if isinstance(value, (BaseException, types.TracebackType)):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_exception(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_exception(item) for item in value.values())
    return any(
        _contains_exception(getattr(value, field, None))
        for field in getattr(value, "__dataclass_fields__", ())
    )


def test_failed_candidates_cache_keeps_no_exceptions() -> None:
    rows = np.column_stack(
        [np.linspace(-5.0, 5.0, 2000), np.linspace(100.0, 200.0, 2000)]
    )
    data = _csv(rows) + b"9,150\n"
    app = _app(bounds="width, -5, 5\nheight, 100, 200")
    _upload(app, "pool.csv", data)
    assert len(_errors(app)) == 1
    for upper in range(201, 207):
        app.text_area(key="space:text").input(
            f"width, -5, 5\nheight, 100, {upper}"
        ).run()
        assert not app.exception
        assert len(_errors(app)) == 1
    cached = app.session_state["select:candidates:read"]
    assert not _contains_exception(cached)
    # One entry: the file and the current space.
    assert isinstance(cached, tuple) and cached[2] == api.Space(
        np.array([[-5.0, 5.0], [100.0, 206.0]]), ("width", "height")
    )
    assert _live_read_failures("pool.csv") == []


def test_one_dimension_captions_mention_only_what_is_drawn() -> None:
    space = api.Space(np.array([[0.0, 1.0]]), ("a",))
    pool = np.linspace(0.0, 1.0, 9).reshape(-1, 1)
    app = _app(bounds="a, 0, 1")
    _upload(app, "pool.csv", _csv(pool, space))
    _select(app)
    captions = _captions(app)
    assert not any("Colours" in c or "faint blue" in c for c in captions)
    app.session_state[_existing_table_key(app)] = {
        "edited_rows": {0: {"d0": 0.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app.run()
    _select(app)
    colours = [c for c in _captions(app) if "Colours" in c]
    assert colours == ["Colours: existing points grey, selected points red."]


@pytest.mark.parametrize("outcome", [None, np.zeros((1, 2)), (np.zeros((1, 2)), "")])
def test_candidates_cache_of_another_shape_is_read_again(outcome: Any) -> None:
    # A session can hold an entry of another shape after a code reload.
    app = _app()
    _upload(app, "pool.csv", _csv(CANDIDATES))
    name, data = app.session_state["select:candidates:file"]
    stale = (name, data, SPACE) if outcome is None else (name, data, SPACE, outcome)
    app.session_state["select:candidates:read"] = stale
    app.run()
    assert not app.exception
    assert "15 candidate(s) from pool.csv." in _captions(app)
    assert _select(app).selection.n_samples == N_SELECT
