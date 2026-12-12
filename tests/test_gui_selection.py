"""Tests of the Select tab's logic (``optiseed.gui.selection``)."""

from pathlib import Path

import numpy as np
import pytest

from optiseed import api
from optiseed.cli import main
from optiseed.gui import augmentation, charts, selection, state

SPACE = api.Space(np.array([[0.0, 2.0], [0.0, 2.0]]), ("a", "b"))
GRID = np.array([[x, y] for x in (0.0, 1.0, 2.0) for y in (0.0, 1.0, 2.0)])


def _request(**changes: object) -> selection.SelectRequest:
    arguments: dict[str, object] = {
        "candidates": GRID,
        "n_samples": 3,
        "space": SPACE,
        "criterion": "maximin",
    }
    arguments.update(changes)
    return selection.build_select_request(**arguments)  # type: ignore[arg-type]


def test_criteria_and_help() -> None:
    assert selection.CRITERIA == ("maximin", "maxpro")
    assert set(selection.CRITERION_HELP) == set(selection.CRITERIA)
    assert api.SelectConfig().criterion == selection.CRITERIA[0]


@pytest.mark.parametrize("criterion", ["maximin", "maxpro"])
def test_run_select_matches_api(criterion: str) -> None:
    existing = np.array([[0.0, 0.0]])
    request = _request(criterion=criterion, existing=existing)
    result = selection.run_select(request)
    expected = api.select(
        GRID,
        3,
        space=SPACE,
        existing=existing,
        config=api.SelectConfig(criterion=criterion),  # type: ignore[arg-type]
    )
    assert result.selection == expected
    assert result.n_candidates == 9
    assert np.array_equal(
        result.combined.points, np.vstack([existing, expected.points])
    )
    assert result.combined.roles() == ["existing"] + ["selected"] * 3
    mask = np.ones(9, dtype=bool)
    mask[expected.indices] = False
    assert np.array_equal(result.unselected, GRID[mask])
    assert result.report == api.evaluate_points(result.combined.points, space=SPACE)


def test_run_select_without_existing() -> None:
    result = selection.run_select(_request())
    assert result.selection == api.select(GRID, 3, space=SPACE)
    assert result.combined.n_existing == 0
    assert result.combined.roles() == ["selected"] * 3
    assert np.array_equal(result.combined.points, result.selection.points)
    assert result.unselected.shape == (6, 2)


def test_empty_existing_means_none() -> None:
    request = _request(existing=np.empty((0, 2)))
    assert request.existing is None
    assert request == _request()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"space": "space"}, "expected a Space, got str"),
        ({"candidates": [0.0, 1.0]}, "expected candidates of shape"),
        ({"candidates": np.empty((0, 2))}, "expected at least one candidate"),
        ({"existing": [[0.0]]}, "expected existing points of shape"),
        ({"n_samples": True}, "to be an int, got True"),
        ({"n_samples": 0}, "to be >= 1, got 0"),
        ({"criterion": "minimax"}, "expected criterion to be one of"),
    ],
)
def test_build_select_request_rejects(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _request(**changes)


def test_requests_compare_bitwise() -> None:
    request = _request(existing=[[0.0, 0.0]])
    assert request == _request(existing=[[0.0, 0.0]])
    assert request != _request(existing=[[-0.0, 0.0]])
    assert request != _request()
    assert _request() != request
    negative = GRID.copy()
    negative[0, 0] = -0.0
    assert _request() != _request(candidates=negative)
    assert _request() != _request(n_samples=4)
    assert _request() != _request(criterion="maxpro")
    assert _request() != _request(space=api.Space(SPACE.bounds, ("u", "v")))
    assert request.__eq__("request") is NotImplemented
    with pytest.raises(TypeError):
        hash(request)


def test_request_keeps_read_only_copies() -> None:
    candidates = GRID.copy()
    existing = np.array([[0.5, 0.5]])
    request = _request(candidates=candidates, existing=existing)
    candidates[0, 0] = 1.5
    existing[0, 0] = 1.5
    assert request.candidates[0, 0] == 0.0
    assert request.existing is not None and request.existing[0, 0] == 0.5
    assert not request.candidates.flags.writeable
    assert not request.existing.flags.writeable


def test_is_current() -> None:
    request = _request()
    assert selection.is_current(request, _request())
    assert not selection.is_current(request, _request(n_samples=4))
    assert not selection.is_current(None, request)
    assert not selection.is_current(request, None)


def test_selected_points_table() -> None:
    chosen = api.select(GRID, 3, space=SPACE)
    table = selection.selected_points_table(chosen)
    assert table == {
        "index": [4, 0, 2],
        "a": [1.0, 0.0, 0.0],
        "b": [1.0, 0.0, 2.0],
    }
    named = api.select(GRID, 1, space=api.Space(SPACE.bounds, ("index", "index_")))
    assert list(selection.selected_points_table(named)) == [
        "index__",
        "index",
        "index_",
    ]


def _cli_select(tmp_path: Path, *extra: str) -> tuple[bytes, bytes]:
    space_file = tmp_path / "space.json"
    api.save_space(SPACE, space_file)
    candidates = tmp_path / "candidates.csv"
    api.save_points(GRID, candidates, space=SPACE)
    out = tmp_path / "out.csv"
    indices = tmp_path / "indices.csv"
    argv = [
        "select",
        str(candidates),
        "--space",
        str(space_file),
        "--n",
        "4",
        "--out",
        str(out),
        "--indices-out",
        str(indices),
        *extra,
    ]
    assert main(argv) == 0
    return out.read_bytes(), indices.read_bytes()


@pytest.mark.parametrize("criterion", ["maximin", "maxpro"])
def test_downloads_equal_cli_output(tmp_path: Path, criterion: str) -> None:
    out, indices = _cli_select(tmp_path, "--criterion", criterion)
    chosen = selection.run_select(_request(n_samples=4, criterion=criterion))
    assert selection.selected_csv(chosen.selection) == out
    assert selection.indices_csv(chosen.selection) == indices


def test_combined_csv_matches_save_points(tmp_path: Path) -> None:
    existing = np.array([[0.5, 0.5]])
    result = selection.run_select(_request(existing=existing))
    path = tmp_path / "all.csv"
    api.save_points(np.vstack([existing, result.selection.points]), path, space=SPACE)
    assert selection.combined_csv(result) == path.read_bytes()


def test_array_csv_matches_save_points(tmp_path: Path) -> None:
    path = tmp_path / "p.csv"
    api.save_points(GRID, path, space=SPACE)
    assert state.array_csv(GRID, SPACE) == path.read_bytes()
    with pytest.raises(ValueError):
        state.array_csv([[3.0, 0.0]], SPACE)


def test_selected_points_are_a_chart_point_set() -> None:
    result = selection.run_select(_request(existing=[[0.0, 0.0]]))
    points = result.combined
    assert not points.points.flags.writeable
    spec = charts.scatter_matrix_spec(
        points,
        charts.MatrixOptions((0, 1)),
        roles=points.roles(),
        background=result.unselected,
    )
    roles = [record["role"] for record in spec["data"]["values"]]
    assert roles == ["candidate"] * 6 + ["existing"] + ["selected"] * 3


def test_candidates_mismatch_hint() -> None:
    other = api.sample(
        4, api.Space(np.array([[0.0, 1.0], [0.0, 1.0]])), "sobol", seed=0
    )
    with pytest.raises(augmentation.SpaceMismatchError) as error:
        augmentation.read_points_file(
            "c.json", state.design_json(other), SPACE, hint=selection.CANDIDATES_HINT
        )
    assert str(error.value).endswith(selection.CANDIDATES_HINT)
    with pytest.raises(augmentation.SpaceMismatchError) as error:
        augmentation.read_points_file("c.json", state.design_json(other), SPACE)
    assert str(error.value).endswith(augmentation.EXISTING_POINTS_HINT)
