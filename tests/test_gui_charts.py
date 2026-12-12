"""Tests of the Vega-Lite chart specifications in :mod:`optiseed.gui.charts`."""

import doctest
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from optiseed import api
from optiseed.gui import charts

SPACE = api.Space(
    np.array([[-5.0, 5.0], [100.0, 200.0], [0.0, 0.001]]),
    ("a.b", "x:y", "length [m]"),
)


def _design(n_samples: int = 8, space: api.Space = SPACE) -> api.Design:
    return api.sample(
        n_samples,
        space,
        "lhs",
        config=api.LHSConfig(optimization=None, scramble=True),
        seed=7,
    )


def _cells(spec: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [row["hconcat"] for row in spec["vconcat"]]


def _bin_counts(values: list[float], bin_spec: dict[str, Any]) -> list[int]:
    """Bin ``values`` the way Vega's bin transform does (last bin closed)."""
    lo, hi = bin_spec["extent"]
    step = bin_spec["step"]
    n_bins = round((hi - lo) / step)
    counts = [0] * n_bins
    for value in values:
        index = min(math.floor((value - lo) / step + 1e-14), n_bins - 1)
        counts[index] += 1
    return counts


def test_module_doctests_pass() -> None:
    result = doctest.testmod(charts)
    assert result.attempted > 0
    assert result.failed == 0


def test_default_dimensions_and_cell_size() -> None:
    assert charts.default_dimensions(1) == (0,)
    assert charts.default_dimensions(6) == tuple(range(6))
    assert charts.default_dimensions(7) == tuple(range(6))
    assert charts.default_cell_size(0) == 320
    assert charts.default_cell_size(6) == 120
    assert all(120 <= charts.default_cell_size(n) <= 320 for n in range(1, 20))


def test_marker_style_shrinks_with_more_points() -> None:
    small, large = charts.marker_style(10), charts.marker_style(10_000)
    assert large["size"] < small["size"]
    assert large["opacity"] < small["opacity"]
    assert 0.0 < large["opacity"] <= small["opacity"] <= 1.0
    assert charts.marker_style(0) == charts.marker_style(1)


def test_point_records_use_fixed_field_names_and_role() -> None:
    design = _design()
    records = charts.point_records(design, [2, 0])
    assert len(records) == design.n_samples
    assert set(records[0]) == {"d0", "d2", "role"}
    assert [record["d0"] for record in records] == design.points[:, 0].tolist()
    assert [record["d2"] for record in records] == design.points[:, 2].tolist()
    assert {record["role"] for record in records} == {charts.DESIGN_ROLE}


def test_point_records_in_unit_cube() -> None:
    design = _design()
    records = charts.point_records(design, [0, 1, 2], unit_cube=True)
    unit = design.space.to_unit_cube(design.points)
    for column in range(3):
        values = [record[f"d{column}"] for record in records]
        assert values == unit[:, column].tolist()


@pytest.mark.parametrize(
    ("dimensions", "message"),
    [((3,), r"in \[0, 3\), got 3"), ((-1,), "got -1"), ((0, 0), "distinct")],
)
def test_point_records_reject_bad_dimensions(
    dimensions: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        charts.point_records(_design(), dimensions)


def test_roles_must_match_points() -> None:
    design = _design(4)
    with pytest.raises(ValueError, match=r"one role per point \(4\), got 3"):
        charts.point_records(design, [0], roles=["design"] * 3)
    with pytest.raises(ValueError, match="one role per point"):
        charts.nearest_neighbor_spec(design, roles=["design"])


def test_scatter_matrix_layout_titles_and_domains() -> None:
    design = _design()
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1, 2)))
    rows = _cells(spec)
    assert [len(row) for row in rows] == [1, 2, 3]
    assert len(spec["data"]["values"]) == design.n_samples

    names = design.space.names
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            assert cell["width"] == cell["height"] == charts.default_cell_size(3)
            x = cell["encoding"]["x"]
            assert x["field"] == f"d{j}"
            assert x["scale"]["domain"] == design.space.bounds[j].tolist()
            assert x["axis"]["title"] == (names[j] if i == 2 else None)
            if i == j:
                assert cell["mark"]["type"] == "bar"
                assert cell["encoding"]["y"]["aggregate"] == "count"
            else:
                assert cell["mark"]["type"] == "circle"
                y = cell["encoding"]["y"]
                assert y["field"] == f"d{i}"
                assert y["scale"]["domain"] == design.space.bounds[i].tolist()
                assert y["axis"]["title"] == (names[i] if j == 0 else None)
                tooltip = cell["encoding"]["tooltip"]
                assert [t["title"] for t in tooltip] == [names[j], names[i]]
            assert "color" not in cell["encoding"]


def test_scatter_matrix_respects_selected_order_and_cell_size() -> None:
    spec = charts.scatter_matrix_spec(
        _design(), charts.MatrixOptions((2, 0), cell_size=150)
    )
    rows = _cells(spec)
    assert rows[0][0]["encoding"]["x"]["field"] == "d2"
    assert rows[1][0]["encoding"]["x"]["field"] == "d2"
    assert rows[1][0]["encoding"]["y"]["field"] == "d0"
    assert rows[1][1]["encoding"]["x"]["field"] == "d0"
    assert rows[1][0]["width"] == 150
    assert set(spec["data"]["values"][0]) == {"d0", "d2", "role"}


def test_histograms_have_one_bin_per_point_over_the_bounds() -> None:
    design = _design(10)
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1, 2)))
    for k, row in enumerate(_cells(spec)):
        bin_spec = row[k]["encoding"]["x"]["bin"]
        lo, hi = design.space.bounds[k].tolist()
        assert bin_spec == {"extent": [lo, hi], "step": (hi - lo) / 10, "nice": False}
        # A Latin hypercube has exactly one point per bin.
        values = [record[f"d{k}"] for record in spec["data"]["values"]]
        assert _bin_counts(values, bin_spec) == [1] * 10


def test_unit_cube_matrix_uses_unit_domains_and_bins() -> None:
    design = _design(5)
    spec = charts.scatter_matrix_spec(
        design, charts.MatrixOptions((0, 1), unit_cube=True)
    )
    rows = _cells(spec)
    assert rows[1][0]["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
    assert rows[1][0]["encoding"]["y"]["scale"]["domain"] == [0.0, 1.0]
    assert rows[1][1]["encoding"]["x"]["bin"] == {
        "extent": [0.0, 1.0],
        "step": 0.2,
        "nice": False,
    }
    values = [record["d1"] for record in spec["data"]["values"]]
    assert values == design.space.to_unit_cube(design.points)[:, 1].tolist()


def test_single_dimension_matrix_is_one_histogram() -> None:
    design = _design(4, api.Space(np.array([[0.0, 8.0]]), ("only",)))
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0,)))
    rows = _cells(spec)
    assert len(rows) == 1 and len(rows[0]) == 1
    cell = rows[0][0]
    assert cell["mark"]["type"] == "bar"
    assert cell["encoding"]["x"]["axis"]["title"] == "only"
    assert cell["width"] == 320


def test_scatter_matrix_rejects_bad_options() -> None:
    design = _design()
    with pytest.raises(ValueError, match="at least one dimension"):
        charts.scatter_matrix_spec(design, charts.MatrixOptions(()))
    with pytest.raises(ValueError, match="positive cell size, got -3"):
        charts.scatter_matrix_spec(design, charts.MatrixOptions((0,), cell_size=-3))
    with pytest.raises(ValueError, match="distinct"):
        charts.scatter_matrix_spec(design, charts.MatrixOptions((1, 1)))


def test_marker_style_applied_to_scatter_cells() -> None:
    design = _design(400)
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)))
    mark = _cells(spec)[1][0]["mark"]
    style = charts.marker_style(400)
    assert mark["size"] == style["size"]
    assert mark["opacity"] == style["opacity"]


def test_colour_by_role_only_with_several_roles() -> None:
    design = _design(4)
    roles = ["existing", "design", "design", "design"]
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)), roles=roles)
    for row in _cells(spec):
        for cell in row:
            assert cell["encoding"]["color"]["field"] == "role"
    assert [r["role"] for r in spec["data"]["values"]] == roles

    nn = charts.nearest_neighbor_spec(design, roles=roles)
    assert nn is not None
    assert nn["encoding"]["color"]["field"] == "role"
    single = charts.nearest_neighbor_spec(design, roles=["design"] * 4)
    assert single is not None
    assert "color" not in single["encoding"]


def _brute_force_nn(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    differences = points[:, None, :] - points[None, :, :]
    distances = np.sqrt((differences**2).sum(axis=-1))
    np.fill_diagonal(distances, np.inf)
    nearest: npt.NDArray[np.float64] = distances.min(axis=1)
    return nearest


@pytest.mark.parametrize("n_dim", [1, 2, 5])
def test_nearest_neighbor_distances_match_brute_force(n_dim: int) -> None:
    points = np.random.default_rng(3).random((57, n_dim))
    np.testing.assert_allclose(
        charts.nearest_neighbor_distances(points),
        _brute_force_nn(points),
        rtol=1e-9,
        atol=1e-12,
    )


def test_nearest_neighbor_distances_in_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = np.random.default_rng(4).random((23, 3))
    expected = _brute_force_nn(points)
    # 23 * 2 entries per chunk -> chunks of two rows, the last of one row.
    monkeypatch.setattr(charts, "_CHUNK_ELEMENTS", 46)
    np.testing.assert_allclose(
        charts.nearest_neighbor_distances(points), expected, rtol=1e-9
    )
    # Fewer entries than one row still processes one row at a time.
    monkeypatch.setattr(charts, "_CHUNK_ELEMENTS", 1)
    np.testing.assert_allclose(
        charts.nearest_neighbor_distances(points), expected, rtol=1e-9
    )


def test_nearest_neighbor_distances_of_duplicates_are_zero() -> None:
    distances = charts.nearest_neighbor_distances(
        np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 1.0]])
    )
    assert distances[0] == distances[1] == 0.0


@pytest.mark.parametrize("points", [[[0.0, 1.0]], [0.0, 1.0], np.zeros((0, 2))])
def test_nearest_neighbor_distances_reject_bad_shapes(points: Any) -> None:
    with pytest.raises(ValueError, match="n_samples >= 2, got"):
        charts.nearest_neighbor_distances(points)


def test_nearest_neighbor_spec_uses_unit_cube_distances() -> None:
    design = _design(12)
    spec = charts.nearest_neighbor_spec(design)
    assert spec is not None
    expected = _brute_force_nn(design.space.to_unit_cube(design.points))
    values = [record["distance"] for record in spec["data"]["values"]]
    np.testing.assert_allclose(values, expected, rtol=1e-9)
    x = spec["encoding"]["x"]
    assert x["field"] == "distance"
    assert x["bin"]["maxbins"] == charts.NN_MAX_BINS
    assert x["bin"]["extent"] == [0.0, max(values)]
    assert spec["encoding"]["y"]["aggregate"] == "count"
    assert "color" not in spec["encoding"]


def test_nearest_neighbor_spec_skipped_for_one_point() -> None:
    design = _design(1)
    assert charts.nearest_neighbor_spec(design) is None


def test_specs_validate_against_vega_lite_schema() -> None:
    altair = pytest.importorskip("altair")
    design = _design(6)
    for unit_cube in (False, True):
        for dimensions in [(0,), (0, 1, 2)]:
            spec = charts.scatter_matrix_spec(
                design, charts.MatrixOptions(dimensions, unit_cube=unit_cube)
            )
            altair.VConcatChart.from_dict(spec)  # raises on an invalid spec
    roles = ["existing"] + ["design"] * 5
    altair.VConcatChart.from_dict(
        charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)), roles=roles)
    )
    nn = charts.nearest_neighbor_spec(design, roles=roles)
    assert nn is not None
    altair.Chart.from_dict(nn)
