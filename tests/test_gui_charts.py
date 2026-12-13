"""Tests of the Vega-Lite chart specifications in :mod:`optiseed.gui.charts`."""

import dataclasses
import doctest
import math
from fractions import Fraction
from typing import Any

import altair
import numpy as np
import numpy.typing as npt
import pytest

from optiseed import api
from optiseed.gui import charts, selection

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


def _with_points(points: npt.NDArray[np.float64], space: api.Space) -> api.Design:
    template = _design(len(points), space)
    return dataclasses.replace(template, points=points)


def _cells(spec: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [row["hconcat"] for row in spec["vconcat"]]


def test_module_doctests_pass() -> None:
    result = doctest.testmod(charts)
    assert result.attempted > 0
    assert result.failed == 0


def test_default_dimensions_and_cell_size() -> None:
    assert charts.default_dimensions(1) == (0,)
    assert charts.default_dimensions(6) == tuple(range(6))
    assert charts.default_dimensions(7) == tuple(range(6))
    assert charts.default_cell_size(0) == 320
    assert charts.default_cell_size(1) == 320
    assert charts.default_cell_size(6) == 97
    assert all(80 <= charts.default_cell_size(n) <= 320 for n in range(1, 20))
    # Cells, spacing, two fixed axis extents and a title fill about 720 px.
    for n in range(2, 7):
        total = n * charts.default_cell_size(n) + (n - 1) * 8 + 2 * 40 + 16
        assert 700 <= total <= 720


def test_matrix_options_validate_cell_size() -> None:
    assert charts.MatrixOptions((0,), cell_size=1).effective_cell_size == 1
    assert charts.MatrixOptions((0, 1)).effective_cell_size == (
        charts.default_cell_size(2)
    )
    for bad in (0, -3, 2.5, True, float("nan")):
        with pytest.raises(ValueError, match="positive int cell size"):
            charts.MatrixOptions((0,), cell_size=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("n_samples", "cell_size", "expected"),
    [
        (1, 120, 1),
        (4, 308, 4),  # at most five points: one bin per point
        (8, 308, 4),  # target 5 moves to the divisor 4
        (23, 308, 5),  # prime: no divisor near the target 5
        (50, 308, 10),  # sqrt(50) ~ 7.1 moves to the divisor 10
        (61, 120, 8),  # prime: round(sqrt(61))
        (120, 97, 12),  # tie between 10 and 12: the finer one
        (200, 308, 20),
        (10_000, 308, 77),  # at most cell_size // 4 bins
        (10_000, 97, 20),  # capped target 24 moves to the divisor 20
        (5, 1, 1),
        (0, 120, 1),
    ],
)
def test_histogram_bin_count(n_samples: int, cell_size: int, expected: int) -> None:
    assert charts.histogram_bin_count(n_samples, cell_size) == expected


@pytest.mark.parametrize("cell_size", [80, 97, 202, 220, 308, 320])
def test_histogram_bin_count_properties(cell_size: int) -> None:
    # An independent, exact reference: the target's square is an integer
    # (n, min(n, 5)**2 or cap**2), so the log distance of a divisor d is
    # compared as the ratio max(d**2, t2) / min(d**2, t2) in exact fractions.
    cap = cell_size // charts.MIN_BIN_WIDTH
    window = Fraction(charts.BIN_SNAP_FACTOR).limit_denominator() ** 2
    for n in range(1, 3001):
        bins = charts.histogram_bin_count(n, cell_size)
        t2 = min(max(n, min(n, 5) ** 2), cap**2)
        assert 1 <= bins <= cap

        def ratio(d: int, t2: int = t2) -> Fraction:
            return Fraction(max(d * d, t2), min(d * d, t2))

        near = [d for d in range(1, cap + 1) if n % d == 0 and ratio(d) <= window]
        if near:
            # The closest divisor (the larger one on a tie): every bin covers
            # a whole number of strata.
            assert bins == min(near, key=lambda d: (ratio(d), -d))
        else:
            target = min(max(np.sqrt(n), min(n, 5)), cap)
            assert bins == max(min(round(target), cap), 1)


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


def _histogram(cell: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = cell["data"]["values"]
    return records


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
            assert x["scale"]["domain"] == design.space.bounds[j].tolist()
            assert x["axis"]["title"] == (names[j] if i == 2 else None)
            assert x["axis"].get("labels", True) == (i == 2)
            y_axis = cell["encoding"]["y"]["axis"]
            if i == j:
                assert cell["mark"]["type"] == "rect"
                assert x["field"] == "start"
                assert cell["encoding"]["x2"] == {"field": "end"}
                assert cell["encoding"]["y"]["field"] == "base"
                assert cell["encoding"]["y2"] == {"field": "top"}
                assert y_axis["orient"] == ("left" if j == 0 else "right")
                assert y_axis["title"] == ("count" if j == 0 else None)
                assert y_axis["minExtent"] == y_axis["maxExtent"] == 40
            else:
                assert cell["mark"]["type"] == "circle"
                assert x["field"] == f"d{j}"
                y = cell["encoding"]["y"]
                assert y["field"] == f"d{i}"
                assert y["scale"]["domain"] == design.space.bounds[i].tolist()
                assert y_axis["title"] == (names[i] if j == 0 else None)
                # Fixed extents keep the columns aligned across rows.
                extent = 40 if j == 0 else 0
                assert y_axis["minExtent"] == y_axis["maxExtent"] == extent
                tooltip = cell["encoding"]["tooltip"]
                assert [t["title"] for t in tooltip] == [names[j], names[i]]
            assert "color" not in cell["encoding"]


def test_scatter_matrix_respects_selected_order_and_cell_size() -> None:
    spec = charts.scatter_matrix_spec(
        _design(), charts.MatrixOptions((2, 0), cell_size=150)
    )
    rows = _cells(spec)
    assert rows[0][0]["encoding"]["x"]["scale"]["domain"] == [0.0, 0.001]
    assert rows[1][0]["encoding"]["x"]["field"] == "d2"
    assert rows[1][0]["encoding"]["y"]["field"] == "d0"
    assert rows[1][1]["encoding"]["x"]["scale"]["domain"] == [-5.0, 5.0]
    assert rows[1][0]["width"] == 150
    assert set(spec["data"]["values"][0]) == {"d0", "d2", "role"}


@pytest.mark.parametrize(
    ("bounds", "n_samples"),
    [((0.0, 1.0), 150), ((0.0, 0.001), 115), ((-5.0, 5.0), 200)],
)
def test_lhs_histograms_have_one_point_in_every_bin(
    bounds: tuple[float, float], n_samples: int
) -> None:
    # Regression: Vega's bin transform merged the last two bins of these.
    space = api.Space(np.array([bounds, bounds]), ("a", "b"))
    design = _design(n_samples, space)
    for unit_cube in (False, True):
        for dimension in (0, 1):
            records = charts.histogram_records(
                design, dimension, n_samples, unit_cube=unit_cube
            )
            assert len(records) == n_samples
            assert all(record["count"] == 1 for record in records)
            assert all(record["base"] == 0 and record["top"] == 1 for record in records)
            lo, hi = (0.0, 1.0) if unit_cube else bounds
            starts = [float(record["start"]) for record in records]
            ends = [float(record["end"]) for record in records]
            assert starts[0] == lo and ends[-1] == hi
            assert starts[1:] == ends[:-1]
            np.testing.assert_allclose(
                starts, lo + (hi - lo) * np.arange(n_samples) / n_samples
            )


@pytest.mark.parametrize(("n_samples", "n_bins"), [(50, 10), (200, 20), (120, 12)])
def test_lhs_matrix_histograms_are_flat(n_samples: int, n_bins: int) -> None:
    # The bin count divides the number of points, so every bin of a Latin
    # hypercube covers the same number of strata and holds as many points.
    design = _design(n_samples, api.Space(np.array([[0.0, 1.0], [-5.0, 5.0]])))
    options = charts.MatrixOptions((0, 1), cell_size=308)
    assert charts.matrix_summary(design, options).histogram_bins == n_bins
    spec = charts.scatter_matrix_spec(design, options)
    for k, row in enumerate(_cells(spec)):
        records = _histogram(row[k])
        assert len(records) == n_bins
        assert {r["count"] for r in records} == {n_samples // n_bins}


def test_histogram_records_close_the_last_bin_and_stack_roles() -> None:
    space = api.Space(np.array([[0.0, 4.0]]), ("a",))
    design = _with_points(np.array([[0.0], [4.0], [3.9], [1.0], [0.5]]), space)
    roles = ["existing", "design", "existing", "design", "design"]
    records = charts.histogram_records(design, 0, 2, roles=roles)
    assert [
        (r["start"], r["end"], r["base"], r["top"], r["count"], r["role"])
        for r in records
    ] == [
        (0.0, 2.0, 0, 1, 1, "existing"),
        (2.0, 4.0, 0, 1, 1, "existing"),
        (0.0, 2.0, 1, 3, 2, "design"),
        (2.0, 4.0, 1, 2, 1, "design"),
    ]
    with pytest.raises(ValueError, match="positive number of bins, got 0"):
        charts.histogram_records(design, 0, 0)
    with pytest.raises(ValueError, match="got 1"):
        charts.histogram_records(design, 1, 2)


def test_histograms_use_about_sqrt_n_bins() -> None:
    design = _design(120, api.Space(np.array([[0.0, 1.0]] * 6)))
    options = charts.MatrixOptions(tuple(range(6)))
    summary = charts.matrix_summary(design, options)
    assert summary == charts.MatrixSummary(
        n_points=120, shown_points=120, histogram_bins=12, cell_size=97
    )
    assert not summary.one_bin_per_point
    spec = charts.scatter_matrix_spec(design, options)
    for k, row in enumerate(_cells(spec)):
        records = _histogram(row[k])
        assert sum(r["count"] for r in records) == 120
        widths = [r["end"] - r["start"] for r in records]
        np.testing.assert_allclose(widths, 1.0 / 12, rtol=1e-9)
        # Bins are wide enough for a thin separator.
        assert row[k]["mark"]["stroke"] == "white"
    # One dimension with 1000 points: sqrt(1000) ~ 31.6 between the
    # divisors 25 and 40 (a tie), so 40 bins over 320 pixels.
    single = _design(1000, api.Space(np.array([[0.0, 1.0]])))
    summary = charts.matrix_summary(single, charts.MatrixOptions((0,)))
    assert (summary.histogram_bins, summary.cell_size) == (40, 320)
    # Up to five points, one bin per point.
    few = charts.matrix_summary(_design(5), charts.MatrixOptions((0, 1)))
    assert few.one_bin_per_point


def test_strata_table_counts_the_n_equal_strata() -> None:
    design = _design(120, api.Space(np.array([[0.0, 1.0], [-5.0, 5.0]]), ("a", "b")))
    assert charts.strata_table(design, [1, 0]) == {
        "dimension": ["b", "a"],
        "strata": [120, 120],
        "one point": [120, 120],
        "empty": [0, 0],
        "several points": [0, 0],
    }
    clustered = _with_points(
        np.array([[0.0], [0.1], [0.9], [1.0]]),
        api.Space(np.array([[0.0, 1.0]]), ("x",)),
    )
    assert charts.strata_table(clustered, [0]) == {
        "dimension": ["x"],
        "strata": [4],
        "one point": [0],
        "empty": [2],
        "several points": [2],
    }
    with pytest.raises(ValueError, match="distinct"):
        charts.strata_table(clustered, [0, 0])


def test_scatter_indices_keep_every_role_in_proportion() -> None:
    roles = ["existing"] * 10 + ["design"] * 990
    assert charts.scatter_indices(roles, 1).tolist() == list(range(1000))
    indices = charts.scatter_indices(roles, 10, budget=1000)
    assert indices.tolist() == sorted(set(indices.tolist()))
    chosen = [roles[i] for i in indices]
    assert chosen.count("existing") == 1  # max(100 * 10 // 1000, 1)
    assert chosen.count("design") == 99
    # Deterministic.
    assert np.array_equal(indices, charts.scatter_indices(roles, 10, budget=1000))
    # Tiny roles keep at least one point.
    tiny = charts.scatter_indices(["a"] + ["b"] * 999, 1, budget=10)
    assert tiny[0] == 0 and len(tiny) == 10
    assert charts.scatter_indices(["a"] * 5, 0).size == 0


def test_scatter_subset_does_not_alias_with_sobol() -> None:
    # Every fourth point of this Sobol' design has x0 >= 0.5; an evenly spaced
    # subset therefore left the left half of the matrix empty.
    design = api.sample(7997, api.Space(np.array([[0.0, 1.0]] * 6)), "sobol", seed=7)
    indices = charts.scatter_indices(["design"] * design.n_samples, 15)
    shown = design.points[indices]
    assert indices.size == 2000
    assert 0.4 < float(np.mean(shown[:, 0] < 0.5)) < 0.6
    cells = {(int(x * 8), int(y * 8)) for x, y in shown[:, :2]}
    assert len(cells) == 64


def test_histogram_edges_do_not_overflow() -> None:
    design = _design(10, api.Space(np.array([[0.0, 1e308]])))
    records = charts.histogram_records(design, 0, 10)
    edges = [r["start"] for r in records] + [r["end"] for r in records]
    assert all(np.isfinite(edges))


def test_matrix_rows_are_flush_so_columns_align() -> None:
    spec = charts.scatter_matrix_spec(
        _design(), charts.MatrixOptions((0, 1, 2), cell_size=100)
    )
    assert all(row["bounds"] == "flush" for row in spec["vconcat"])


def test_scatter_display_budget() -> None:
    design = _design(3000, api.Space(np.array([[0.0, 1.0]] * 6)))
    options = charts.MatrixOptions(tuple(range(6)))
    summary = charts.matrix_summary(design, options)
    assert summary.shown_points == charts.SCATTER_MARK_BUDGET // 15 == 2000
    spec = charts.scatter_matrix_spec(design, options)
    shown = spec["data"]["values"]
    assert len(shown) == 2000
    expected = charts.scatter_indices([charts.DESIGN_ROLE] * 3000, 15)
    assert [r["d0"] for r in shown] == design.points[expected, 0].tolist()
    marker = _cells(spec)[1][0]["mark"]
    assert marker["size"] == charts.marker_style(2000)["size"]
    # The histograms still count every point.
    for k, row in enumerate(_cells(spec)):
        assert sum(r["count"] for r in _histogram(row[k])) == 3000
    # Two dimensions: one scatter cell, every point fits in the budget.
    pair = charts.matrix_summary(design, charts.MatrixOptions((0, 1)))
    assert pair.shown_points == 3000


def test_unit_cube_matrix_uses_unit_domains_and_bins() -> None:
    design = _design(5)
    spec = charts.scatter_matrix_spec(
        design, charts.MatrixOptions((0, 1), unit_cube=True)
    )
    rows = _cells(spec)
    assert rows[1][0]["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
    assert rows[1][0]["encoding"]["y"]["scale"]["domain"] == [0.0, 1.0]
    assert [r["start"] for r in _histogram(rows[1][1])] == pytest.approx(
        [0.0, 0.2, 0.4, 0.6, 0.8]
    )
    values = [record["d1"] for record in spec["data"]["values"]]
    assert values == design.space.to_unit_cube(design.points)[:, 1].tolist()


def test_single_dimension_matrix_is_one_histogram() -> None:
    design = _design(4, api.Space(np.array([[0.0, 8.0]]), ("only",)))
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0,)))
    rows = _cells(spec)
    assert len(rows) == 1 and len(rows[0]) == 1
    cell = rows[0][0]
    assert cell["mark"]["type"] == "rect"
    assert cell["encoding"]["x"]["axis"]["title"] == "only"
    assert cell["width"] == 320
    assert spec["data"]["values"] == []  # no scatter cell, no point records
    assert [r["count"] for r in _histogram(cell)] == [1, 1, 1, 1]


def test_scatter_matrix_rejects_bad_options() -> None:
    design = _design()
    with pytest.raises(ValueError, match="at least one dimension"):
        charts.scatter_matrix_spec(design, charts.MatrixOptions(()))
    with pytest.raises(ValueError, match="distinct"):
        charts.scatter_matrix_spec(design, charts.MatrixOptions((1, 1)))


def test_point_records_subset() -> None:
    design = _design()
    records = charts.point_records(design, [1], indices=[5, 2])
    assert [r["d1"] for r in records] == design.points[[5, 2], 1].tolist()


def test_marker_style_applied_to_scatter_cells() -> None:
    design = _design(400)
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)))
    mark = _cells(spec)[1][0]["mark"]
    style = charts.marker_style(400)
    assert mark["size"] == style["size"]
    assert mark["opacity"] == style["opacity"]


def test_color_by_role_only_with_several_roles() -> None:
    design = _design(4)
    roles = ["existing", "design", "design", "design"]
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)), roles=roles)
    for i, row in enumerate(_cells(spec)):
        for j, cell in enumerate(row):
            # Histograms are colored (by a prefixed copy of the role, see
            # below), scatter markers outlined and filled.
            if i == j:
                assert cell["encoding"]["color"]["field"] == "bar"
                assert cell["transform"] == [
                    {"calculate": "'bar:' + datum.role", "as": "bar"},
                    {
                        "calculate": (
                            '"role: " + datum.role + \', \' + "from: " + '
                            "format(datum.start, '.4~g') + ', ' + \"to: \" + "
                            "format(datum.end, '.4~g') + ', ' + \"points: \" + "
                            "datum.count"
                        ),
                        "as": "description",
                    },
                ]
                # Screen readers get the role, not the prefixed bar value.
                assert cell["encoding"]["description"] == {
                    "field": "description",
                    "type": "nominal",
                }
            else:
                for channel in ("stroke", "fill", "shape"):
                    assert cell["encoding"][channel]["field"] == "role"
    assert [r["role"] for r in spec["data"]["values"]] == roles
    histogram = _histogram(_cells(spec)[0][0])
    assert sorted(r["role"] for r in histogram) == sorted(roles)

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


def test_nearest_neighbor_distances_keep_tiny_separations() -> None:
    distances = charts.nearest_neighbor_distances(np.array([[0.9], [0.900000001]]))
    np.testing.assert_allclose(distances, [1e-9, 1e-9], rtol=1e-6)
    assert np.all(distances > 0.0)


def test_nearest_neighbor_distances_of_duplicates_are_exactly_zero() -> None:
    rng = np.random.default_rng(5)
    points = rng.random((40, 3))
    points[[7, 21]] = points[3]
    distances = charts.nearest_neighbor_distances(points)
    assert distances[3] == distances[7] == distances[21] == 0.0
    assert np.count_nonzero(distances == 0.0) == 3
    distances = charts.nearest_neighbor_distances(
        np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 1.0]])
    )
    assert distances.tolist() == [0.0, 0.0, math.sqrt(0.5)]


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
    assert x["title"] == "nearest-neighbor distance (unit cube)"
    assert x["bin"]["maxbins"] == charts.NN_MAX_BINS
    assert x["bin"]["extent"] == [0.0, max(values)]
    assert spec["encoding"]["y"]["aggregate"] == "count"
    assert "color" not in spec["encoding"]


def test_nearest_neighbor_spec_skipped_for_one_point() -> None:
    design = _design(1)
    assert charts.nearest_neighbor_spec(design) is None


def test_specs_validate_against_vega_lite_schema() -> None:
    design = _design(6)
    roles = ["existing"] + ["design"] * 5
    for unit_cube in (False, True):
        for dimensions in [(0,), (0, 1, 2)]:
            for cell_size in (None, 4):
                spec = charts.scatter_matrix_spec(
                    design,
                    charts.MatrixOptions(
                        dimensions, unit_cube=unit_cube, cell_size=cell_size
                    ),
                )
                altair.VConcatChart.from_dict(spec)  # raises on an invalid spec
    altair.VConcatChart.from_dict(
        charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)), roles=roles)
    )
    nn = charts.nearest_neighbor_spec(design, roles=roles)
    assert nn is not None
    altair.Chart.from_dict(nn)


# --- method comparison --------------------------------------------------------


def _panels(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the panels of a comparison spec in display order."""
    return [panel for row in spec["vconcat"] for panel in row["hconcat"]]


def _method_designs(n_samples: int = 8, space: api.Space = SPACE) -> list[api.Design]:
    return [api.sample(n_samples, space, m, seed=3) for m in ("sobol", "lhs", "gfp")]


def test_comparison_spec_scatter_panels() -> None:
    designs = _method_designs()
    spec = charts.comparison_spec(designs, (2, 0), titles=["A", "B", "C"])

    assert [len(row["hconcat"]) for row in spec["vconcat"]] == [3]
    panels = _panels(spec)
    assert [panel["title"] for panel in panels] == ["A", "B", "C"]
    for panel, design in zip(panels, designs, strict=True):
        assert panel["mark"]["type"] == "circle"
        assert panel["width"] == panel["height"] == charts.COMPARISON_CELL
        x, y = panel["encoding"]["x"], panel["encoding"]["y"]
        # Fixed internal field names; dimension names only as axis titles.
        assert (x["field"], y["field"]) == ("d2", "d0")
        assert (x["axis"]["title"], y["axis"]["title"]) == ("length [m]", "a.b")
        assert x["scale"]["domain"] == [0.0, 0.001]
        assert y["scale"]["domain"] == [-5.0, 5.0]
        values = panel["data"]["values"]
        assert [record["d2"] for record in values] == design.points[:, 2].tolist()
        assert [record["d0"] for record in values] == design.points[:, 0].tolist()
        assert "color" not in panel["encoding"]


def test_comparison_spec_defaults_to_method_titles_and_unit_cube() -> None:
    designs = _method_designs()
    spec = charts.comparison_spec(designs[:2], (0, 1), unit_cube=True, cell_size=99)
    assert [len(row["hconcat"]) for row in spec["vconcat"]] == [2]
    assert [panel["title"] for panel in _panels(spec)] == ["sobol", "lhs"]
    for panel, design in zip(_panels(spec), designs[:2], strict=True):
        assert panel["width"] == 99
        assert panel["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
        unit = design.space.to_unit_cube(design.points)
        assert [r["d1"] for r in panel["data"]["values"]] == unit[:, 1].tolist()


def test_comparison_spec_wraps_after_three_columns() -> None:
    designs = [api.sample(4, SPACE, method, seed=0) for method in api.list_methods()]
    spec = charts.comparison_spec(designs, (0, 1))
    assert "concat" not in spec  # rendered empty by Streamlit's Vega
    assert charts.COMPARISON_COLUMNS == 3
    assert [len(row["hconcat"]) for row in spec["vconcat"]] == [3, 2]
    assert [panel["title"] for panel in _panels(spec)] == list(api.list_methods())


def test_comparison_spec_one_dimension_shows_histograms() -> None:
    space = api.Space(np.array([[0.0, 8.0]]), ("only",))
    designs = _method_designs(n_samples=4, space=space)
    spec = charts.comparison_spec(designs, (0,))
    for panel in _panels(spec):
        assert panel["mark"]["type"] == "rect"
        assert panel["encoding"]["x"]["axis"]["title"] == "only"
        bars = panel["data"]["values"]
        assert sum(bar["count"] for bar in bars) == 4
        assert {bar["end"] - bar["start"] for bar in bars} == {2.0}


def test_comparison_histograms_share_one_count_scale() -> None:
    space = api.Space(np.array([[0.0, 4.0]]), ("only",))
    spread = _with_points(np.array([[0.5], [1.5], [2.5], [3.5]]), space)
    clustered = _with_points(np.array([[0.1], [0.2], [0.3], [2.5]]), space)
    single = _with_points(np.array([[0.5], [1.5], [2.5], [2.6]]), space)
    spec = charts.comparison_spec([spread, clustered, single], (0,))

    peaks = [
        max(bar["count"] for bar in panel["data"]["values"]) for panel in _panels(spec)
    ]
    assert peaks == [1, 3, 2]
    for panel in _panels(spec):
        y = panel["encoding"]["y"]
        # Every panel spans 0 to the largest count of any panel.
        assert y["scale"]["domain"] == [0, 3]
        assert y["scale"]["nice"] is False
        assert y["axis"]["format"] == "d"
        assert y["axis"]["tickMinStep"] == 1
        assert y["axis"]["tickCount"] == 3


def test_comparison_spec_respects_shared_scatter_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(charts, "SCATTER_MARK_BUDGET", 60)
    designs = _method_designs(n_samples=40)
    assert charts.comparison_shown_points(40, 3) == 20
    assert charts.comparison_shown_points(40, 1) == 40
    spec = charts.comparison_spec(designs, (0, 1))
    for panel in _panels(spec):
        assert len(panel["data"]["values"]) == 20
    again = charts.comparison_spec(designs, (0, 1))
    assert again == spec  # the display subset is deterministic


@pytest.mark.parametrize(
    ("dimensions", "message"),
    [
        ((), "one or two dimensions"),
        ((0, 1, 2), "one or two dimensions"),
        ((1, 1), "distinct"),
        ((0, 3), "in [0, 3)"),
    ],
)
def test_comparison_spec_rejects_bad_dimensions(
    dimensions: tuple[int, ...], message: str
) -> None:
    with pytest.raises(
        ValueError, match=message.replace("[", r"\[").replace(")", r"\)")
    ):
        charts.comparison_spec(_method_designs(), dimensions)


def test_comparison_spec_rejects_bad_inputs() -> None:
    designs = _method_designs()
    with pytest.raises(ValueError, match="at least one design"):
        charts.comparison_spec([], (0, 1))
    other = api.sample(8, api.Space(np.array([[0.0, 1.0]] * 3)), "sobol", seed=0)
    with pytest.raises(ValueError, match="same space"):
        charts.comparison_spec([designs[0], other], (0, 1))
    with pytest.raises(ValueError, match="one title per design"):
        charts.comparison_spec(designs, (0, 1), titles=["a"])
    with pytest.raises(ValueError, match="positive int cell size"):
        charts.comparison_spec(designs, (0, 1), cell_size=0)


def test_comparison_specs_validate_against_vega_lite_schema() -> None:
    designs = [api.sample(4, SPACE, method, seed=0) for method in api.list_methods()]
    for count in (1, len(designs)):
        for dimensions in ((0, 1), (1,)):
            spec = charts.comparison_spec(designs[:count], dimensions)
            altair.VConcatChart.from_dict(spec)  # raises on an invalid spec


def _augmented(n_existing: int = 3, n_new: int = 5) -> api.Design:
    existing = SPACE.from_unit_cube(
        np.linspace(0.1, 0.3, n_existing * 3).reshape(-1, 3)
    )
    return api.augment(existing, n_new, SPACE, "gfp", seed=2)


def test_design_roles() -> None:
    design = _augmented()
    assert charts.design_roles(design) == ["existing"] * 3 + ["new"] * 5
    assert charts.design_roles(_design(2)) == [charts.DESIGN_ROLE] * 2


def test_role_colors_and_legend_of_augmented_design() -> None:
    design = _augmented()
    roles = charts.design_roles(design)
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)), roles=roles)
    altair.VConcatChart.from_dict(spec)  # raises on an invalid spec
    colors = [charts.ROLE_COLORS["existing"], charts.ROLE_COLORS["new"]]
    stroke = _cells(spec)[1][0]["encoding"]["stroke"]
    assert stroke["scale"] == {"domain": ["existing", "new"], "range": colors}
    assert stroke["title"] == "points"
    # The histograms keep the role colors, on a prefixed domain that Vega-Lite
    # does not merge into the scatter legend, which is the one legend.
    for k in (0, 1):
        color = _cells(spec)[k][k]["encoding"]["color"]
        assert color["scale"] == {
            "domain": ["bar:existing", "bar:new"],
            "range": colors,
        }
        assert color["legend"] is None
    # With one dimension, the histogram holds the legend (filled symbols, so
    # without the scatter legend's thin outlines).
    single = charts.scatter_matrix_spec(design, charts.MatrixOptions((0,)), roles=roles)
    single_legend = _cells(single)[0][0]["encoding"]["color"]["legend"]
    assert single_legend == {
        key: value
        for key, value in stroke["legend"].items()
        if key != "symbolStrokeWidth"
    }
    # Histogram bars of the two roles stack: the second starts on the first.
    bars = _histogram(_cells(spec)[0][0])
    tops: dict[tuple[float, float], int] = {}
    for bar in bars:
        key = (bar["start"], bar["end"])
        assert bar["base"] == tops.get(key, 0)
        tops[key] = bar["top"]
    assert sum(bar["count"] for bar in bars) == design.n_samples
    nn = charts.nearest_neighbor_spec(design, roles=roles)
    assert nn is not None
    altair.Chart.from_dict(nn)
    assert nn["encoding"]["color"]["scale"]["domain"] == ["existing", "new"]


def test_unknown_roles_get_fallback_colors() -> None:
    design = _design(3)
    roles = ["first", "second", "existing"]
    spec = charts.nearest_neighbor_spec(design, roles=roles)
    assert spec is not None
    scale = spec["encoding"]["color"]["scale"]
    assert scale["domain"] == roles
    assert scale["range"][2] == charts.ROLE_COLORS["existing"]
    assert len(set(scale["range"])) == 3


def test_strata_table_counts_strata_per_role() -> None:
    design = _augmented(n_existing=2, n_new=6)
    roles = charts.design_roles(design)
    table = charts.strata_table(design, [0, 2], roles=roles)
    assert list(table) == [
        "dimension",
        "strata",
        "one point",
        "empty",
        "several points",
        "with existing",
        "with new",
    ]
    unit = design.space.to_unit_cube(design.points)
    for row, dimension in enumerate([0, 2]):
        bins = np.clip(np.floor(unit[:, dimension] * 8).astype(int), 0, 7)
        assert table["with existing"][row] == len(set(bins[:2]))
        assert table["with new"][row] == len(set(bins[2:]))
    # One role: no role columns.
    assert "with design" not in charts.strata_table(design, [0])
    with pytest.raises(ValueError, match="one role per point"):
        charts.strata_table(design, [0], roles=["new"])


# --- background points (unselected candidates) ------------------------------


def test_background_indices_use_the_budget_left() -> None:
    assert charts.background_indices(100, 1, 10, budget=1000).size == 100
    assert charts.background_indices(100, 2, 10, budget=100).size == 40
    assert charts.background_indices(100, 2, 50, budget=100).size == 0
    assert charts.background_indices(100, 3, 33, budget=100).size == 0
    assert charts.background_indices(0, 1, 0).size == 0
    assert charts.background_indices(5, 0, 0).size == 0
    subset = charts.background_indices(50_000, 1, 10)
    assert subset.size == charts.SCATTER_MARK_BUDGET - 10
    assert np.array_equal(subset, charts.background_indices(50_000, 1, 10))


def test_scatter_matrix_draws_background_faintly_behind() -> None:
    space = api.Space(np.array([[0.0, 10.0], [0.0, 1.0]]), ("a", "b"))
    design = api.sample(4, space, "sobol", seed=0)
    background = np.array([[5.0, 0.5], [10.0, 1.0]])
    spec = charts.scatter_matrix_spec(
        design, charts.MatrixOptions((0, 1), unit_cube=True), background=background
    )
    records = spec["data"]["values"]
    assert [r["role"] for r in records] == ["candidate"] * 2 + ["design"] * 4
    assert records[0] == {"d0": 0.5, "d1": 0.5, "role": "candidate"}
    scatter = spec["vconcat"][1]["hconcat"][0]
    assert scatter["encoding"]["stroke"]["scale"]["domain"] == ["candidate", "design"]
    opacity = scatter["encoding"]["opacity"]
    assert opacity["scale"]["range"] == [
        charts.CANDIDATE_OPACITY,
        charts.FOREGROUND_OPACITY,
    ]
    # The histograms count the point set only.
    histogram = spec["vconcat"][0]["hconcat"][0]
    assert sum(bar["count"] for bar in histogram["data"]["values"]) == 4
    assert {bar["role"] for bar in histogram["data"]["values"]} == {"design"}
    summary = charts.matrix_summary(
        design, charts.MatrixOptions((0, 1)), background=background
    )
    assert (summary.n_background, summary.shown_background) == (2, 2)
    altair.VConcatChart.from_dict(spec)  # raises on an invalid spec


def test_background_is_ignored_with_one_dimension_or_none_given() -> None:
    space = api.Space(np.array([[0.0, 1.0]]))
    design = api.sample(4, space, "sobol", seed=0)
    spec = charts.scatter_matrix_spec(
        design, charts.MatrixOptions((0,)), background=[[0.5]]
    )
    assert spec["data"]["values"] == []
    assert "color" not in spec["vconcat"][0]["hconcat"][0]["encoding"]
    plain = charts.scatter_matrix_spec(
        api.sample(4, api.Space(np.array([[0.0, 1.0]] * 2)), "sobol", seed=0),
        charts.MatrixOptions((0, 1)),
        background=np.empty((0,)),
    )
    assert "opacity" not in plain["vconcat"][1]["hconcat"][0]["encoding"]


def test_background_must_match_the_dimensions() -> None:
    design = api.sample(4, api.Space(np.array([[0.0, 1.0]] * 2)), "sobol", seed=0)
    with pytest.raises(ValueError, match=r"expected background points of shape"):
        charts.scatter_matrix_spec(
            design, charts.MatrixOptions((0, 1)), background=[[0.5]]
        )


# --- foreground priority of the scatter subset ------------------------------


def test_selected_points_are_not_dropped_for_the_background() -> None:
    # Six dimensions: 15 scatter cells and 2,000 marks per cell. Rounding the
    # quota of each role down used to leave a spare slot that went to an
    # unselected candidate while a selected point was dropped.
    space = api.Space(np.array([[0.0, 1.0]] * 6))
    existing = api.sample(2000, space, "sobol", seed=1).points
    candidates = api.sample(5, space, "sobol", seed=2).points
    combined = selection.SelectedPoints(
        np.vstack([existing, candidates[:2]]), space, 2000
    )
    roles = combined.roles()
    assert roles == [charts.EXISTING_ROLE] * 2000 + [charts.SELECTED_ROLE] * 2
    spec = charts.scatter_matrix_spec(
        combined,
        charts.MatrixOptions(tuple(range(6))),
        roles=roles,
        background=candidates[2:],
    )
    shown = [record["role"] for record in spec["data"]["values"]]
    assert shown.count(charts.SELECTED_ROLE) == 2
    assert shown.count(charts.EXISTING_ROLE) == 1998
    assert shown.count(charts.CANDIDATE_ROLE) == 0


@pytest.mark.parametrize("priority", [charts.SELECTED_ROLE, charts.NEW_ROLE])
@pytest.mark.parametrize("n_cells", [1, 3, 15])
@pytest.mark.parametrize("budget", [10, 97, 1000, 30_000])
def test_priority_roles_come_first_and_fill_the_limit(
    priority: str, n_cells: int, budget: int
) -> None:
    limit = max(budget // n_cells, 1)
    rng = np.random.default_rng(budget * 31 + n_cells)
    for _ in range(20):
        n_priority = int(rng.integers(1, 2 * limit + 2))
        n_existing = int(rng.integers(0, 3 * limit + 2))
        roles = [charts.EXISTING_ROLE] * n_existing + [priority] * n_priority
        rng.shuffle(roles)
        indices = charts.scatter_indices(roles, n_cells, budget=budget)
        chosen = [roles[i] for i in indices]
        n = len(roles)
        assert indices.tolist() == sorted(set(indices.tolist()))
        # Selected or new points are drawn in full whenever they fit.
        if n_priority <= limit:
            assert chosen.count(priority) == n_priority
        # Every role stays visible.
        assert set(chosen) == set(roles)
        # The foreground uses the whole limit, and more only to keep one
        # point of every role.
        n_rest = int(n_existing > 0)
        if n <= limit:
            expected = n
        elif n_priority <= limit:
            expected = max(limit, n_priority + n_rest)
        else:
            expected = limit + n_rest
        assert len(chosen) == expected
        # So no mark is left for the background.
        if n > limit:
            left = charts.background_indices(1000, n_cells, len(chosen), budget=budget)
            assert left.size == 0
        assert np.array_equal(
            indices, charts.scatter_indices(roles, n_cells, budget=budget)
        )


def test_foreground_quotas_use_the_largest_remainder() -> None:
    roles = ["a"] * 5 + ["b"] * 5 + ["c"] * 5
    chosen = [roles[i] for i in charts.scatter_indices(roles, 1, budget=10)]
    # 10/3 each: the spare slot goes to the first role, not to the background.
    assert len(chosen) == 10
    assert sorted(chosen.count(role) for role in "abc") == [3, 3, 4]


def test_foreground_quotas_never_exceed_the_limit_for_the_minimum_of_one() -> None:
    # The minimum of one point per role is taken from the larger roles.
    roles = ["a"] * 100 + ["b", "c"]
    chosen = [roles[i] for i in charts.scatter_indices(roles, 1, budget=10)]
    assert len(chosen) == 10
    assert [chosen.count(role) for role in "abc"] == [8, 1, 1]
    assert charts._shares([100, 1, 1], 10) == [8, 1, 1]


def test_shares_break_equal_remainders_by_order() -> None:
    # 6 * 2 / 9 and 6 * 5 / 9 leave the same remainder (3/9) in exact
    # arithmetic, which floating point does not reproduce.
    assert charts._shares([2, 2, 5], 6) == [2, 1, 3]


def test_shares_fill_the_capacity_exactly() -> None:
    rng = np.random.default_rng(3)
    for _ in range(2000):
        sizes = rng.integers(0, 60, size=int(rng.integers(1, 7))).tolist()
        sizes[int(rng.integers(len(sizes)))] += 1  # at least one non-empty size
        total = sum(sizes)
        non_empty = sum(size > 0 for size in sizes)
        capacity = int(rng.integers(0, total + 5))
        shares = charts._shares(sizes, capacity)
        assert all(0 <= s <= size for s, size in zip(shares, sizes, strict=True))
        # Every non-empty size keeps at least one.
        assert all(s >= 1 for s, size in zip(shares, sizes, strict=True) if size)
        if capacity >= non_empty:
            assert sum(shares) == min(capacity, total)
        else:
            assert sum(shares) == non_empty


def test_one_dimension_shows_no_background() -> None:
    design = api.sample(4, api.Space(np.array([[0.0, 1.0]])), "sobol", seed=0)
    summary = charts.matrix_summary(
        design, charts.MatrixOptions((0,)), background=[[0.5], [0.25]]
    )
    assert (summary.n_background, summary.shown_background) == (2, 0)


# --- role markers (color, shape, size) --------------------------------------


def test_existing_points_are_larger_hollow_blue_squares() -> None:
    design = _augmented()
    roles = charts.design_roles(design)
    spec = charts.scatter_matrix_spec(design, charts.MatrixOptions((0, 1)), roles=roles)
    altair.VConcatChart.from_dict(spec)  # raises on an invalid spec
    cell = _cells(spec)[1][0]
    marker = charts.marker_style(design.n_samples)
    assert cell["mark"] == {
        "type": "point",
        "filled": False,
        "opacity": marker["opacity"],
    }
    encoding = cell["encoding"]
    assert "color" not in encoding
    assert encoding["stroke"]["scale"]["range"] == ["#1f6fd1", "#e45756"]
    # Existing squares are outlines; new circles are filled, without outline.
    assert encoding["fill"]["scale"]["range"] == ["transparent", "#e45756"]
    assert _emphasis(encoding, "strokeWidth") == {
        "existing": charts.HOLLOW_STROKE_WIDTH,
        "new": 0.0,
    }
    assert encoding["shape"]["scale"] == {
        "domain": ["existing", "new"],
        "range": ["square", "circle"],
    }
    existing_size, new_size = encoding["size"]["scale"]["range"]
    assert new_size == marker["size"]
    assert existing_size > new_size
    # One merged legend: stroke, fill and shape share the field, title,
    # domain and legend, so the legend symbols are the markers.
    legend = encoding["stroke"]["legend"]
    for channel in ("stroke", "fill", "shape"):
        assert encoding[channel]["field"] == "role"
        assert encoding[channel]["title"] == encoding["stroke"]["title"]
        assert encoding[channel]["scale"]["domain"] == ["existing", "new"]
        assert encoding[channel]["legend"] == legend
    assert encoding["size"]["legend"] is None
    # Size uses a prefixed copy of the role, so the legend symbols keep a
    # fixed size.
    assert cell["transform"] == [
        {"calculate": "'emphasis:' + datum.role", "as": "emphasis"}
    ]
    assert encoding["size"]["field"] == "emphasis"
    assert legend == {
        "orient": "top",
        "symbolSize": 80.0,
        "symbolOpacity": 1,
        "symbolStrokeWidth": charts.HOLLOW_STROKE_WIDTH,
    }
    # The histogram bars keep the role colors but take no shape.
    histogram = _cells(spec)[0][0]["encoding"]
    assert histogram["color"]["scale"]["range"] == ["#1f6fd1", "#e45756"]
    assert "shape" not in histogram
    # Existing points are drawn first, below the new ones.
    assert [r["role"] for r in spec["data"]["values"]] == roles


def test_candidates_are_small_faint_gray_circles() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]), ("a", "b"))
    combined = api.sample(5, space, "sobol", seed=0)
    roles = ["existing"] * 2 + ["selected"] * 3
    background = api.sample(20, space, "sobol", seed=1).points
    spec = charts.scatter_matrix_spec(
        combined, charts.MatrixOptions((0, 1)), roles=roles, background=background
    )
    altair.VConcatChart.from_dict(spec)
    encoding = _cells(spec)[1][0]["encoding"]
    domain = ["candidate", "existing", "selected"]
    assert encoding["stroke"]["scale"] == {
        "domain": domain,
        "range": ["#9a9a9a", "#1f6fd1", "#e45756"],
    }
    assert encoding["fill"]["scale"] == {
        "domain": domain,
        "range": ["#9a9a9a", "transparent", "#e45756"],
    }
    assert encoding["shape"]["scale"]["range"] == ["circle", "square", "circle"]
    candidate_size, existing_size, selected_size = encoding["size"]["scale"]["range"]
    assert candidate_size <= 0.5 * selected_size < existing_size
    assert encoding["opacity"]["field"] == "emphasis"
    candidate_opacity, *foreground = encoding["opacity"]["scale"]["range"]
    assert candidate_opacity <= charts.CANDIDATE_OPACITY <= 0.35
    assert foreground == [charts.FOREGROUND_OPACITY] * 2
    # Draw order: candidates, then existing, then selected on top.
    drawn = [r["role"] for r in spec["data"]["values"]]
    assert drawn == ["candidate"] * 20 + roles


def test_single_role_chart_has_no_role_legend() -> None:
    spec = charts.scatter_matrix_spec(_design(6), charts.MatrixOptions((0, 1)))
    for row in _cells(spec):
        for cell in row:
            for channel in ("color", "shape", "size", "opacity"):
                assert channel not in cell["encoding"]
    scatter = _cells(spec)[1][0]
    assert scatter["mark"]["type"] == "circle"
    assert scatter["mark"]["size"] == charts.marker_style(6)["size"]


def _scatter_role_cell(
    n_existing: int, n_new: int, n_background: int, new_role: str = "selected"
) -> tuple[dict[str, Any], dict[str, float]]:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]), ("a", "b"))
    combined = api.sample(n_existing + n_new, space, "sobol", seed=0)
    roles = ["existing"] * n_existing + [new_role] * n_new
    background = (
        api.sample(n_background, space, "sobol", seed=1).points
        if n_background
        else None
    )
    spec = charts.scatter_matrix_spec(
        combined, charts.MatrixOptions((0, 1)), roles=roles, background=background
    )
    altair.VConcatChart.from_dict(spec)  # raises on an invalid spec
    marker = charts.marker_style(n_existing + n_new + n_background)
    return _cells(spec)[1][0], marker


def _emphasis(encoding: dict[str, Any], channel: str) -> dict[str, float]:
    """Map role to value of a size or opacity scale, checking its form."""
    definition = encoding[channel]
    scale = definition["scale"]
    # Ordinal, not Vega-Lite's default point scale, which interpolates the
    # range instead of mapping it one to one.
    assert scale["type"] == "ordinal"
    assert definition["field"] == "emphasis"
    assert definition["legend"] is None
    assert len(scale["domain"]) == len(scale["range"])
    roles = [value.removeprefix("emphasis:") for value in scale["domain"]]
    assert scale["domain"] == [f"emphasis:{role}" for role in roles]
    return dict(zip(roles, scale["range"], strict=True))


def test_three_roles_map_size_and_opacity_one_to_one() -> None:
    cell, marker = _scatter_role_cell(n_existing=2, n_new=8, n_background=20)
    encoding = cell["encoding"]
    size = _emphasis(encoding, "size")
    opacity = _emphasis(encoding, "opacity")
    assert _emphasis(encoding, "strokeWidth") == {
        "candidate": 0.0,
        "existing": charts.HOLLOW_STROKE_WIDTH,
        "selected": 0.0,
    }
    assert size == {
        "candidate": 0.5 * marker["size"],
        "existing": 1.3 * marker["size"],
        "selected": marker["size"],
    }
    assert size["existing"] > size["selected"] > size["candidate"]
    assert opacity == {
        "candidate": min(marker["opacity"], charts.CANDIDATE_OPACITY),
        "existing": charts.FOREGROUND_OPACITY,
        "selected": charts.FOREGROUND_OPACITY,
    }


def test_emphasis_domain_is_separate_from_the_legend_domain() -> None:
    cell, _ = _scatter_role_cell(n_existing=2, n_new=8, n_background=990)
    encoding = cell["encoding"]
    legend_domain = encoding["stroke"]["scale"]["domain"]
    for channel in ("fill", "shape"):
        assert encoding[channel]["scale"]["domain"] == legend_domain
    for channel in ("size", "opacity", "strokeWidth"):
        assert not set(encoding[channel]["scale"]["domain"]) & set(legend_domain)
    # The one legend (stroke, fill and shape) draws fixed, opaque symbols.
    for channel in ("stroke", "fill", "shape"):
        legend = encoding[channel]["legend"]
        assert legend["symbolSize"] == 80.0
        assert legend["symbolOpacity"] == 1
    assert cell["transform"] == [
        {"calculate": "'emphasis:' + datum.role", "as": "emphasis"}
    ]


@pytest.mark.parametrize(
    ("n_existing", "n_new", "new_role"),
    [(100, 300, "new"), (12, 500, "selected")],
)
def test_new_points_keep_a_minimum_size_and_opacity(
    n_existing: int, n_new: int, new_role: str
) -> None:
    cell, marker = _scatter_role_cell(n_existing, n_new, 0, new_role=new_role)
    assert marker["opacity"] < charts.PRIORITY_MIN_OPACITY < charts.FOREGROUND_OPACITY
    assert marker["size"] < charts.PRIORITY_MIN_SIZE
    opacity = _emphasis(cell["encoding"], "opacity")
    # Existing points stay opaque; new and selected points do not fade or
    # shrink below the minimum, while existing squares keep marker_style.
    assert opacity == {
        "existing": charts.FOREGROUND_OPACITY,
        new_role: charts.PRIORITY_MIN_OPACITY,
    }
    assert _emphasis(cell["encoding"], "size") == {
        "existing": 1.3 * marker["size"],
        new_role: charts.PRIORITY_MIN_SIZE,
    }


def test_minimums_leave_small_point_sets_unchanged() -> None:
    cell, marker = _scatter_role_cell(4, 20, 0, new_role="new")
    assert marker["opacity"] > charts.PRIORITY_MIN_OPACITY
    assert marker["size"] > charts.PRIORITY_MIN_SIZE
    assert _emphasis(cell["encoding"], "opacity")["new"] == marker["opacity"]
    assert _emphasis(cell["encoding"], "size")["new"] == marker["size"]


def test_chart_text_sets_titles() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.sample(6, space, "lhs", seed=0)
    text = charts.ChartText(
        count="C", points="P", start="S", end="E", role="R", nearest_neighbor="N"
    )
    roles = ["existing"] * 2 + ["new"] * 4
    matrix = charts.scatter_matrix_spec(
        design, charts.MatrixOptions(dimensions=(0, 1)), roles=roles, text=text
    )
    histogram = matrix["vconcat"][0]["hconcat"][0]["encoding"]
    assert histogram["y"]["axis"]["title"] == "C"
    assert [item["title"] for item in histogram["tooltip"]] == ["S", "E", "P", "R"]
    assert histogram["color"]["title"] == "P"
    nearest = charts.nearest_neighbor_spec(design, roles=roles, text=text)
    assert nearest is not None
    assert nearest["encoding"]["x"]["title"] == "N"
    assert nearest["encoding"]["y"]["title"] == "P"
    compared = charts.comparison_spec([design], (1,), text=text)
    panel = compared["vconcat"][0]["hconcat"][0]["encoding"]
    assert panel["y"]["axis"]["title"] == "C"
    # The default titles are English.
    default = charts.nearest_neighbor_spec(design)
    assert default is not None
    assert (
        default["encoding"]["x"]["title"] == charts.DEFAULT_CHART_TEXT.nearest_neighbor
    )
    assert charts.DEFAULT_CHART_TEXT == charts.ChartText()


JAPANESE_ROLES = {
    charts.DESIGN_ROLE: "計画",
    charts.EXISTING_ROLE: "既存点",
    charts.NEW_ROLE: "新しい点",
    charts.SELECTED_ROLE: "選択した点",
    charts.CANDIDATE_ROLE: "候補点",
}


def test_role_label_expression() -> None:
    assert charts.role_label_expression("datum.role", {}) is None
    assert charts.role_label_expression("datum.role", {"new": "new"}) is None
    expression = charts.role_label_expression(
        "datum.label", {"new": "new", "existing": "既存点", 'a"b': "c\\d"}
    )
    assert expression == (
        'datum.label === "existing" ? "既存点" : '
        'datum.label === "a\\"b" ? "c\\\\d" : datum.label'
    )


def test_role_labels_change_only_legends_and_tooltips() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]), ("a", "b"))
    design = api.sample(6, space, "lhs", seed=0)
    roles = ["existing"] * 2 + ["new"] * 4
    options = charts.MatrixOptions(dimensions=(0, 1))
    text = charts.ChartText(roles=JAPANESE_ROLES)
    background = np.array([[0.5, 0.5], [0.25, 1.5]])
    plain = charts.scatter_matrix_spec(
        design, options, roles=roles, background=background
    )
    labeled = charts.scatter_matrix_spec(
        design, options, roles=roles, background=background, text=text
    )
    expression = charts.role_label_expression("datum.label", JAPANESE_ROLES)
    histogram = labeled["vconcat"][0]["hconcat"][0]
    scatter = labeled["vconcat"][1]["hconcat"][0]
    # The data and the stroke, fill, shape, size and opacity scales keep
    # role ids.
    assert histogram["data"] == plain["vconcat"][0]["hconcat"][0]["data"]
    plain_scatter = plain["vconcat"][1]["hconcat"][0]
    for channel in ("stroke", "fill", "shape"):
        assert (
            scatter["encoding"][channel]["scale"]
            == plain_scatter["encoding"][channel]["scale"]
        )
        assert scatter["encoding"][channel]["legend"]["labelExpr"] == expression
    assert histogram["transform"] == [
        {
            "calculate": charts.role_label_expression("datum.role", JAPANESE_ROLES),
            "as": "role_label",
        },
        {"calculate": "'bar:' + datum.role", "as": "bar"},
        {
            "calculate": (
                '"role: " + datum.role_label + \', \' + "from: " + '
                "format(datum.start, '.4~g') + ', ' + \"to: \" + "
                "format(datum.end, '.4~g') + ', ' + \"points: \" + datum.count"
            ),
            "as": "description",
        },
    ]
    assert histogram["encoding"]["tooltip"][-1]["field"] == "role_label"
    altair.VConcatChart.from_dict(labeled)  # raises on an invalid spec

    nearest = charts.nearest_neighbor_spec(design, roles=roles, text=text)
    assert nearest is not None
    assert nearest["encoding"]["color"]["legend"]["labelExpr"] == expression
    assert [item.get("field") for item in nearest["encoding"]["tooltip"]] == [
        "distance",
        None,
        "role_label",
    ]
    assert nearest["encoding"]["tooltip"][0]["bin"] == nearest["encoding"]["x"]["bin"]
    altair.Chart.from_dict(nearest)

    # Without labels (or with one role), the specs are those of the default.
    assert "labelExpr" not in plain_scatter["encoding"]["stroke"]["legend"]
    # Without labels, the histogram computes only the bar colors and the
    # description, with the role ids.
    plain_transform = plain["vconcat"][0]["hconcat"][0]["transform"]
    assert [step["as"] for step in plain_transform] == ["bar", "description"]
    assert "datum.role +" in plain_transform[1]["calculate"]
    single = charts.nearest_neighbor_spec(design, text=text)
    assert single == charts.nearest_neighbor_spec(design)
    english = charts.ChartText(roles={role: role for role in JAPANESE_ROLES})
    assert (
        charts.scatter_matrix_spec(
            design, options, roles=roles, background=background, text=english
        )
        == plain
    )
    assert charts.nearest_neighbor_spec(design, roles=roles, text=english) == (
        charts.nearest_neighbor_spec(design, roles=roles)
    )
