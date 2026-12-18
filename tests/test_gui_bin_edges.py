"""Histogram and strata binning of points that lie exactly on a bin edge.

The bars of the histograms, the strata table and the comparison panels
count every point in the bin whose shown edges ``[start, end)`` hold it (the
last bin closed). Recomputing a unit coordinate as ``(x - lo) / (hi - lo)``
from the original value loses an exact edge for bounds that are not round
numbers (such as unit coordinate 0.75 normalized back to
0.7499999999999999), so a point on an edge fell into the bin below.
"""

from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import charts

NON_ROUND_BOUNDS = [(-3.3, 7.9), (0.1, 0.7), (1e6 + 0.1, 1e6 + 0.7)]
METHODS = ["sobol", "lhs"]
VERSIONS = {"optiseed": "test", "numpy": "test", "scipy": "test"}


def _design(bounds: tuple[float, float], method: str, n: int = 8) -> api.Design:
    # Unscrambled Sobol' points lie on the bin edges (unit coordinates j / 8);
    # Latin hypercube points lie inside the strata.
    space = api.Space(np.array([bounds]), ("x",))
    if method == "sobol":
        return api.sample(n, space, "sobol", config=api.SobolConfig(scramble=False))
    return api.sample(n, space, "lhs", seed=0)


def _assert_bars_hold_the_points_between_their_edges(
    records: list[dict[str, Any]], values: np.ndarray, upper: float
) -> None:
    # Only non-empty bins have a bar; the bin ending at ``upper`` is closed.
    for record in records:
        start, end = float(record["start"]), float(record["end"])
        inside = (values >= start) & ((values < end) | (end == upper))
        assert np.count_nonzero(inside) == record["count"]
    assert sum(int(r["count"]) for r in records) == values.size


@pytest.mark.parametrize("unit_cube", [False, True])
@pytest.mark.parametrize("n_bins", [4, 8])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bounds", NON_ROUND_BOUNDS)
def test_linear_histograms_count_points_on_edges_in_the_bin_above(
    bounds: tuple[float, float], method: str, n_bins: int, unit_cube: bool
) -> None:
    design = _design(bounds, method)
    records = charts.histogram_records(design, 0, n_bins, unit_cube=unit_cube)
    assert len(records) == n_bins
    assert [r["count"] for r in records] == [8 // n_bins] * n_bins
    # Each bar holds the points between the shown real edges.
    real = charts.histogram_records(design, 0, n_bins)
    assert [r["start"] for r in real[1:]] == [r["end"] for r in real[:-1]]
    _assert_bars_hold_the_points_between_their_edges(
        real, design.points[:, 0], bounds[1]
    )
    assert real[0]["start"] == bounds[0] and real[-1]["end"] == bounds[1]
    assert [r["count"] for r in records] == [r["count"] for r in real]
    if unit_cube:
        assert [r["start"] for r in records] == [b / n_bins for b in range(n_bins)]


def test_linear_histogram_regression_of_the_unscrambled_sobol_edge_point() -> None:
    design = _design((-3.3, 7.9), "sobol")
    # Before the fix, the point at unit coordinate 0.75 (normalized back to
    # 0.7499999999999999) fell into the third bin: [2, 2, 3, 1].
    assert [r["count"] for r in charts.histogram_records(design, 0, 4)] == [2] * 4
    # The point lies exactly on the shown edge of the fourth bar.
    bars = charts.histogram_records(design, 0, 4)
    assert float(bars[3]["start"]) in design.points[:, 0].tolist()
    # Bounds [0.1, 0.7] with 8 bins left two strata empty.
    narrow = _design((0.1, 0.7), "sobol")
    assert [r["count"] for r in charts.histogram_records(narrow, 0, 8)] == [1] * 8


@pytest.mark.parametrize("unit_cube", [False, True])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bounds", NON_ROUND_BOUNDS)
def test_linear_strata_table_counts_points_on_edges_in_the_stratum_above(
    bounds: tuple[float, float], method: str, unit_cube: bool
) -> None:
    table = charts.strata_table(_design(bounds, method), [0], unit_cube=unit_cube)
    assert (table["one point"], table["empty"], table["several points"]) == (
        [8],
        [0],
        [0],
    )


def test_linear_strata_table_counts_roles_on_edges() -> None:
    design = _design((-3.3, 7.9), "sobol")
    roles = ["existing"] * 4 + ["new"] * 4
    table = charts.strata_table(design, [0], roles=roles)
    assert table["one point"] == [8]
    assert table["with existing"] == [4] and table["with new"] == [4]


@pytest.mark.parametrize("unit_cube", [False, True])
@pytest.mark.parametrize("bounds", NON_ROUND_BOUNDS)
def test_linear_comparison_histograms_count_edges_in_the_bin_above(
    bounds: tuple[float, float], unit_cube: bool
) -> None:
    designs = [_design(bounds, "sobol", 16), _design(bounds, "lhs", 16)]
    spec = charts.comparison_spec(designs, (0,), unit_cube=unit_cube)
    for panel, design in zip(spec["vconcat"][0]["hconcat"], designs, strict=True):
        records = panel["data"]["values"]
        n_bins = len(records)
        assert n_bins > 1
        assert [r["count"] for r in records] == [16 // n_bins] * n_bins
        if not unit_cube:
            _assert_bars_hold_the_points_between_their_edges(
                records, design.points[:, 0], bounds[1]
            )


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (-5.0, 5.0), (0.0, 10.0)])
def test_round_bounds_keep_their_edges(bounds: tuple[float, float]) -> None:
    design = _design(bounds, "sobol")
    lo, hi = bounds
    records = charts.histogram_records(design, 0, 4)
    assert [r["start"] for r in records] == [lo + (hi - lo) * b / 4 for b in range(4)]
    assert records[-1]["end"] == hi
    assert [r["count"] for r in records] == [2] * 4


def test_integer_levels_on_edges_fall_into_the_bin_above() -> None:
    # Regression: level -5 of [-20, 2] in 22 bins normalized to just below
    # 15 / 22 and fell into bin 14, leaving bin 15 empty.
    space = api.Space.from_parameters((api.Integer("i", -20, 2),))
    points = np.arange(-20, 3, dtype=np.float64).reshape(-1, 1)
    design = api.Design(points, space, "sobol", api.SobolConfig(), 0, VERSIONS)
    records = charts.histogram_records(design, 0, 22)
    assert [r["count"] for r in records] == [1] * 21 + [2]
    assert [r["start"] for r in records] == list(range(-20, 2))
    _assert_bars_hold_the_points_between_their_edges(records, points[:, 0], 2.0)
    # The real edges are exact: -6, not -6.000000000000001.
    nine = charts.histogram_records(
        api.Design(
            points[13:],
            api.Space.from_parameters((api.Integer("i", -7, 2),)),
            "sobol",
            api.SobolConfig(),
            0,
            VERSIONS,
        ),
        0,
        9,
    )
    assert [r["start"] for r in nine] == list(range(-7, 2))
    assert [r["count"] for r in nine] == [1] * 8 + [2]


def test_integer_levels_sit_in_their_own_unit_cube_bin() -> None:
    # Level j of 11 sits at the center (2j + 1) / 22 of the unit cube, so in
    # 22 bins it falls into bin 2j + 1; level 14 (center 15 / 22) used to
    # fall into bin 14.
    space = api.Space.from_parameters((api.Integer("i", 7, 17),))
    points = np.arange(7, 18, dtype=np.float64).reshape(-1, 1)
    design = api.Design(points, space, "sobol", api.SobolConfig(), 0, VERSIONS)
    records = charts.histogram_records(design, 0, 22, unit_cube=True)
    assert [r["start"] for r in records] == [(2 * j + 1) / 22 for j in range(11)]
    assert [r["count"] for r in records] == [1] * 11
    table = charts.strata_table(design, [0], unit_cube=True)
    assert (table["one point"], table["empty"]) == ([11], [0])


def test_discrete_levels_on_shown_edges_fall_into_the_bin_above() -> None:
    levels = (-7.8, -3.6, 3.0, 3.6, 7.5)
    space = api.Space.from_parameters((api.Discrete("d", levels),))
    points = np.asarray(levels).reshape(-1, 1)
    design = api.Design(points, space, "sobol", api.SobolConfig(), 0, VERSIONS)
    records = charts.histogram_records(design, 0, 17)
    _assert_bars_hold_the_points_between_their_edges(records, points[:, 0], 7.5)
    # The level 3.0 lies on the shown edge 3.0 (the exact division of the
    # binary bounds lies a hair above it) and falls into the bar above it.
    assert [(r["start"], r["count"]) for r in records] == [
        (-7.8, 1),
        (-4.2, 1),
        (3.0, 2),
        (6.6, 1),
    ]


def test_discrete_edges_of_large_finite_bounds_do_not_overflow() -> None:
    levels = (0.0, 1e308 / 2, 1e308)
    space = api.Space.from_parameters((api.Discrete("d", levels),))
    points = np.asarray(levels).reshape(-1, 1)
    design = api.Design(points, space, "sobol", api.SobolConfig(), 0, VERSIONS)
    records = charts.histogram_records(design, 0, 2)
    assert [(r["start"], r["end"], r["count"]) for r in records] == [
        (0.0, 1e308 / 2, 1),
        (1e308 / 2, 1e308, 2),
    ]
