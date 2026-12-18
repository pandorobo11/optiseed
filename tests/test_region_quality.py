"""Independent region and numeric-projection checks for evaluation."""

from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from optiseed import api
from optiseed.core._mixed import Points
from optiseed.metrics import covering

BOX = api.Space(np.array([[0, 1], [0, 1]], dtype=float))
GRID = api.Space.from_parameters(
    (api.Discrete("step", (0, 1, 10)), api.Boolean("flag"))
)


def test_triangle_and_forwarding() -> None:
    triangle = api.parse_constraint("x0 + x1 <= 1", BOX)
    report = api.evaluate_points([[0, 0]], space=BOX, constraint=triangle)
    assert report.covering_radius == 1.0
    assert report.n_infeasible == 0
    assert report.region_fraction == pytest.approx(0.5, abs=0.001)
    assert report.centered_discrepancy is None
    design = api.sample(12, BOX, "sobol", seed=2)
    assert api.evaluate(design, constraint=triangle) == api.evaluate_points(
        design.points, space=BOX, constraint=triangle.text
    )
    refs = [[0, 0], [0, 1]]
    assert api.evaluate(design, reference_points=refs) == api.evaluate_points(
        design.points, space=BOX, reference_points=refs
    )


@pytest.mark.parametrize("d", [2, 10, 11])
def test_stream_matches_brute_force(d: int) -> None:
    space = api.Space(np.array([[10, 14]] * d, dtype=float))
    points = np.random.default_rng(2).uniform(10, 14, (7, d))
    unit = space.to_unit_cube(points)

    def predicate(rows: Points) -> npt.NDArray[np.bool_]:
        assert not rows.flags.writeable and len(rows) <= 1024
        assert np.all((10 <= rows) & (rows <= 14))
        return np.asarray((rows[:, 0] > 11) & (rows[:, 0] < 12))

    result = api.evaluate_points(points, space=space, constraint=predicate)
    assert points.flags.writeable
    assert result == api.evaluate_points(points, space=space, constraint=predicate)
    stream = qmc.Sobol(d, rng=covering._probe_generator()).random_base2(16)
    probes = stream[(stream[:, 0] > 0.25) & (stream[:, 0] < 0.5)]
    assert len(probes) == covering.PROBE_COUNT
    expected = cdist(probes, unit).min(axis=1).max()
    default = api.evaluate_points(points, space=space)
    assert result == replace(
        default,
        centered_discrepancy=None,
        covering_radius=result.covering_radius,
        n_infeasible=int(np.count_nonzero((points[:, 0] <= 11) | (points[:, 0] >= 12))),
        region_fraction=0.25,
    )
    assert result.covering_radius == pytest.approx(expected, rel=1e-14)
    refs = stream[:2305]
    reference = api.evaluate_points(
        points, space=space, reference_points=space.from_unit_cube(refs)
    )
    assert reference.covering_radius == pytest.approx(
        cdist(refs, unit).min(axis=1).max(), rel=1e-14
    )
    assert reference == replace(
        default, centered_discrepancy=None, covering_radius=reference.covering_radius
    )


def test_finite_mixed_and_numeric_distance() -> None:
    rows = [[0, 0], [1, 1]]
    default = api.evaluate_points(rows, space=GRID)
    assert default.numeric_min_distance == 0.1
    assert default.n_infeasible is default.region_fraction is None
    constrained = api.evaluate_points(rows, space=GRID, constraint="step <= 1")
    assert constrained == replace(
        default, covering_radius=0.1, n_infeasible=0, region_fraction=4 / 6
    )
    refs = [[1, 0], [10, 1]]
    reference = api.evaluate_points(rows, space=GRID, reference_points=refs)
    assert reference == replace(default, covering_radius=0.9)
    overlap = api.evaluate_points([[1, 0], [1, 1]], space=GRID)
    assert overlap.min_distance == 1
    assert overlap.numeric_min_distance == 0
    assert api.evaluate_points([[1, 0]], space=GRID).numeric_min_distance is None
    for parameter in (api.Boolean("b"), api.Integer("i", 0, 1)):
        space = api.Space.from_parameters((parameter,))
        assert api.evaluate_points([[0], [1]], space=space).numeric_min_distance is None


def test_mixed_stream_and_codes() -> None:
    space = api.Space.from_parameters(
        (
            api.Continuous("x", 0, 10),
            api.Integer("i", 1, 5),
            api.Categorical("color", ("red", "blue", "green")),
        )
    )

    def green(rows: Points) -> npt.NDArray[np.bool_]:
        assert not rows.flags.writeable
        return np.asarray(rows[:, 2] == 2)

    rows = [[0, 1, 2], [3, 3, 0]]
    result = api.evaluate_points(rows, space=space, constraint=green)
    assert result.n_infeasible == 1
    assert result.region_fraction == pytest.approx(1 / 3, abs=0.001)
    assert result.numeric_min_distance == pytest.approx(np.hypot(0.3, 0.5))
    assert 1 < result.covering_radius <= np.sqrt(1 + 0.7**2 + 0.5**2)
    assert api.evaluate_points(
        rows, space=space, reference_points=[[0, 1, 0]]
    ).covering_radius == pytest.approx(np.hypot(0.3, 0.5))


def test_budget_and_corners(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(covering, "MAX_TESTED_PROBES", 2048)
    report = api.evaluate_points([[1, 1]], space=BOX, constraint="x0 < 0.125")
    assert report.region_fraction == 0.125
    assert report.n_infeasible == 1
    assert report.covering_radius == np.sqrt(2)
    corner = api.evaluate_points([[0, 0]], space=BOX, constraint="x0 + x1 >= 2")
    assert corner.region_fraction == 0 and corner.covering_radius == np.sqrt(2)
    with pytest.raises(ValueError, match=r"feasible probe.*reference_points"):
        api.evaluate_points([[0, 0]], space=BOX, constraint="x0 > 1")


@pytest.mark.parametrize(
    "bad",
    [
        1,
        lambda x: True,
        lambda x: x[:, 0],
        lambda x: x > 0,
        lambda x: np.ma.array(x[:, 0] > 0),
        api.parse_constraint("x0 < 1", api.Space(np.array([[0, 1]], dtype=float))),
    ],
)
def test_invalid_constraint(bad: Any) -> None:
    with pytest.raises(ValueError, match="expected"):
        api.evaluate_points([[0, 0]], space=BOX, constraint=bad)


def test_invalid_region() -> None:
    with pytest.raises(ValueError, match="got both"):
        api.evaluate_points(
            [[0, 0]], space=BOX, constraint="x0 > 0", reference_points=[[0, 0]]
        )
    for refs in ([], [[0]], [[2, 0]], [[1, 0.5]], [[np.nan, 0]]):
        with pytest.raises(ValueError, match="expected"):
            api.evaluate_points([[0, 0]], space=GRID, reference_points=refs)


def test_all_used_probes_and_final_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(covering, "SOBOL_MAX_DIM", 1)
    monkeypatch.setattr(covering, "PROBE_COUNT", 1100)
    predicate = api.parse_constraint("x0 + x1 <= 1", BOX)
    counter = covering._ProbeFilter(BOX, predicate)
    used = np.vstack(list(counter.filter(covering._stream(2, 4096))))
    assert predicate(used).all()
    stream = covering._probe_generator().random((3072, 2))
    passed = stream[predicate(stream)]
    assert counter.tested == len(stream)
    assert counter.accepted == len(passed) > 1100
    np.testing.assert_array_equal(used[:-3], passed[:1100])
    np.testing.assert_array_equal(used[-3:], [[0, 0], [1, 0], [0, 1]])


def test_constrained_radius_uses_tested_values_for_large_offsets() -> None:
    # Mapping unit probes to these original values rounds; the radius must be
    # measured where the predicate accepted the probes, so it cannot exceed the
    # exact radius 0.5 of the feasible half of the range.
    space = api.Space(np.array([[1700000000.0, 1700000000.000010]]))
    report = api.evaluate_points(
        [[1700000000]], space=space, constraint="x0 <= 1700000000.000005"
    )
    assert report.covering_radius <= 0.5
    assert report.covering_radius > 0.45


def test_inclusive_region_matches_exact_float_comparisons() -> None:
    space = api.Space(np.array([[1700000000.0, 1700000000.000010]]))
    cutoff = "x0 <= 1700000000.000005"
    points = np.linspace(space.bounds[0, 0], space.bounds[0, 1], 43)[:, None]
    for text, count, fraction in [
        (cutoff, 22, 0.51190185546875),
        (f"not ({cutoff})", 21, 0.4881036931818182),
    ]:
        expr = api.parse_constraint(text, space)
        assert expr(points).sum() == count
        report = api.evaluate_points(points[:1], space=space, constraint=expr)
        assert report.region_fraction == pytest.approx(fraction)

    log = api.Space.from_parameters((api.Continuous("x0", 1e-9, 1e9, scale="log"),))
    expr = api.parse_constraint("x0<=1e-8", log)
    assert not expr([[1e-5]]).item()
    report = api.evaluate_points([[1e-9]], space=log, constraint=expr)
    assert report.region_fraction == pytest.approx(0.055552551903114186)
