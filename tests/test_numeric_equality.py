"""Affine equality bands in the predicate, LP, walk and coverage APIs."""

from typing import Any

import numpy as np
import pytest
from scipy.stats import kstest

from optiseed import api

SEEDS = (0, 1, 2, 3, 42, 1729)
UNIT = api.Space(np.array([[0, 1]] * 2))


def test_widths_and_strict_filter() -> None:
    expr = api.parse_constraint("2*x0-x0==x1\nx1>=0.5", UNIT)
    a, b = expr._linear_rows()
    np.testing.assert_array_equal(a, [[1, -1], [-1, 1], [0, -1]])
    np.testing.assert_allclose(b, [3e-6, 3e-6, -0.5], rtol=1e-15)
    a, b = expr._walk_rows()
    np.testing.assert_array_equal(a, [[0, -1]])
    np.testing.assert_array_equal(b, [-0.5])
    for wide, width in [(False, 3e-9), (True, 3e-6)]:
        a, b = expr._walk_bands(wide)
        np.testing.assert_array_equal(a, [[1, -1], [-1, 1]])
        np.testing.assert_allclose(b, [width, width], rtol=1e-15)
    assert expr(
        [[0.5000029, 0.5], [0.5000031, 0.5], [0.5, np.nextafter(0.5, 0)]]
    ).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "text",
    [
        "x0==x1==1",
        "0<x0==1",
        "x0==1 and x1<1",
        "x0<1 or x1==1",
        "not x0==1",
        "x0*x1==1",
        "x0==abs(x1)",
        "1==1",
    ],
)
def test_invalid_equality(text: str) -> None:
    with pytest.raises(ValueError, match=r"line 2, column .*own line.*band"):
        api.parse_constraint("x0>0\n" + text, UNIT)


def test_unsupported_sampling_and_probes() -> None:
    log = api.Space.from_parameters((api.Continuous("a", 1, 10, scale="log"),))
    mixed = api.Space.from_parameters(
        (api.Continuous("a", 0, 1), api.Integer("n", 0, 2))
    )
    for space, config in [
        (log, api.FeasibleConfig()),
        (mixed, api.FeasibleConfig(sampler="hit-and-run")),
        (UNIT, api.FeasibleConfig(sampler="rejection")),
    ]:
        with pytest.raises(
            ValueError,
            match=r"linear-scale Continuous.*hit-and-run.*equality of continuous",
        ):
            api.feasible_candidates(space, "x[0]==1", 1, config=config)
    expr = api.parse_constraint("x0+x1==1", UNIT)
    with pytest.raises(ValueError, match=r"equality of continuous.*reference_points"):
        api.evaluate_points([[0, 1]], space=UNIT, constraint=expr)
    with pytest.raises(ValueError, match=r"equality of continuous.*reference_points"):
        api.evaluate(api.sample(4, UNIT, "lhs", seed=42), constraint=expr.text)
    with pytest.raises(ValueError, match=r"callable"):
        api.feasible_candidates(
            UNIT, lambda x: expr(x), 1, config=api.FeasibleConfig(sampler="hit-and-run")
        )


@pytest.mark.parametrize("mixed", [False, True])
def test_finite_equality(mixed: bool) -> None:
    params = (api.Integer("n", 1, 4), api.Discrete("d", (1.0, 2.0, 3.0, 4.0)))
    space = api.Space.from_parameters(
        (*params, api.Continuous("z", 0, 1)) if mixed else params
    )
    expr = api.parse_constraint("n+d==5", space)
    pool = api.feasible_candidates(space, expr, 4, seed=42)
    assert pool.sampler == "rejection"
    assert (pool.points[:, :2].sum(axis=1) == 5).all()
    report = api.evaluate_points(pool.points, space=space, constraint=expr)
    assert report.n_infeasible == 0 and report.region_fraction == pytest.approx(
        0.25, abs=0.01
    )


def test_contradiction() -> None:
    with pytest.raises(ValueError, match=r"no solution|infeasible"):
        api.feasible_candidates(UNIT, "x0==0.2\nx0==0.8", 1, seed=42)


@pytest.mark.parametrize(
    ("d", "total", "extra"),
    [
        (3, 1, ""),
        (8, 1, ""),
        (3, 100, ""),
        (8, 100, ""),
        (3, 1, "x0<=0.001"),
        (3, 1, "x2>=1-x0-x1"),
    ],
)
def test_simplex(d: int, total: int, extra: str) -> None:
    space = api.Space(np.array([[0, total]] * d))
    expr = api.parse_constraint("+".join(space.names) + f"=={total}\n{extra}", space)
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 1024, seed=seed)
        assert pool.sampler == "hit-and-run"
        assert pool.n_accepted == pool.n_evaluated == 1024
        assert expr(pool.points).all()
        points = pool.points / total
        assert np.max(np.abs(points.sum(axis=1) - 1)) <= 1e-9 + 2e-15
        if extra == "x0<=0.001":
            # Conditional on x0, x1/(1-x0) is uniform. Apply the truncated
            # Beta(1,2) CDF to x0 to obtain a second uniform variate.
            x, y, _ = points.T
            points = np.column_stack((x * (2 - x) / 0.001999, y / (1 - x)))
            shape = 1
        else:
            shape = d - 1
        for col in points.T:
            assert abs(col.mean() - 1 / (shape + 1)) < 0.055
            assert kstest(col, "beta", args=(1, shape)).statistic < 0.1


@pytest.mark.parametrize(
    ("text", "space", "axis", "extent"),
    [
        ("x0==0.1", api.Space(np.array([[-100000, 100000]])), 0, None),
        ("x0+x1==1\nx0+x1>=1", UNIT, 0, 1.0),
        ("x0+x1==0.9\nx0+x1>=0.9", UNIT, 0, 0.9),
        ("x0+x1==1\nx0==x1\nx0>=0.5", UNIT, 0, None),
        ("x0+x1==1\nx0==0.8\nx1>=0.2", UNIT, 0, None),
        (
            "x0+x1==1\nx0==0.8\nx1>=0.2 and x2*x2<=0.9",
            api.Space(np.array([[0, 1]] * 3)),
            2,
            0.9**0.5,
        ),
        (
            "x0+x1==1\nx0==0.99999\nx1>=0.00001",
            api.Space(np.array([[0, 1], [0, 0.001]])),
            0,
            None,
        ),
        (
            "x0+x1==1\nx0==0.99999\nabs(x1-0.000011)<=0.000001",
            api.Space(np.array([[0, 1], [0, 0.001]])),
            0,
            None,
        ),
        ("0.3*x0+x1==0.1*x0+0.2*x0+0.25", UNIT, 0, 1.0),
        ("0.1*x0+0.2*x0==0.3*x0", UNIT, 0, 1.0),
        ("x0+0.1+0.2==x0+0.3", UNIT, 0, 1.0),
        ("x0==1-(0.999+x1)", api.Space(np.array([[0, 0.001]] * 2)), 0, 0.001),
        (
            "x1+x2==1\n1700000000.000004<=x0<=1700000000.000006 and x1*x1<=0.9",
            api.Space(np.array([[1700000000, 1700000000.00001], [0, 1], [0, 1]])),
            1,
            0.9**0.5,
        ),
    ],
)
def test_walk(text: str, space: api.Space, axis: int, extent: float | None) -> None:
    expr = api.parse_constraint(text, space)
    # Check the original arithmetic independently of affine reduction.
    bands = []
    for line in text.splitlines():
        if "==" in line:
            left, right = line.split("==")
            width = 1e-9 * float(np.ptp(space.bounds, axis=1).max())
            if text.startswith("0.1*x0"):
                width *= 0.6
            if text.startswith("x0+0.1"):
                width *= 2
            bands.append(
                f"abs(({left})-({right})) <= {width + 8 * np.finfo(float).eps}"
            )
    narrow = api.parse_constraint("\n".join(bands), space)
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space,
            expr,
            512,
            seed=seed,
            config=api.FeasibleConfig(sampler="hit-and-run"),
        )
        points = pool.points
        assert expr(points).all()
        assert pool.n_accepted >= 512 and pool.feasible_fraction > (
            0.15 if "1700000000" in text else 0.35
        )
        assert narrow(points).all()
        if extent is not None:
            x = points[:, axis] / extent
            assert abs(x.mean() - 0.5) < 0.07
            assert kstest(x, "uniform").statistic < 0.12
        if "1700000000" in text:
            assert (
                (points[:, 0] >= 1700000000.000004)
                & (points[:, 0] <= 1700000000.000006)
            ).all()


@pytest.mark.parametrize(
    ("parameter", "level"),
    [
        (api.Integer("n", 0, 2_000_000), 1_000_000),
        (api.Integer("n", 0, 1_000_000_000), 10),
        (api.Discrete("n", (1.0, 10.0, 100.0, 1e6, 1e10)), 1),
        (api.Discrete("n", (0.1, 0.2, 0.3)), "0.1+0.2"),
        (api.Discrete("n", (0.0, 0.1, 0.2)), "1000.1-1000"),
        (api.Discrete("n", (0.0, 0.1, 0.2)), "(1000.1-1000)/(1000.1-999.1)"),
        (
            api.Discrete("n", (0.45, 0.49, 0.5, 0.51, 0.55)),
            "(101325.1-101325)/(101325.2-101325)",
        ),
        (
            api.Discrete("n", (0.01, 0.0199, 0.02, 0.0201)),
            "(101325.1-101325)*(101325.2-101325)",
        ),
        (api.Discrete("n", (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3)), 0),
        (api.Discrete("n", (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3)), 1e-12),
    ],
)
def test_wide_levels_are_not_confused(parameter: Any, level: object) -> None:
    space = api.Space.from_parameters((parameter,))
    expr = api.parse_constraint(f"n=={level}", space)
    levels = (
        parameter.levels
        if isinstance(parameter, api.Discrete)
        else (int(str(level)) - 1, int(str(level)), int(str(level)) + 1)
    )
    assert expr(np.array(levels, dtype=float)[:, None]).sum() == 1


@pytest.mark.parametrize(
    ("bounds", "text"),
    [
        ([[1.7e9, 1.7e9 + 60], [0, 60]], "x0+x1==1700000060"),
        ([[1.7e9, 1.7e9 + 60], [1.7e9, 1.7e9 + 60]], "x1-x0==30"),
        ([[1e6, 1e6 + 1], [0, 1]], "x0+x1==1000001"),
    ],
)
def test_large_offsets_keep_the_band(bounds: list[list[float]], text: str) -> None:
    space = api.Space(np.array(bounds))
    expr = api.parse_constraint(text, space)
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 2048, seed=seed)
        assert pool.feasible_fraction == 1
        assert expr(pool.points).all()
        x = space.to_unit_cube(pool.points)[:, 0]
        x /= 0.5 if "30" in text else 1
        assert kstest(x, "uniform").statistic < 0.06


def test_rounded_values() -> None:
    space = api.Space(np.array([[0, 1]] * 3))
    text = "x0+x1+x2==1\nx0=={0}\nx1=={0}\nx2=={0}"
    # Only the predicate's whole tolerance contains a solution.
    expr = api.parse_constraint(text.format("0.333333"), space)
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 64, seed=seed)
        assert expr(pool.points).all()
    with pytest.raises(ValueError, match=r"no solution.*bands such as"):
        api.feasible_candidates(space, text.format("0.333"), 1, seed=0)


@pytest.mark.parametrize("budget", [1, 100, 4096])
@pytest.mark.parametrize("side", ["x0+x1", "max(x0+x1, 0)"])
def test_wide_band_when_roundoff_hides_the_narrow_one(side: str, budget: int) -> None:
    # The second line's limit is 1e-7 below the first line's exact value. The
    # walk sees that for a linear side only; otherwise it has to try first.
    text = (
        "x0+x1==(1700000000123-1700000000000)/1000\n"
        f"{side}<=1700000000123/1000-1700000000000/1000"
    )
    expr = api.parse_constraint(text, UNIT)
    assert expr([[0.06, 0.0629999]]).all()
    config = api.FeasibleConfig(budget)
    if budget == 1 and side != "x0+x1":
        with pytest.raises(ValueError, match="got 0 from 1 candidates"):
            api.feasible_candidates(UNIT, expr, 1, seed=0, config=config)
        return
    target = max(1, budget // 16)
    for seed in SEEDS:
        pool = api.feasible_candidates(UNIT, expr, target, seed=seed, config=config)
        assert pool.n_evaluated <= budget
        assert expr(pool.points).all()
        if target >= 256:
            x = pool.points[:, 0] / 0.123
            assert kstest(x, "uniform").statistic < 0.15


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_narrowing_keeps_points_next_to_a_folded_constant(scale: Any) -> None:
    space = api.Space.from_parameters(
        (api.Integer("n", 0, 2), api.Continuous("z", 0.999, 1.001, scale=scale))
    )
    text = "n==(1700000000.001-1700000000)*1000\nz<=n\nabs(z-1)<0.00005"
    expr = api.parse_constraint(text, space)
    assert expr([[1, 0.99999], [0, 0.99999]]).tolist() == [True, False]
    pool = api.feasible_candidates(space, expr, 4, seed=0)
    assert expr(pool.points).all()


def test_extreme_constants() -> None:
    space = api.Space.from_parameters((api.Discrete("d", (0.0, 0.1, 0.2)),))
    for text in ("d/1e160==1e-161", "d/1e-170==1e169"):
        expr = api.parse_constraint(text, space)
        assert expr([[0.0], [0.1], [0.2]]).tolist() == [False, True, False]
    for text in ("d/(0.1+0.2-0.3)==1", "d/1e200/1e200==1"):
        with pytest.raises(ValueError, match="own line"):
            api.parse_constraint(text, space)


def test_constant_factors_do_not_distort_the_band() -> None:
    space = api.Space(np.array([[0, 1e9], [0, 1]]), ("rate", "phase"))
    text = "(1700000000.001-1700000000-0.001)*rate + phase == 0.5"
    expr = api.parse_constraint(text, space)
    assert expr([[1e6, 0.5000009], [1e6, 0.5000011]]).tolist() == [True, False]
    pool = api.feasible_candidates(space, expr, 64, seed=42)
    assert np.abs(pool.points[:, 1] - 0.5).max() < 2e-9

    factor = "((1700000000+0.001)-(1700000000+0.0009999))"
    unit = api.Space(np.array([[0, 1]]), ("d",))
    pool = api.feasible_candidates(unit, f"d*{factor}==5e-8", 64, seed=42)
    assert np.abs(pool.points - 0.5).max() < 2e-9
    levels = api.Space.from_parameters((api.Discrete("d", (0.0, 0.5, 1.0)),))
    expr = api.parse_constraint(f"d/{factor}==5000000", levels)
    assert expr([[0.0], [0.5], [1.0]]).tolist() == [False, True, False]


def test_nonfinite_values_never_satisfy_an_equality() -> None:
    levels = api.Space.from_parameters((api.Discrete("d", (0.0, 0.5, 1.0)),))
    for space in (levels, api.Space(np.array([[0, 1]]), ("d",))):
        expr = api.parse_constraint("d==0.5", space)
        assert not expr([[np.nan], [np.inf], [-np.inf]]).any()


@pytest.mark.parametrize(
    "text",
    [
        "start==1700000000123",
        "(start-1700000000123)/1000==0",
        "start/1000==1700000000.123",
        "start*0.001-1700000000.123==0",
        "(start-1700000000123)/1000+free==0.25\nfree==0.25",
        "start/1000+free==1700000060.123\nstart==1700000060123\nfree<=0",
    ],
)
def test_unit_conversions_agree(text: str) -> None:
    space = api.Space(
        np.array([[1700000000123, 1700000060123], [0, 1]]), ("start", "free")
    )
    expr = api.parse_constraint(text, space)
    target = 1700000060123 if "060123" in text else 1700000000123
    if text.endswith("free<=0"):
        # A pinned corner of the box has no interior within the band.
        assert expr([[target, 0]]).all()
        return
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 256, seed=seed)
        assert pool.feasible_fraction == 1
        assert np.abs(pool.points[:, 0] - target).max() < 0.07


def test_zero_coefficients_and_huge_literals() -> None:
    for text in ("0*x0==0", "(0.1+0.2-0.3)*x0==0", "x0-x0==0"):
        assert api.parse_constraint(text, UNIT)([[0.3, 0.7]]).all()
    assert not api.parse_constraint("0*x0==1", UNIT)([[0.3, 0.7]]).any()
    with pytest.raises(ValueError, match=r"line 2, column 8: .*finite"):
        api.parse_constraint("x0>0\n   x0==1e309", UNIT)


@pytest.mark.parametrize(
    ("bounds", "text"),
    [
        ([1700000000.123, 1700000060.123], "start==1700000000.123"),
        ([1700000000.123, 1700000060.123], "start==1700000060.123"),
        (
            [1700000000123, 1700000060123],
            "(start-1700000000123)/1000+duration==60\n"
            "(start-1700000000123)/1000+duration<=60",
        ),
        (
            [1700000000123, 1700000060123],
            "start/1000+duration==1700000060.123\n"
            "60 >= duration+(start-1700000000123)*0.001 > 59",
        ),
        (
            [1700000000123, 1700000060123],
            "0.001*start==1700000030.123\n0.001*start<=1700000030.123",
        ),
    ],
)
def test_bounds_and_conversions_of_large_offsets(
    bounds: list[float], text: str
) -> None:
    space = api.Space(np.array([bounds, [0, 60]]), ("start", "duration"))
    expr = api.parse_constraint(text, space)
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 1024, seed=seed)
        assert expr(pool.points).all()
        assert pool.feasible_fraction > 0.4
        assert kstest(pool.points[:, 1] / 60, "uniform").statistic < 0.08


def test_inequality_without_exact_reduction_is_still_enforced() -> None:
    # The divisor is zero as written but not in floating point.
    text = "x0+x1==1\nx0/(0.1+0.2-0.3)<=1e16"
    expr = api.parse_constraint(text, UNIT)
    pool = api.feasible_candidates(UNIT, expr, 64, seed=0)
    assert expr(pool.points).all()
    assert pool.points[:, 0].max() <= 0.5552


def test_wide_walk_allows_for_roundoff_of_inequalities() -> None:
    space = api.Space(np.array([[0, 0.08]] * 2))
    text = "x0+x1==0.123\nx0+x1+1700000000<=1700000000.123"
    expr = api.parse_constraint(text, space)
    assert expr([[0.0615, 0.0615]]).all()
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 1024, seed=seed)
        assert expr(pool.points).all()
        x = (pool.points[:, 0] - 0.043) / 0.037
        assert kstest(x, "uniform").statistic < 0.08


@pytest.mark.parametrize("budget", [2, 63, 64, 65, 128, 129, 4096])
def test_trials_leave_half_of_the_budget(
    monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    from optiseed.strategies import _hit_and_run

    walks: list[tuple[int, bool]] = []
    walk = _hit_and_run._walk

    def record(expr: Any, rng: Any, budget: int, wide: bool = False) -> Any:
        walks.append((budget, wide))
        return walk(expr, rng, budget, wide)

    monkeypatch.setattr(_hit_and_run, "_walk", record)
    expr = api.parse_constraint(
        "x0+x1==(1700000000123-1700000000000)/1000\n"
        "max(x0+x1, 0)<=1700000000123/1000-1700000000000/1000",
        UNIT,
    )
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches = list(_hit_and_run._batches(expr, rng, budget))
        assert sum(map(len, batches)) == budget
        assert budget < 63 or expr(np.concatenate(batches)).any()
    trial = min(1024, (budget + 1) // 2)
    assert walks == [(budget, False), (budget - trial, True)] * len(SEEDS)


@pytest.mark.parametrize("width", [100, 1000, 60000])
@pytest.mark.parametrize(
    "text",
    [
        "start/1000==1700000000.123",
        "0.001*start==1700000000.123",
        "(start-1700000000123)/1000==0",
        "start==1700000000123",
        "start/1000+free==1700000000.123\nfree==0",
    ],
)
def test_short_ranges_at_large_offsets(text: str, width: int) -> None:
    target = 1700000000123
    space = api.Space(
        np.array([[target - width / 2, target + width / 2], [0, 1]]),
        ("start", "free"),
    )
    expr = api.parse_constraint(text, space)
    # 1e-6 of the range, in milliseconds. A wider free column scales it up.
    tolerance = 1e-6 * max(width, 1000 if "free" in text else 0)
    points = [[target + k * tolerance, 0] for k in (-3, -0.5, 0, 0.5, 3)]
    assert expr(points).tolist() == [False, True, True, True, False]
    for seed in SEEDS:
        pool = api.feasible_candidates(space, expr, 64, seed=seed)
        assert expr(pool.points).all()
        assert np.abs(pool.points[:, 0] - target).max() <= 2.1 * tolerance
