"""Affine equality bands in the predicate, LP, walk and coverage APIs."""

import numpy as np
import pytest
from scipy.stats import kstest

from optiseed import api

SEEDS = (0, 1, 2, 3, 42, 1729)
UNIT = api.Space(np.array([[0, 1]] * 2))


def test_widths_and_strict_filter() -> None:
    expr = api.parse_constraint("2*x0-x0==x1\nx1>=0.5", UNIT)
    for (a, b), width in [(expr._linear_rows(), 3e-6), (expr._walk_rows(), 3e-9)]:
        np.testing.assert_array_equal(a, [[1, -1], [-1, 1], [0, -1]])
        np.testing.assert_allclose(b, [width, width, -0.5], rtol=1e-15)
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


def test_wide_integer_equality_is_exact() -> None:
    space = api.Space.from_parameters(
        (api.Integer("n1", 0, 2_000_000), api.Integer("n2", 0, 2_000_000))
    )
    expr = api.parse_constraint("n1+n2==1000000", space)
    points = [[500000, 500000], [500000, 500001], [500000, 499999]]
    assert expr(points).tolist() == [True, False, False]
