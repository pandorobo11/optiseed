"""Affine slices, random chords, and automatic sampler selection."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import kstest

from optiseed import api

UNIT = api.Space(np.array([[0, 1], [0, 1]]))
SEEDS = (0, 1, 2, 3, 42, 1729)
WALK = api.FeasibleConfig(sampler="hit-and-run")


def test_equality_rows_and_tolerance() -> None:
    expr = api.parse_constraint("2*x0 - 1 == x1/2\nx0 < 1", UNIT)
    a, b = expr._equality_rows()
    np.testing.assert_array_equal(a, [[2, -0.5]])
    np.testing.assert_array_equal(b, [1])
    assert len(expr._linear_rows()[1]) == 1
    assert expr([[0.5, 1e-15], [0.5, 1e-10]]).tolist() == [True, False]
    same = api.parse_constraint("x0 == x1", UNIT)
    assert same([[1e8, 1e8 + 1e-8], [1e8, 1e8 + 1e-3], [np.inf, np.inf]]).tolist() == [
        True,
        False,
        False,
    ]


@pytest.mark.parametrize(
    "source",
    [
        "abs(x0) == 1",
        "x0**2 == x1",
        "x0*x1 == 1",
        "not x0 == 1",
        "x0 == 1 or x1 < 0",
        "x0 == 1 and x1 < 0",
        "1e-250 * (1e-250*x0) == 0",
    ],
)
def test_invalid_equality(source: str) -> None:
    with pytest.raises(ValueError, match=r"affine numeric equality.*tol"):
        api.parse_constraint(source, UNIT)


@pytest.mark.parametrize("d", [2, 3])
def test_beta_marginals(d: int) -> None:
    space = api.Space(np.array([[0, 1]] * d))
    text = "x0+x1 <= 1" if d == 2 else "x0+x1+x2 == 1"
    config = WALK if d == 2 else api.FeasibleConfig()
    pool = api.feasible_candidates(space, text, 4096, seed=42, config=config)
    assert pool.sampler == "hit-and-run"
    assert pool.n_accepted == pool.n_evaluated == 4096
    assert api.parse_constraint(text, space)(pool.points).all()
    if d == 3:
        np.testing.assert_allclose(pool.points.sum(axis=1), 1, atol=1e-12, rtol=0)
    for x in pool.points.T:
        assert abs(x.mean() - 1 / 3) < 0.02
        assert kstest(x, "beta", args=(1, 2)).statistic < 0.045
    replay = api.feasible_candidates(space, text, 4096, seed=42, config=WALK)
    np.testing.assert_array_equal(pool.points, replay.points)


def test_narrow_simplex_prefix_and_counts() -> None:
    space = api.Space(np.array([[0, 1]] * 8))
    expr = api.parse_constraint("+".join(space.names) + " <= 0.05", space)
    rejection = api.FeasibleConfig(sampler="rejection")
    with pytest.raises(ValueError, match="got 20 from 1048576"):
        api.feasible_candidates(space, expr, 256, seed=42, config=rejection)
    prefix = api.feasible_candidates(space, expr, 20, seed=42, config=rejection)
    pool = api.feasible_candidates(space, expr, 256, seed=42)
    assert pool.sampler == "both"
    assert pool.n_evaluated == 2**20 + 256
    assert pool.n_accepted == 276
    assert pool.feasible_fraction == 276 / (2**20 + 256)
    np.testing.assert_array_equal(pool.points[:20], prefix.points)
    assert expr(pool.points).all()


def test_auto_rejection_regression() -> None:
    text = "x0 + x1 <= 0.4"
    pool = api.feasible_candidates(UNIT, text, 3, seed=42)
    explicit = api.feasible_candidates(
        UNIT, text, 3, seed=42, config=api.FeasibleConfig(sampler="rejection")
    )
    assert pool.sampler == explicit.sampler == "rejection"
    assert pool.n_accepted == explicit.n_accepted == 511
    np.testing.assert_array_equal(pool.points, explicit.points)
    np.testing.assert_array_equal(
        pool.points,
        [
            [0.08207923900645253, 0.2650031964422185],
            [0.2665430426178811, 0.026982261542516723],
            [0.1019568185665742, 0.14051870533456912],
        ],
    )


def test_cancelling_terms_on_large_slice() -> None:
    space = api.Space(np.array([[-1e8, 1e8]] * 2))
    pool = api.feasible_candidates(space, "x0+x1 == 0", 64, seed=0)
    assert pool.feasible_fraction > 0.95
    np.testing.assert_allclose(pool.points[:, 0], -pool.points[:, 1], rtol=2e-12)
    assert np.ptp(pool.points[:, 0]) > 1e8


def test_filter_and_budget() -> None:
    space = api.Space(np.array([[-2, 4], [1, 5]]))
    expr = api.parse_constraint("x0 + x1 == 3\nx1 <= 4\nx0**2 < 1", space)
    pool = api.feasible_candidates(space, expr, 100, seed=3)
    assert expr(pool.points).all()
    assert 0 < pool.feasible_fraction < 1
    for config, count in [
        (api.FeasibleConfig(67), 134),
        (api.FeasibleConfig(67, "hit-and-run"), 67),
    ]:
        with pytest.raises(ValueError, match=f"got 0 from {count} candidates") as error:
            api.feasible_candidates(UNIT, "x0**2 < 0", 1, config=config)
        if config.sampler == "auto":
            assert "Hit-and-run accepted 0 of 67. Overall" in str(error.value)


def test_unsupported() -> None:
    mixed = api.Space.from_parameters(
        (api.Integer("n", 0, 2), api.Continuous("y", 0, 1))
    )
    assert api.feasible_candidates(mixed, "n > 0", 1).sampler == "rejection"
    with pytest.raises(ValueError, match="continuous"):
        api.feasible_candidates(mixed, "n > 0", 1, config=WALK)
    with pytest.raises(ValueError, match="continuous"):
        api.feasible_candidates(mixed, "n == y", 1)
    with pytest.raises(ValueError, match="callable"):
        api.feasible_candidates(UNIT, lambda x: x[:, 0] > 0, 1, config=WALK)
    with pytest.raises(ValueError, match="got rejection"):
        api.feasible_candidates(
            UNIT, "x0 == x1", 1, config=api.FeasibleConfig(10, "rejection")
        )
    bad: Any = "invalid"
    with pytest.raises(ValueError, match="expected sampler"):
        api.FeasibleConfig(sampler=bad)
    with pytest.raises(ValueError, match="expected sampler"):
        replace(api.feasible_candidates(UNIT, "x0>0", 1), sampler=bad)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("x0 == 1\nx0 == 0", "incompatible"),
        ("x0 == 2", "no solution"),
        ("x0 + x1 == 3", "no solution"),
        ("x0 + x1 == 1\nx0 >= 0.8\nx1 >= 0.8", "no solution"),
        ("x0 <= 0", "positive-radius"),
    ],
)
def test_no_interior(text: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        api.feasible_candidates(UNIT, text, 1, config=WALK)


def test_fixed_point() -> None:
    text = "x0 == 0.5\nx1 == 1"
    pool = api.feasible_candidates(UNIT, text, 1)
    np.testing.assert_array_equal(pool.points, [[0.5, 1]])
    assert pool.n_evaluated == 1
    with pytest.raises(ValueError, match="single point"):
        api.feasible_candidates(UNIT, text, 2)
    with pytest.raises(ValueError, match="got 0 from 1 "):
        api.feasible_candidates(UNIT, text + "\nx0**2 > 1", 1)


def test_false_infeasibility(monkeypatch: pytest.MonkeyPatch) -> None:
    def solve(*args: Any, **kwargs: Any) -> Any:
        if kwargs["options"]["presolve"]:
            return SimpleNamespace(success=False, status=2)
        return linprog(*args, **kwargs)

    monkeypatch.setattr("optiseed.strategies._hit_and_run.linprog", solve)
    pool = api.feasible_candidates(UNIT, "x0 == x1", 20, seed=0)
    np.testing.assert_allclose(pool.points[:, 0], pool.points[:, 1])


def test_midpoint_after_solver_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "optiseed.strategies._hit_and_run.linprog",
        lambda *args, **kwargs: SimpleNamespace(success=False, status=2),
    )
    pool = api.feasible_candidates(UNIT, "x0 + x1 == 1", 20, seed=0)
    np.testing.assert_allclose(pool.points.sum(axis=1), 1)


@pytest.mark.parametrize(
    ("dimension", "text", "sampler", "power"),
    [
        (3, "x0+x1+x2==1\nx0<=0.001", "auto", 2),
        (2, "0<=x0-x1<=0.001", "auto", 2),
        (2, "0<=x0-x1<=0.001", "hit-and-run", 2),
        (4, "x0<=0.001\nx0+x1+x2+x3<=1", "hit-and-run", 4),
        (2, "x0+x1<=1", "hit-and-run", 2),
        (3, "x0+x1+x2==1", "auto", 2),
        (3, "x0+x1+x2==1\nx2>=1-x0-x1", "auto", 2),
    ],
)
def test_marginals_across_seeds(
    dimension: int, text: str, sampler: Any, power: int
) -> None:
    space = api.Space(np.array([[0, 1]] * dimension))
    # The strip becomes a truncated simplex in (x0-x1, x1).
    # Subtract the translated simplex above the cut from the full one.
    width = 0.001 if "0.001" in text else 1.0
    volume = 1 - (1 - width) ** power
    mean = (1 - (1 - width) ** (power + 1)) / ((power + 1) * volume)

    def cdf(x: np.ndarray) -> np.ndarray:
        return np.asarray(
            1 - ((1 - x) ** power - np.maximum(1 - width - x, 0) ** power) / volume
        )

    for seed in SEEDS:
        pool = api.feasible_candidates(
            space, text, 16384, seed=seed, config=api.FeasibleConfig(32768, sampler)
        )
        assert pool.sampler == (
            "both" if dimension == 2 and sampler == "auto" else "hit-and-run"
        )
        if pool.sampler == "both":
            assert 0.33 < pool.feasible_fraction < 0.34
        else:
            assert pool.n_accepted == pool.n_evaluated
        x = pool.points[:, 1]
        assert abs(x.mean() - mean) < 0.015
        assert kstest(x, cdf).statistic < 0.025
        # The short coordinate has the full simplex marginal conditioned
        # on lying below the cut. Its conditional CDF should be uniform.
        short = pool.points[:, 0]
        if text == "0<=x0-x1<=0.001":
            short = short - x
        quantiles = (1 - (1 - short) ** power) / volume
        assert abs(quantiles.mean() - 0.5) < 0.015
        assert kstest(quantiles, "uniform").statistic < 0.025


@pytest.mark.parametrize(
    ("space", "text", "count"),
    [
        (api.Space(np.array([[-100000, 100000], [0, 1]])), "x0==0.1", 32),
        (UNIT, "x0+x1==1\nx0+x1>=1", 128),
        (UNIT, "x0+x1==1\nx0==x1\nx0>=0.5", 1),
        (UNIT, "x0+x1==1\nx0==0.9999\nx1>=0.0001", 1),
        (UNIT, "x0+x1==1\nx0==0.8\nx1>=0.2", 1),
        (UNIT, "x0+x1==0.3\nx0==0.1\n0.2<=x1<=0.2", 1),
        (UNIT, "x0+x1==0.4\nx0==0.3\nx1<=0.1", 1),
        (UNIT, "x0+x1==1\n2*x0+2*x1==2\nx0+x1<=1", 128),
    ],
)
def test_original_unit_reconstruction(space: api.Space, text: str, count: int) -> None:
    expr = api.parse_constraint(text, space)
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space, expr, count, seed=seed, config=api.FeasibleConfig(1024)
        )
        assert expr(pool.points).all()
        assert pool.n_accepted == pool.n_evaluated


@pytest.mark.parametrize(
    "text",
    [
        "x0+0.1+0.2==x0+0.3",
        "0.1*x0+0.2*x0==0.3*x0",
        "0.1*x0+0.2*x0>=0.3*x0",
    ],
)
def test_decimal_cancellation(text: str) -> None:
    expr = api.parse_constraint(text, UNIT)
    pool = api.feasible_candidates(UNIT, expr, 256, seed=0, config=WALK)
    assert expr(pool.points).all()
    assert np.ptp(pool.points[:, 0]) > 0.9
    assert not len(expr._walk_rows()[1])
    assert not len(expr._equality_rows()[1])


def test_cancellation_preserves_significant_terms() -> None:
    with pytest.raises(ValueError, match="incompatible"):
        api.feasible_candidates(UNIT, "0.1*x0+0.2*x0==0.3*x0+0.01", 1)
    pool = api.feasible_candidates(UNIT, "1e-16*x0+x1==x1+5e-17", 32)
    np.testing.assert_array_equal(pool.points[:, 0], 0.5)


def test_log_scale_excluded() -> None:
    space = api.Space.from_parameters((api.Continuous("x0", 1, 10, scale="log"),))
    for text, config in [("x0>1", WALK), ("x0==2", api.FeasibleConfig())]:
        with pytest.raises(ValueError, match="linear-scale"):
            api.feasible_candidates(space, text, 1, config=config)
    with pytest.raises(ValueError, match="got 0 from 32 candidates"):
        api.feasible_candidates(space, "x0**2<0", 1, config=api.FeasibleConfig(32))
    linear = api.Space(np.array([[1, 10]]))
    with pytest.raises(ValueError, match="different parameter definitions"):
        api.feasible_candidates(space, api.parse_constraint("x0>1", linear), 1)


def test_evaluate_equality_requires_reference_points() -> None:
    expr = api.parse_constraint("x0+x1==1", UNIT)
    points = [[0, 1], [1, 0]]
    with pytest.raises(ValueError, match=r"zero volume.*reference_points"):
        api.evaluate_points(points, space=UNIT, constraint=expr)
    with pytest.raises(ValueError, match=r"zero volume.*reference_points"):
        api.evaluate(api.sample(10, UNIT, "lhs", seed=0), constraint=expr.text)
    report = api.evaluate_points(points, space=UNIT, reference_points=[[0.5, 0.5]])
    assert report.covering_radius == pytest.approx(np.sqrt(0.5))


_TIMESTAMP = "(1700000000.00001 - 1700000000)*1000000"
_LIMIT = 10.013580322265625
_WIDE = api.Space(np.array([[0, 20], [0, 1]]))


@pytest.mark.parametrize(
    ("space", "text", "digest"),
    [
        (
            api.Space.from_parameters(
                (api.Integer("i", 0, 8), api.Continuous("z", 0, 1))
            ),
            "i+z<=5",
            "5887f61542cd028e1d4fd015e8411a0b9d4afd3ba84acadfbb518ed96bb7e126",
        ),
        (
            api.Space.from_parameters((api.Integer("i", 0, 512),)),
            "i<=300",
            "d21dfb80f11da65745f7e88a6ae1fab75f3ce2c4f564e30fca7acc50e6871de0",
        ),
        (
            api.Space.from_parameters((api.Continuous("z", 1, 100, scale="log"),)),
            "z<=40",
            "7e5375061585ed2e43687aae5242c86a2d41004cbaf4f4501aafa84bc2f20f9b",
        ),
        (
            UNIT,
            "0.3*x0+x1<=0.1*x0+0.2*x0+0.25",
            "7ccc8e8dd5f6d000f9a949f64e5d53c777cb2027c1d23ade783d9986073b92f3",
        ),
        (
            UNIT,
            "x0+0.1+0.2<=x0+0.3",
            "0c39a6bf2580fa028580270a50f2d583656a03ed1d2cc348ae5ba5163b2f2e5d",
        ),
        (
            _WIDE,
            f"x0 <= {_TIMESTAMP}",
            "b28308d9888618d02daa3558b2b14cf68ca14ff020e142eff32b95e868b7e699",
        ),
    ],
)
def test_rejection_matches_main(space: api.Space, text: str, digest: str) -> None:
    # All 128 rows from e5913fd, in little-endian float64 order.
    pool = api.feasible_candidates(
        space, text, 128, seed=42, config=api.FeasibleConfig(1024)
    )
    assert pool.sampler == "rejection"
    assert hashlib.sha256(pool.points.astype("<f8").tobytes()).hexdigest() == digest


@pytest.mark.parametrize(
    ("space", "text", "column", "width"),
    [
        (
            api.Space(np.array([[0, 1], [0, 0.001], [0, 1]])),
            "x0+x1==1\nx0==0.99999\nx1>=0.00001",
            2,
            1,
        ),
        (
            api.Space(np.array([[0, 1]] * 3)),
            "x0+x1==1\nx0==0.8\nx1>=0.2 and x2*x2<=0.9",
            2,
            np.sqrt(0.9),
        ),
        (api.Space(np.array([[0, 1]] * 3)), "x0+x1==1\nx0==0.9999\nx1>=0.0001", 2, 1),
        (UNIT, "0.3*x0+x1==0.1*x0+0.2*x0+0.25", 0, 1),
        (api.Space(np.array([[-100000, 100000], [0, 1]])), "x0==0.1", 1, 1),
        (
            api.Space(np.array([[0, 1e16], [0, 4]])),
            "x0==1e16\nx0+x1>=10000000000000002",
            1,
            4,
        ),
        (api.Space(np.array([[0, 1]] * 3)), "x0+x1==1\nx0==0.8\nx1>=0.2", 2, 1),
        (UNIT, "x0+x1==0.9\nx0+x1>=0.9", 1, 0.9),
        (_WIDE, f"x0 <= {_TIMESTAMP}", 0, _LIMIT),
        (_WIDE, f"x0 == {_TIMESTAMP}", 1, 1),
    ],
)
def test_roundoff_uniform_marginals(
    space: api.Space, text: str, column: int, width: float
) -> None:
    expr = api.parse_constraint(text, space)
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space,
            expr,
            16384,
            seed=seed,
            config=api.FeasibleConfig(32768, "hit-and-run"),
        )
        if "x2*x2" in text:
            assert abs(pool.feasible_fraction - width) < 0.01
        else:
            assert pool.n_accepted == pool.n_evaluated == 16384
        assert expr(pool.points).all()
        if text == f"x0 == {_TIMESTAMP}":
            np.testing.assert_array_equal(pool.points[:, 0], _LIMIT)
        x = pool.points[:, column] / width
        assert abs(x.mean() - 0.5) < 0.018
        assert kstest(x, "uniform").statistic < 0.03


def test_uncertain_column_preserves_reliable_direction() -> None:
    expr = api.parse_constraint(
        "0.3*x0+x1<=0.1*x0+0.2*x0+0.25\n0.3*x0+x1==0.1*x0+0.2*x0+0.25", UNIT
    )
    for a, b in (expr._walk_rows(), expr._equality_rows()):
        np.testing.assert_array_equal(a, [[0, 1]])
        np.testing.assert_array_equal(b, [0.25])
    assert expr._linear_rows()[0][0, 0] != 0
    assert len(expr._linear_rows(relax_roundoff=True)[1]) == 1
    with pytest.raises(ValueError, match="no solution"):
        api.feasible_candidates(UNIT, "x0+1<=x0", 1, config=WALK)
    with pytest.raises(ValueError, match="got 0 from 1"):
        api.feasible_candidates(UNIT, "x0+x1==1\nx0==0.8\nx1>0.2", 1)


@pytest.mark.parametrize("op", ["<=", ">=", "==", "<", ">"])
def test_comparison_limit(op: str) -> None:
    sign = -1 if op.startswith(">") else 1
    points = [[1 + sign * k * np.spacing(1.0), 0] for k in (-1, 0, 1, 8)]
    # The scalar pivot gets gamma(4) * (1 + |x0|) plus local arithmetic.
    expr = api.parse_constraint(f"x0 == 1\nx0 {op} 1", UNIT)
    inclusive = op in ("<=", ">=", "==")
    assert expr(points).tolist() == [True, inclusive, inclusive, False]
    if op != "==":
        exact = api.parse_constraint(f"x0 {op} 1", UNIT)
        assert exact(points).tolist() == [True, inclusive, False, False]


def test_local_and_propagated_error() -> None:
    space = api.Space(np.array([[0, 1], [0, 0.001], [0, 1e9]]))
    expr = api.parse_constraint("x0+x1==1\nx0==0.99999\nx1>=0.00001", space)
    y = 1 - 0.99999
    assert y < 0.00001
    assert expr([[0.99999, y, 0], [0.99999, y - 1e-14, 0]]).tolist() == [True, False]
    # The nonlinear upper edge gets only local arithmetic error, even
    # though the lower edge can use the uncertainty in the pivot.
    chain = api.parse_constraint("x0==1\n1<=x0<=x2*x2", space)
    eps = np.finfo(float).eps
    assert chain([[1 + k * eps, 0, 1] for k in (-4, 1, 4)]).tolist() == [
        True,
        True,
        False,
    ]
    assert not api.parse_constraint("x0==0.1", api.Space(np.array([[0, 1e9]])))(
        [[0.1 + 1e-12]]
    ).item()


def test_decimal_negation_and_finite_rejection() -> None:
    discrete = api.Discrete("x0", (0.1, 0.2, 0.3))
    space = api.Space.from_parameters((discrete, api.Continuous("y", 0, 1)))
    text = "not (x0+0.2<=0.3)"
    pool = api.feasible_candidates(space, text, 128, seed=42)
    assert pool.n_accepted == pool.n_evaluated == 1024
    assert hashlib.sha256(pool.points.astype("<f8").tobytes()).hexdigest() == (
        "4f3fac64fb0910a456a8bf485ffd133f20145083cd6e29d5b176badce8900ee1"
    )
    finite = api.Space.from_parameters((discrete,))
    expr = api.parse_constraint("x0+0.2<=0.3", finite)
    assert not expr([[0.1]]).item()
    with pytest.raises(ValueError, match="evaluated 3, accepted 0"):
        api.feasible_candidates(finite, expr, 1)


@pytest.mark.parametrize("sampler", ["auto", "hit-and-run"])
def test_timestamp_final_filter(sampler: Literal["auto", "hit-and-run"]) -> None:
    space = api.Space(np.array([[1700000000, 1700000000.000010], [0, 1]]))
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space,
            "x0<=1700000000.000005 and x1*x1<=1",
            (768 if sampler == "auto" else 384),
            seed=seed,
            config=api.FeasibleConfig(1024, sampler),
        )
        assert np.all(pool.points[:, 0] <= 1700000000.000005)


def test_redundant_simplex_boundary() -> None:
    space = api.Space(np.array([[0, 1]] * 3))
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space,
            "x0+x1+x2==1\nx2>=1-x0-x1",
            16384,
            seed=seed,
        )
        assert pool.n_accepted == pool.n_evaluated == 16384
        x = pool.points[:, 2]
        assert abs(x.mean() - 1 / 3) < 0.015
        assert kstest(x, "beta", args=(1, 2)).statistic < 0.025
