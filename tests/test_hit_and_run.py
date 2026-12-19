"""Linear inequalities, random chords, and automatic sampler selection."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import kstest, qmc

from optiseed import api

UNIT = api.Space(np.array([[0, 1], [0, 1]]))
SEEDS = (0, 1, 2, 3, 42, 1729)
WALK = api.FeasibleConfig(sampler="hit-and-run")


@pytest.mark.parametrize("sampler", ["auto", "rejection", "hit-and-run"])
def test_numeric_equality_is_rejected_by_parser(
    sampler: Literal["auto", "rejection", "hit-and-run"],
) -> None:
    # As on main, == is reserved for nominal columns and literals.
    with pytest.raises(ValueError, match="expected a nominal column and literal"):
        api.feasible_candidates(
            UNIT, "x0 + x1 == 1", 1, config=api.FeasibleConfig(16, sampler)
        )


@pytest.mark.parametrize("d", [2, 3])
def test_beta_marginals(d: int) -> None:
    space = api.Space(np.array([[0, 1]] * d))
    text = "x0+x1 <= 1" if d == 2 else "x0+x1+x2 <= 1"
    pool = api.feasible_candidates(space, text, 4096, seed=42, config=WALK)
    assert pool.sampler == "hit-and-run"
    assert pool.n_accepted == pool.n_evaluated == 4096
    assert api.parse_constraint(text, space)(pool.points).all()
    for x in pool.points.T:
        assert abs(x.mean() - 1 / (d + 1)) < 0.02
        assert kstest(x, "beta", args=(1, d)).statistic < 0.045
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


def test_filter_and_budget() -> None:
    space = api.Space(np.array([[-2, 4], [1, 5]]))
    expr = api.parse_constraint("x0 + x1 <= 3\nx1 <= 4\nx0**2 < 1", space)
    pool = api.feasible_candidates(space, expr, 100, seed=3, config=WALK)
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
    with pytest.raises(ValueError, match="callable"):
        api.feasible_candidates(UNIT, lambda x: x[:, 0] > 0, 1, config=WALK)
    bad: Any = "invalid"
    with pytest.raises(ValueError, match="expected sampler"):
        api.FeasibleConfig(sampler=bad)
    with pytest.raises(ValueError, match="expected sampler"):
        replace(api.feasible_candidates(UNIT, "x0>0", 1), sampler=bad)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("x0 >= 2", "no solution"),
        ("x0+1<=x0", "no solution"),
        ("x0 + x1 <= 1\nx0 >= 0.8\nx1 >= 0.8", "no solution"),
        ("x0 <= 0", "positive-radius"),
    ],
)
def test_no_interior(text: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        api.feasible_candidates(UNIT, text, 1, config=WALK)


def test_false_infeasibility(monkeypatch: pytest.MonkeyPatch) -> None:
    def solve(*args: Any, **kwargs: Any) -> Any:
        if kwargs["options"]["presolve"]:
            return SimpleNamespace(success=False, status=2)
        return linprog(*args, **kwargs)

    monkeypatch.setattr("optiseed.strategies._hit_and_run.linprog", solve)
    pool = api.feasible_candidates(UNIT, "x0 + x1 <= 0.5", 20, seed=0, config=WALK)
    assert (pool.points.sum(axis=1) <= 0.5).all()


def test_midpoint_after_solver_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "optiseed.strategies._hit_and_run.linprog",
        lambda *args, **kwargs: SimpleNamespace(success=False, status=2),
    )
    pool = api.feasible_candidates(UNIT, "x0 + x1 <= 1.5", 20, seed=0, config=WALK)
    assert (pool.points.sum(axis=1) <= 1.5).all()


@pytest.mark.parametrize(
    ("dimension", "text", "sampler", "power"),
    [
        (2, "0<=x0-x1<=0.001", "auto", 2),
        (2, "0<=x0-x1<=0.001", "hit-and-run", 2),
        (4, "x0<=0.001\nx0+x1+x2+x3<=1", "hit-and-run", 4),
        (2, "x0+x1<=1", "hit-and-run", 2),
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
    ("dimension", "width", "sampler"),
    [
        (16, 1e-6, "auto"),
        (16, 1e-6, "hit-and-run"),
        (16, 1e-9, "hit-and-run"),
        (32, 1e-6, "hit-and-run"),
    ],
)
def test_symmetric_bands_are_centered(
    dimension: int, width: float, sampler: Any
) -> None:
    # The linear program starts next to faces of the box, so the rounding needs
    # many steps. By symmetry every coordinate has mean one half.
    space = api.Space(np.array([[0.0, 1.0]] * dimension))
    half = dimension / 2
    text = f"{half - width!r} <= {'+'.join(space.names)} <= {half!r}"
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space, text, 512, seed=seed, config=api.FeasibleConfig(1024, sampler)
        )
        assert np.abs(pool.points.mean(axis=0) - 0.5).max() < 0.07


def test_unfinished_rounding_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("optiseed.strategies._hit_and_run._MAX_STEPS", 5)
    space = api.Space(np.array([[0.0, 1.0]] * 16))
    text = f"7.999999 <= {'+'.join(space.names)} <= 8"
    with pytest.raises(ValueError, match="shape can be estimated"):
        api.feasible_candidates(space, text, 8, seed=0, config=WALK)


def test_decimal_cancellation() -> None:
    text = "0.1*x0+0.2*x0>=0.3*x0"
    expr = api.parse_constraint(text, UNIT)
    pool = api.feasible_candidates(UNIT, expr, 256, seed=0, config=WALK)
    assert expr(pool.points).all()
    assert np.ptp(pool.points[:, 0]) > 0.9
    assert not len(expr._walk_rows()[1])


def test_log_scale_excluded() -> None:
    space = api.Space.from_parameters((api.Continuous("x0", 1, 10, scale="log"),))
    with pytest.raises(ValueError, match="linear-scale"):
        api.feasible_candidates(space, "x0>1", 1, config=WALK)
    with pytest.raises(ValueError, match="got 0 from 32 candidates"):
        api.feasible_candidates(space, "x0**2<0", 1, config=api.FeasibleConfig(32))
    linear = api.Space(np.array([[1, 10]]))
    with pytest.raises(ValueError, match="expected constraint for the same space"):
        api.feasible_candidates(space, api.parse_constraint("x0>1", linear), 1)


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
    # All 128 rows from 0cc290b, in little-endian float64 order.
    pool = api.feasible_candidates(
        space, text, 128, seed=42, config=api.FeasibleConfig(1024)
    )
    assert pool.sampler == "rejection"
    assert hashlib.sha256(pool.points.astype("<f8").tobytes()).hexdigest() == digest


def test_log_rejection_matches_main(monkeypatch: pytest.MonkeyPatch) -> None:
    space = api.Space.from_parameters((api.Continuous("z", 1, 100, scale="log"),))
    draws = []
    random = qmc.Sobol.random

    def capture(engine: qmc.Sobol, size: int) -> np.ndarray:
        unit = random(engine, size)
        draws.append(unit.copy())
        return unit

    monkeypatch.setattr(qmc.Sobol, "random", capture)
    pool = api.feasible_candidates(
        space, "z<=40", 128, seed=42, config=api.FeasibleConfig(1024)
    )
    assert pool.sampler == "rejection"
    assert pool.n_evaluated == pool.n_accepted == 1024
    # Raw Sobol batch and padded upper endpoint from 0cc290b. Allow a few
    # ulps in log/exp and the endpoint, amplified by log(100) < 5.
    (unit,) = draws
    assert hashlib.sha256(unit.astype("<f8").tobytes()).hexdigest() == (
        "a59b22931fb4b97c266fafc4415c733007c151c55f51ae3c09b075b662fb60f3"
    )
    expected = 100.0 ** (unit[:128] * 0.8010300010394077)
    np.testing.assert_allclose(pool.points, expected, rtol=1e-14, atol=0)


def test_timestamp_uniform_marginals() -> None:
    space, text = _WIDE, f"x0 <= {_TIMESTAMP}"
    expr = api.parse_constraint(text, space)
    for seed in SEEDS:
        pool = api.feasible_candidates(
            space,
            expr,
            16384,
            seed=seed,
            config=api.FeasibleConfig(32768, "hit-and-run"),
        )
        assert pool.n_accepted == pool.n_evaluated == 16384
        assert expr(pool.points).all()
        x = pool.points[:, 0] / _LIMIT
        assert abs(x.mean() - 0.5) < 0.018
        assert kstest(x, "uniform").statistic < 0.03


def test_cancellation_preserves_reliable_direction() -> None:
    expr = api.parse_constraint("0.3*x0+x1<=0.1*x0+0.2*x0+0.25", UNIT)
    a, b = expr._walk_rows()
    np.testing.assert_array_equal(a, [[0, 1]])
    np.testing.assert_array_equal(b, [0.25])
    assert expr._linear_rows()[0][0, 0] != 0
    pool = api.feasible_candidates(UNIT, expr, 512, seed=0, config=WALK)
    assert expr(pool.points).all()
    assert np.ptp(pool.points[:, 0]) > 0.9
    assert pool.n_accepted == pool.n_evaluated


@pytest.mark.parametrize("op", ["<=", ">=", "<", ">"])
def test_comparison_limit(op: str) -> None:
    sign = -1 if op.startswith(">") else 1
    points = [[1 + sign * k * np.spacing(1.0), 0] for k in (-1, 0, 1, 8)]
    exact = api.parse_constraint(f"x0 {op} 1", UNIT)
    assert exact(points).tolist() == [True, op in ("<=", ">="), False, False]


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
