"""Affine slices, random chords, and automatic sampler selection."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import kstest

from optiseed import api

UNIT = api.Space(np.array([[0, 1], [0, 1]]))
WALK = api.FeasibleConfig(sampler="hit-and-run")


def test_equality_rows_and_tolerance() -> None:
    expr = api.parse_constraint("2*x0 - 1 == x1/2\nx0 < 1", UNIT)
    a, b = expr._equality_rows()
    np.testing.assert_array_equal(a, [[2, -0.5]])
    np.testing.assert_array_equal(b, [1])
    assert len(expr._linear_rows()[1]) == 1
    assert expr([[0.5, 1e-12], [0.5, 1e-10]]).tolist() == [True, False]
    same = api.parse_constraint("x0 == x1", UNIT)
    assert same([[1e8, 1e8 + 1e-5], [1e8, 1e8 + 1e-3], [np.inf, np.inf]]).tolist() == [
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
