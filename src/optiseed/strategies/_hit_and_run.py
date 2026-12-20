"""Random chords in a polytope inside the unit cube."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from optiseed.core.constraint import ConstraintExpression, _InfeasibleError
from optiseed.core.space import Continuous, Space
from optiseed.strategies._linprog import linprog

type _Array = npt.NDArray[np.float64]

# A start next to a face needs steps in proportion to the log of its slack.
# Bands of width 1e-12 in 32 dimensions take about 230.
_MAX_STEPS = 1000


def _supported(space: Space) -> bool:
    return all(
        isinstance(p, Continuous) and p.scale == "linear" for p in space.parameters
    )


def _unsupported(space: Space) -> str:
    """List the parameters that rule out hit-and-run, with their kinds."""
    return ", ".join(
        f"{p.name!r} "
        f"({'log-scale continuous' if isinstance(p, Continuous) else _kind(p)})"
        for p in space.parameters
        if not (isinstance(p, Continuous) and p.scale == "linear")
    )


def _kind(parameter: object) -> str:
    return type(parameter).__name__.lower()


def _center(a: _Array, b: _Array) -> _Array:
    """Maximize signed inradius for unit-normal rows, retrying without presolve."""
    d = a.shape[1]
    # A negative radius keeps even inconsistent systems solvable. Never
    # interpret a HiGHS failure status alone as evidence of infeasibility.
    for presolve in (True, False):
        result = linprog(
            np.r_[np.zeros(d), -1.0],
            A_ub=np.column_stack((a, np.ones(len(b)))),
            b_ub=b,
            bounds=(None, None),
            method="highs",
            options={"presolve": presolve, "primal_feasibility_tolerance": 1e-10},
        )
        if result.success and result.x is not None:
            center = np.asarray(result.x[:-1], dtype=float)
            if np.all(a @ center < b):
                return center
            # Feasible unit coordinates have norm at most sqrt(d).
            # Nonnegative weights give a checkable infeasibility bound.
            w = np.maximum(-result.ineqlin.marginals, 0)
            if w @ b + np.sqrt(d) * np.linalg.norm(w @ a) < -1e-10:
                raise _InfeasibleError(
                    "the linear constraints appear to have no solution inside the "
                    "bounds; check the constraints or parameter bounds"
                )
    midpoint = np.full(d, 0.5)
    if np.all(a @ midpoint < b):
        return midpoint
    raise ValueError(
        "could not find a starting point inside the linear constraints; the "
        "feasible region may be empty or too narrow, so widen tight ranges"
    )


def _geometry(expr: ConstraintExpression) -> tuple[_Array, _Array]:
    """Normalize linear rows and box faces in unit coordinates."""
    a, b = expr._walk_rows()
    band_a, band_b = expr._walk_bands()
    lo, hi = expr.space.bounds.T
    with np.errstate(all="ignore"):
        b = np.concatenate((b - a @ lo, band_b))
        a = np.vstack((a * (hi - lo), band_a))
        scale = np.maximum(np.max(np.abs(a), axis=1), np.abs(b))
        scale[scale == 0] = 1
        a /= scale[:, None]
        b /= scale
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(
            "expected finite unit constraints, got overflow; rescale the expression"
        )
    norms = np.linalg.norm(a, axis=1)
    active = norms > 0
    if np.any(b[~active] < 0):
        raise _InfeasibleError(
            "the linear constraints appear to have no solution inside the bounds; "
            "check the constraints or parameter bounds"
        )
    d = expr.space.n_dim
    identity = np.eye(d)
    return (
        np.vstack((a[active] / norms[active, None], identity, -identity)),
        np.concatenate((b[active] / norms[active], np.ones(d), np.zeros(d))),
    )


def _round(a: _Array, b: _Array, center: _Array) -> tuple[_Array, _Array]:
    """Approximate the analytic center and inverse square root of barrier curvature."""
    # For -sum(log(slack)), H = M.T @ M where M = A / slack.
    # SVD avoids squaring the condition number on narrow oblique slices.
    # Damped Newton steps stay inside since ||M step||_inf <= ||M step||_2.
    # Roundoff in the slacks of thin regions limits the attainable decrement.
    for _ in range(_MAX_STEPS):
        scaled = a / (b - a @ center)[:, None]
        u, singular, vt = np.linalg.svd(scaled, full_matrices=False)
        transform = vt.T / singular
        gradient = u.sum(axis=0)
        decrement = np.linalg.norm(gradient)
        if decrement < 1e-3:
            break
        trial = center - transform @ gradient / (1 + decrement)
        if not np.all(a @ trial < b):
            break
        center = trial
    # Far from the center, the curvature says little about the region's shape
    # and the walk would stay near its start.
    if decrement > 0.25:
        raise ValueError(
            "the feasible region is too narrow or poorly scaled for hit-and-run; "
            "widen tight ranges or rescale the constraints"
        )
    return center, transform


def _batches(
    expr: ConstraintExpression, rng: np.random.Generator, budget: int
) -> Iterator[_Array]:
    """Interleave up to 64 chains, testing only thinned states."""
    a, b = _geometry(expr)
    d = expr.space.n_dim
    chains = min(64, budget)
    try:
        start = _center(a, b)
    except ValueError as exc:
        if not expr._continuous_equality:
            raise
        raise ValueError(
            f"{exc}. Equalities allow only a tiny tolerance; write rounded "
            "values as a range such as `0.333 <= a <= 0.334`"
        ) from None
    center, transform = _round(a, b, start)
    b = b - a @ center
    a = a @ transform
    # Independent interior starts in the rounded unit ball. Every row
    # of the slack-scaled transformed matrix has norm at most one.
    z = rng.standard_normal((chains, d))
    z *= rng.uniform(0, 0.9, (chains, 1)) / np.linalg.norm(z, axis=1, keepdims=True)
    burn = 10 * d**2
    while budget:
        # An isotropic Gaussian gives a uniform direction. Its length
        # cancels between chord parameters and the final displacement.
        for _ in range(burn + 4 * d):
            direction = rng.standard_normal(z.shape)
            slope = direction @ a.T
            slack = np.maximum(b - z @ a.T, 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = slack / slope
            low = np.where(slope < 0, t, -np.inf).max(axis=1)
            high = np.where(slope > 0, t, np.inf).min(axis=1)
            z += rng.uniform(low, high)[:, None] * direction
        burn = 0
        unit = center + z[:budget] @ transform.T
        yield expr.space.from_unit_cube(np.clip(unit, 0, 1))
        budget -= len(unit)
