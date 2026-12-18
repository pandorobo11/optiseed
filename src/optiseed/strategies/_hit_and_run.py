"""Random chords in an affine slice of the unit cube."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
from scipy.linalg import null_space
from scipy.optimize import linprog

from optiseed.core.constraint import ConstraintExpression
from optiseed.core.space import Continuous, Space

type _Array = npt.NDArray[np.float64]


def _supported(space: Space) -> bool:
    return all(
        isinstance(p, Continuous) and getattr(p, "scale", "linear") == "linear"
        for p in space.parameters
    )


def _unit(rows: tuple[_Array, _Array], space: Space) -> tuple[_Array, _Array]:
    a, b = rows
    lo, hi = space.bounds.T
    with np.errstate(all="ignore"):
        matrix = a * (hi - lo)
        rhs = b - a @ lo
        scale = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(rhs))
        scale[scale == 0] = 1
        matrix /= scale[:, None]
        rhs /= scale
    if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
        raise ValueError(
            "expected finite unit constraints, got overflow; rescale the expression"
        )
    return matrix, rhs


def _center(a: _Array, b: _Array, basis: _Array) -> _Array:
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
            # Any feasible projected z has norm <= sqrt(original dimension)
            # (the least-squares offset is orthogonal to the null space).
            # Nonnegative weights thus give a checkable infeasibility bound.
            w = np.maximum(-result.ineqlin.marginals, 0)
            if w @ b + np.sqrt(len(basis)) * np.linalg.norm(w @ a) < -1e-10:
                raise ValueError(
                    "expected feasible linear constraints, got no solution inside "
                    "the bounds"
                )
    # A projected cube midpoint sometimes works even when both solves
    # fail. The minimum-norm origin has zero projection onto the basis.
    midpoint = 0.5 * basis.sum(axis=0)
    if np.all(a @ midpoint < b):
        return midpoint
    raise ValueError(
        "expected a positive-radius interior, got a degenerate region or "
        "numerical failure; specify equalities explicitly"
    )


def _geometry(expr: ConstraintExpression) -> tuple[_Array, _Array, _Array, _Array]:
    space = expr.space
    d = space.n_dim
    eq, rhs = _unit(expr._equality_rows(), space)
    identity = np.eye(d)
    origin, basis = np.zeros(d), identity
    if len(rhs):
        origin = np.linalg.lstsq(eq, rhs, rcond=None)[0]
        basis = null_space(eq)
        if np.any(np.abs(eq @ origin - rhs) > 1e-10):
            raise ValueError(
                "expected consistent linear equalities, got incompatible rows"
            )
    a, b = _unit(expr._linear_rows(), space)
    a = np.vstack((a, identity, -identity))
    b = np.concatenate((b, np.ones(d), np.zeros(d))) - a @ origin
    projected = a @ basis
    norms = np.linalg.norm(projected, axis=1)
    # A row parallel to the equality normals is constant on the slice.
    active = norms > 32 * np.finfo(float).eps * d * np.linalg.norm(a, axis=1)
    if np.any(b[~active] < -1e-10):
        raise ValueError(
            "expected feasible linear constraints, got no solution inside the bounds"
        )
    return (
        origin,
        basis,
        projected[active] / norms[active, None],
        b[active] / norms[active],
    )


def _batches(
    expr: ConstraintExpression, rng: np.random.Generator, budget: int, need: int
) -> Iterator[_Array]:
    """Interleave up to 64 chains, testing only thinned states."""
    origin, basis, a, b = _geometry(expr)
    d = basis.shape[1]
    if not d:
        point = expr.space.from_unit_cube(np.clip(origin[None, :], 0, 1))
        if need > 1:
            raise ValueError(
                f"expected {need} feasible points, got a single point "
                "fixed by equalities"
            )
        yield point
        return

    chains = min(64, budget)
    z = np.tile(_center(a, b, basis), (chains, 1))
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
        unit = origin + z[:budget] @ basis.T
        yield expr.space.from_unit_cube(np.clip(unit, 0, 1))
        budget -= len(unit)
