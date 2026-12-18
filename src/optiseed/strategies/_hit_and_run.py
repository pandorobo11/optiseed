"""Random chords in an affine slice of the unit cube."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
from scipy.linalg import null_space, qr
from scipy.optimize import linprog

from optiseed.core.constraint import ConstraintExpression
from optiseed.core.space import Continuous, Space

type _Array = npt.NDArray[np.float64]


def _supported(space: Space) -> bool:
    return all(
        isinstance(p, Continuous) and p.scale == "linear" for p in space.parameters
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
    rows = np.asarray([r.values for r in expr._walk_rows()]).reshape(-1, d + 1)
    a, b = _unit((rows[:, :-1], -rows[:, -1]), space)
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


def _round(a: _Array, b: _Array, center: _Array) -> tuple[_Array, _Array]:
    """Approximate the analytic center and inverse square root of barrier curvature."""
    # For -sum(log(slack)), H = M.T @ M where M = A / slack.
    # SVD avoids squaring the condition number on narrow oblique slices.
    # Damped Newton steps stay inside since ||M step||_inf <= ||M step||_2.
    for iteration in range(48):
        scaled = a / (b - a @ center)[:, None]
        u, singular, vt = np.linalg.svd(scaled, full_matrices=False)
        transform = vt.T / singular
        gradient = u.sum(axis=0)
        decrement = np.linalg.norm(gradient)
        if decrement < 1e-7 or iteration == 47:
            break
        trial = center - transform @ gradient / (1 + decrement)
        if not np.all(a @ trial < b):
            break
        center = trial
    return center, transform


def _repair_boundaries(expr: ConstraintExpression, points: _Array) -> None:
    """Snap roundoff violations without advancing or filtering the chains."""
    lo, hi = expr.space.bounds.T
    for row in expr._walk_rows():
        if row.boundary is None:
            continue
        # Compare in the original order: even the sign of a dot-product
        # residual can differ from the expression's floating-point result.
        valid = np.ones(len(points), dtype=bool)
        failed = np.flatnonzero(~row.boundary(points, valid).astype(bool) & valid)
        if not len(failed):
            continue
        a, offset = row.values[:-1], row.values[-1]
        x = points[failed]
        residual = x @ a + offset
        # Allow for the dot product and pivot solve, in original units.
        scale = np.abs(x) @ np.abs(a) + abs(offset)
        tolerance = 32 * len(a) * np.finfo(float).eps
        limit = tolerance * scale
        near = np.isfinite(limit) & (np.abs(residual) <= limit)
        # Minimize displacement in unit coordinates. A large fixed term
        # must not authorize a macroscopic jump on a small free axis.
        inward = np.where(a > 0, lo, hi)
        effect = np.abs(a) * (hi - lo)
        columns = np.argmax(np.where(x != inward, effect, 0), axis=1)
        near &= np.abs(residual) <= tolerance * effect[columns]
        indices = np.flatnonzero(near & (effect[columns] > 0))
        cols = columns[indices]
        target = (failed[indices], cols)
        original = points[target]
        snapped = original - np.maximum(residual[indices], 0) / a[cols]
        points[target] = np.clip(snapped, lo[cols], hi[cols])
        # Rounding the correction itself can land just outside the face.
        still = ~row.boundary(points, valid).astype(bool)
        corrected = np.where(
            still[target[0]], np.nextafter(points[target], inward[cols]), points[target]
        )
        # Even one ulp can span much of a narrow interval far from zero.
        small = np.abs(corrected - original) <= tolerance * (hi - lo)[cols]
        points[target] = np.where(small, corrected, original)


def _restore(expr: ConstraintExpression, unit: _Array, rank: int) -> _Array:
    """Recompute dependent coordinates directly in original units."""
    points = expr.space.from_unit_cube(np.clip(unit, 0, 1))
    if not rank:
        return points
    a, b = expr._equality_rows()
    normalized, _ = _unit((a, b), expr.space)
    # Choose independent equations and well-scaled pivots in unit space,
    # then avoid subtracting a large lower bound from a small target.
    rows = qr(normalized.T, pivoting=True, mode="economic")[2][:rank]
    columns = qr(normalized[rows], pivoting=True, mode="economic")[2][:rank]
    system = a[rows]
    points[:, columns] = 0
    target = b[rows, None] - system @ points.T
    points[:, columns] = np.linalg.solve(system[:, columns], target).T
    np.clip(points, *expr.space.bounds.T, out=points)
    with np.errstate(all="ignore"):
        _repair_boundaries(expr, points)
    return points


def _batches(
    expr: ConstraintExpression, rng: np.random.Generator, budget: int, need: int
) -> Iterator[_Array]:
    """Interleave up to 64 chains, testing only thinned states."""
    origin, basis, a, b = _geometry(expr)
    d = basis.shape[1]
    if not d:
        point = _restore(expr, origin[None, :], expr.space.n_dim)
        if need > 1:
            raise ValueError(
                f"expected {need} feasible points, got a single point "
                "fixed by equalities"
            )
        yield point
        return

    chains = min(64, budget)
    center, transform = _round(a, b, _center(a, b, basis))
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
        unit = origin + (center + z[:budget] @ transform.T) @ basis.T
        yield _restore(expr, unit, expr.space.n_dim - d)
        budget -= len(unit)
