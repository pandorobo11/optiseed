"""MaxPro swaps in returned coordinates and continuous-only refinement."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from optiseed.core._mixed import Points
from optiseed.core.config import MaxProConfig
from optiseed.metrics._mixed import Geometry
from optiseed.strategies.maxpro import _INFEASIBLE_LOG_PSI, annealing_temperature


def _anneal(
    geometry: Geometry,
    rows: Points,
    start: int,
    iterations: int,
    rng: np.random.Generator,
) -> Points:
    values = geometry.encode(rows)
    n, d = values.shape
    normalizer = math.log((n - start) * (n + start - 1) // 2)
    initial = geometry.objective(values, start)[0]
    if math.isinf(initial):
        # A continuous tie survives every column permutation.
        return rows
    total = best = initial * d + normalizer
    result = rows.copy()
    taken = set(map(tuple, rows))
    for step in range(iterations):
        column = int(rng.integers(d))
        a, b = rng.choice(n - start, 2, replace=False) + start
        if rows[a, column] == rows[b, column]:
            continue
        before = rows[[a, b]]
        after = before.copy()
        after[:, column] = before[::-1, column]
        taken.difference_update(map(tuple, before))
        if any(tuple(row) in taken for row in after):
            taken.update(map(tuple, before))
            continue
        # The pair (a,b) itself is invariant under the swap.
        others = np.delete(values, [a, b], axis=0)
        old = geometry.logs(geometry.gaps(values[[a, b], None], others))
        values[a, column], values[b, column] = values[b, column], values[a, column]
        new = geometry.logs(geometry.gaps(values[[a, b], None], others))
        fraction = float(np.exp(old - total).sum())
        if fraction > 0.99 or (step + 1) % max(1024, n - start) == 0:
            candidate = geometry.objective(values, start)[0] * d + normalizer
        else:
            candidate = float(
                np.logaddexp(
                    total + math.log1p(-fraction), np.logaddexp.reduce(new.ravel())
                )
            )
        increase = (candidate - total) / d
        if increase <= 0 or rng.random() < math.exp(
            -increase / annealing_temperature(step, iterations)
        ):
            rows[[a, b]] = after
            total = candidate
            if total < best:
                best = total
                result = rows.copy()
        else:
            values[a, column], values[b, column] = values[b, column], values[a, column]
        taken.update(map(tuple, rows[[a, b]]))
    return result


def optimize(
    geometry: Geometry,
    fixed: Points,
    initial: Points,
    config: MaxProConfig,
    rng: np.random.Generator,
) -> Points:
    rows = np.concatenate((fixed, initial))
    start = len(fixed)
    if len(rows) == 1:
        return initial
    if len(initial) > 1:
        budget = config._swap_budget(len(initial), rows.shape[1])
        swapped = _anneal(geometry, rows.copy(), start, budget, rng)
        if (
            geometry.objective(geometry.encode(swapped), start)[0]
            <= geometry.objective(geometry.encode(rows), start)[0]
        ):
            rows = swapped
    cols = geometry.continuous
    if config.continuous and cols.any():
        values = geometry.encode(rows)
        x = values[start:, cols]
        baseline = geometry.objective(values, start)[0]

        def objective(flat: Points) -> tuple[float, Points]:
            values[start:, cols] = flat.reshape(x.shape)
            with np.errstate(all="ignore"):
                value, grad = geometry.objective(values, start, gradient=True)
            if not math.isfinite(value) or not np.isfinite(grad).all():
                return _INFEASIBLE_LOG_PSI, np.zeros_like(flat)
            return value, grad.ravel()

        result = minimize(
            objective,
            x.ravel(),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * x.size,
            options={"maxiter": config.max_iterations},
        )
        unit = geometry.space.to_unit_cube(initial)
        unit[:, cols] = np.clip(result.x.reshape(x.shape), 0.0, 1.0)
        candidate = rows.copy()
        candidate[start:, cols] = geometry.space.from_unit_cube(unit)[:, cols]
        # A shared continuous coordinate yields infinity, including collisions
        # introduced by mapping the optimizer's result back to real bounds.
        if geometry.objective(geometry.encode(candidate), start)[0] < baseline:
            rows = candidate
    return rows[start:]
