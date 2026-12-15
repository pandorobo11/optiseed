"""Sampling and greedy selection in returned mixed-space coordinates."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core._mixed import (
    Points,
    capacity,
    decode_ids,
    draw_ids,
    from_grid,
    row_id,
)
from optiseed.core.config import (
    BestCandidateConfig,
    Config,
    GFPConfig,
    LHSConfig,
    SobolConfig,
)
from optiseed.core.space import Continuous, Discrete, Space, _count
from optiseed.metrics._mixed import Geometry
from optiseed.strategies import lhs, maxpro
from optiseed.strategies._greedy import (
    MAX_REDRAWS,
    TIE_TOLERANCE,
    _nearest_to_centre,
    _tolerant_argmin,
)
from optiseed.strategies._mixed_maxpro import optimize


def _sobol(
    space: Space, n: int, config: SobolConfig, rng: np.random.Generator
) -> Points:
    engine = qmc.Sobol(space.n_dim, scramble=config.scramble, rng=rng)
    size = capacity(space)
    seen: set[tuple[float, ...]] = set()
    points = np.empty((n, space.n_dim))
    for i in range(n):
        limit = engine.num_generated + 1 + MAX_REDRAWS if size is None else 10 * (i + 1)
        while engine.num_generated < min(limit, 2**30):
            row = from_grid(space, engine.random(1), 30, rng)[0]
            if tuple(row) not in seen:
                break
        else:
            if size is None:
                raise ValueError(f"expected {n} distinct Sobol' rows, got {i}")
            used = sorted(row_id(space, r) for r in points[:i])
            row = decode_ids(space, draw_ids(size, used, 1, rng))[0]
        seen.add(tuple(row))
        points[i] = row
    return points


def _balanced(
    space: Space, unit: Points, rng: np.random.Generator, *, repair: bool
) -> Points:
    points = space.from_unit_cube(unit)
    n = len(points)
    for i, p in enumerate(space.parameters):
        if isinstance(p, Continuous):
            continue
        m = _count(p)
        q, r = divmod(n, m)
        if repair:
            # Prefix groups stay contiguous. Carry the cycle through group
            # boundaries so that the entire column remains balanced too.
            order = np.lexsort((unit[:, i], *points[:, :i].T))
            indices = np.resize(rng.choice(m, min(n, m), replace=False), n)
        else:
            order = np.argsort(unit[:, i], kind="stable")
            extras = rng.choice(m, r, replace=False)
            indices = (
                np.sort(np.concatenate((np.repeat(np.arange(m), q), extras)))
                if q
                else np.sort(extras)
            )
        points[order, i] = (
            np.asarray(p.levels)[indices]
            if isinstance(p, Discrete)
            else space.bounds[i, 0] + indices
        )
    return points


def _lhs(space: Space, n: int, config: LHSConfig, rng: np.random.Generator) -> Points:
    for _ in range(MAX_REDRAWS + 1):
        unit = lhs.sample_unit(n, space.n_dim, config, rng)
        points = _balanced(space, unit, rng, repair=False)
        distinct = len(set(map(tuple, points)))
        if distinct == n:
            return points
        if capacity(space) is not None:
            return _balanced(space, unit, rng, repair=True)
    raise ValueError(f"expected {n} distinct LHS rows, got {distinct}")


def _floor(best: float, select: bool) -> float:
    """Smallest score that ties with ``best`` (relative tolerance in select)."""
    return best * (1 - TIE_TOLERANCE) if select else best


def _farthest(nearest: Points, select: bool) -> int:
    return int(np.argmax(nearest >= _floor(nearest.max(), select)))


def greedy(
    geometry: Geometry,
    pool: Points,
    fixed: Points,
    n: int,
    *,
    total: int,
    projection: bool,
    select: bool = False,
    first: int | None = None,
) -> npt.NDArray[np.intp]:
    """Accumulate nearest distances and inverse-product sums per candidate.

    Maximin maximizes ``min(D2, spread * N2)`` (see :meth:`Geometry.spread`)
    for a design of ``total`` points and breaks its ties by ``D2``.
    """
    values = geometry.encode(pool)
    nearest, numeric, logs = geometry.scores(values, geometry.encode(fixed), projection)
    spread = geometry.spread(total)
    order = []
    if not len(fixed) and first is None:
        first = _nearest_to_centre(values[:, ~geometry.nominal])
    for i in range(n):
        if i == 0 and first is not None:
            k = first
        elif projection and np.isfinite(logs).any():
            k = _tolerant_argmin(logs) if select else int(np.nanargmin(logs))
        elif projection and not select:
            break
        elif math.isinf(spread):
            k = _farthest(nearest, select)
        else:
            score = np.minimum(nearest, spread * numeric)
            ties = score >= _floor(score.max(), select)
            k = _farthest(np.where(ties, nearest, -np.inf), select)
        order.append(k)
        gaps = geometry.gaps(values, values[k])
        squares = gaps**2
        nearest = np.minimum(nearest, squares.sum(axis=1))
        nearest[k] = -np.inf
        if geometry.split:
            numeric = np.minimum(numeric, squares[:, ~geometry.nominal].sum(axis=1))
            numeric[k] = -np.inf
        if projection:
            with np.errstate(invalid="ignore"):
                logs = np.logaddexp(logs, geometry.logs(gaps))
            logs[k] = np.nan
    return np.asarray(order, dtype=np.intp)


def _candidates(
    space: Space, fixed: Points, count: int, rng: np.random.Generator
) -> Points:
    size = capacity(space)
    if size is not None:
        used = sorted({row_id(space, row) for row in fixed})
        return decode_ids(
            space, draw_ids(size, used, min(size - len(used), count), rng)
        )
    return from_grid(space, rng.random((count, space.n_dim)), 53, rng)


def _choose(
    geometry: Geometry,
    fixed: Points,
    n: int,
    count: int,
    rng: np.random.Generator,
    *,
    total: int,
    projection: bool = False,
) -> Points:
    chosen = fixed
    for _ in range(MAX_REDRAWS + 1):
        pool = _candidates(geometry.space, chosen, count, rng)
        first = (
            int(rng.integers(len(pool))) if not len(chosen) and len(pool) > 1 else None
        )
        if capacity(geometry.space) is None:
            seen = set(map(tuple, chosen))
            keep = []
            for i, row in enumerate(pool):
                if tuple(row) not in seen:
                    keep.append(i)
                    seen.add(tuple(row))
            if first is not None:
                first = next(
                    k
                    for k, i in enumerate(keep)
                    if np.array_equal(pool[i], pool[first])
                )
            pool = pool[keep]
        if len(pool):
            need = n + len(fixed) - len(chosen)
            order = greedy(
                geometry,
                pool,
                chosen,
                min(need, len(pool)),
                total=total,
                projection=projection,
                first=first,
            )
            chosen = np.concatenate((chosen, pool[order]))
            if len(chosen) == len(fixed) + n:
                return chosen[len(fixed) :]
    raise ValueError(
        f"expected {n} distinct new points, got {len(chosen) - len(fixed)}"
    )


def generate(
    space: Space,
    n: int,
    config: Config,
    rng: np.random.Generator,
    existing: Points | None = None,
) -> Points:
    if isinstance(config, SobolConfig):
        return _sobol(space, n, config, rng)
    if isinstance(config, LHSConfig):
        return _lhs(space, n, config, rng)
    geometry = Geometry(space)
    fixed = np.empty((0, space.n_dim)) if existing is None else existing
    if isinstance(config, GFPConfig):
        return _choose(
            geometry, fixed, n, n * config.candidate_ratio, rng, total=len(fixed) + n
        )
    if isinstance(config, BestCandidateConfig):
        points = np.empty((len(fixed) + n, space.n_dim))
        points[: len(fixed)] = fixed
        for i in range(len(fixed), len(points)):
            points[i] = _choose(
                geometry,
                points[:i],
                1,
                max(1, i * config.candidates_per_point),
                rng,
                total=len(points),
            )[0]
        return points[len(fixed) :]
    if existing is None:
        initial = _lhs(space, n, LHSConfig(optimization=None), rng)
    else:
        initial = _choose(
            geometry,
            fixed,
            n,
            n * maxpro.AUGMENT_CANDIDATE_RATIO,
            rng,
            total=len(fixed) + n,
            projection=True,
        )
    return optimize(geometry, fixed, initial, config, rng)
