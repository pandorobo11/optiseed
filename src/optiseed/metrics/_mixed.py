"""Mixed distances and Joseph, Gul & Ba (2020), equation (9)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core._mixed import Points, capacity, decode_ids, from_grid
from optiseed.core.design import QualityReport
from optiseed.core.space import Boolean, Categorical, Continuous, Space, _count
from optiseed.metrics import covering

_BLOCK_ELEMENTS = 262144
SLICE_ALLOWANCE = 1.5
"""Allowance factor on the numeric-projection spacing relative to one slice.

See :meth:`Geometry.spread`. A value of ``1`` matches the two
nearest-neighbor scales but hurts accuracy when the response differs
completely across nominal levels; ``1.5`` retained the gains for shared
responses without those losses in
``devdocs/research/categorical-distance.md``.
"""


class Geometry:
    """Scoring coordinates retain numeric gaps and only equality of nominal codes."""

    def __init__(self, space: Space):
        self.space = space
        self.nominal = np.array(
            [isinstance(p, (Boolean, Categorical)) for p in space.parameters]
        )
        # Maximin also tracks the numeric projection when both kinds exist.
        self.split = bool(self.nominal.any() and not self.nominal.all())
        self.offset = np.array(
            [
                0.0 if isinstance(p, Continuous) else 1 / _count(p)
                for p in space.parameters
            ]
        )
        self.continuous = self.offset == 0
        self.block = max(1, _BLOCK_ELEMENTS // space.n_dim)

    def encode(self, points: Points) -> Points:
        lo, hi = self.space.bounds.T
        values = np.ascontiguousarray((points - lo) / (hi - lo))
        values[:, self.nominal] = points[:, self.nominal]
        return values

    def gaps(self, left: Points, right: Points) -> Points:
        delta = np.abs(left - right)
        delta[..., self.nominal] = delta[..., self.nominal] != 0
        return delta

    def spread(self, total: int) -> float:
        """Squared factor between numeric-projection and full maximin distances.

        A nominal mismatch adds 1 to the squared distance, far more than the
        typical nearest-neighbor squared distance, so plain maximin spreads
        points only within each nominal-level combination (slice) and allows
        points in different slices to coincide in the numeric columns. As in
        the optimal sliced LHD criterion of Ba, Myers & Brenneman (2015,
        *Technometrics* 57(4), 479-487), the numeric projection of the whole
        design should stay space-filling too. With ``T`` slices, ``p``
        numeric columns, and ``total`` points, the numeric projection holds
        about ``min(T, total)`` times as many points as a slice, so its
        nearest-neighbor distances scale down by ``min(T, total) ** (1/p)``.
        Each candidate is scored by ``min(D2, spread * N2)``, where ``D2`` is
        the squared mixed distance, ``N2`` is the squared distance over
        numeric columns, and
        ``spread = (SLICE_ALLOWANCE * min(T, total) ** (1/p)) ** 2``.
        """
        if not self.split:
            return math.inf
        slices = 1
        for p in self.space.parameters:
            if isinstance(p, (Boolean, Categorical)):
                slices = min(slices * _count(p), max(total, 1))
        ratio = SLICE_ALLOWANCE * slices ** (1 / int((~self.nominal).sum()))
        return float(ratio * ratio)

    def logs(self, gaps: Points) -> Points:
        with np.errstate(divide="ignore"):
            return np.asarray(-2 * np.log(gaps + self.offset).sum(axis=-1))

    def scores(
        self, pool: Points, fixed: Points, maxpro: bool
    ) -> tuple[Points, Points, Points]:
        """Nearest squared full and numeric distances and log MaxPro sums."""
        nearest = np.full(len(pool), np.inf)
        numeric = np.full(len(pool), np.inf)
        logs = np.full(len(pool), -np.inf)
        width = min(len(pool), self.block)
        height = max(1, self.block // width)
        for i in range(0, len(pool), width):
            rows = slice(i, i + width)
            for j in range(0, len(fixed), height):
                gaps = self.gaps(pool[rows, None], fixed[None, j : j + height])
                squares = gaps**2
                nearest[rows] = np.minimum(
                    nearest[rows], squares.sum(axis=-1).min(axis=1)
                )
                if self.split:
                    numeric[rows] = np.minimum(
                        numeric[rows],
                        squares[..., ~self.nominal].sum(axis=-1).min(axis=1),
                    )
                if maxpro:
                    logs[rows] = np.logaddexp(
                        logs[rows], np.logaddexp.reduce(self.logs(gaps), axis=1)
                    )
        return nearest, numeric, logs

    def pairs(
        self, points: Points, start: int
    ) -> Iterator[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], Points]]:
        """Visit lower triangular blocks, dropping fixed-fixed pairs."""
        width = math.isqrt(self.block)
        for i in range(start, len(points), width):
            for j in range(0, min(len(points), i + width), width):
                a, b = np.tril_indices(
                    min(width, len(points) - i), i - j - 1, min(width, len(points) - j)
                )
                if len(a):
                    a += i
                    b += j
                    yield a, b, self.gaps(points[a], points[b])

    def objective(
        self, points: Points, start: int, *, gradient: bool = False
    ) -> tuple[float, Points]:
        """Log criterion and optional derivatives for free continuous components."""
        n, d = points.shape
        total = -math.inf
        grad = np.zeros_like(points)
        for a, b, gaps in self.pairs(points, start):
            terms = self.logs(gaps)
            updated = float(np.logaddexp(total, np.logaddexp.reduce(terms)))
            if not math.isfinite(updated):
                return math.inf, grad[start:, self.continuous]
            if gradient:
                grad *= math.exp(total - updated)
                diff = points[a] - points[b]
                weights = (-2 / d) * np.exp(terms - updated)
                contribution = np.divide(
                    weights[:, None],
                    diff,
                    where=self.continuous,
                    out=np.zeros_like(diff),
                )
                np.add.at(grad, a, contribution)
                np.subtract.at(grad, b, contribution)
            total = updated
        count = (n - start) * (n + start - 1) // 2
        return (total - math.log(count)) / d, grad[start:, self.continuous]


def probes(space: Space, *, constrained: bool = False) -> Iterator[Points]:
    """Enumerate small products or stream original values and codes."""
    count = covering.MAX_TESTED_PROBES if constrained else covering.PROBE_COUNT
    size = capacity(space)
    rows = covering._batch_rows(space.n_dim)
    if size is not None and size <= covering.PROBE_COUNT:
        for i in range(0, size, rows):
            yield decode_ids(space, range(i, min(size, i + rows)))
        return
    rng = covering._probe_generator()
    engine = (
        qmc.Sobol(space.n_dim, rng=rng)
        if space.n_dim <= covering.SOBOL_MAX_DIM
        else None
    )
    for i in range(0, count, rows):
        n = min(rows, count - i)
        if engine is None:
            yield from_grid(space, rng.random((n, space.n_dim)), 53, rng)
        else:
            yield from_grid(space, engine.random(n), 30, rng)


def report(space: Space, points: Points, batches: Iterator[Points]) -> QualityReport:
    """Measure validated rows against batches of original values and codes."""
    geometry = Geometry(space)
    values = geometry.encode(points)
    n, d = values.shape
    radius = max(
        float(geometry.scores(geometry.encode(batch), values, False)[0].max())
        for batch in batches
    )
    nearest = projection = numeric = math.inf
    total = -math.inf
    for _, _, gaps in geometry.pairs(values, 0):
        squares = gaps**2
        nearest = min(nearest, float(squares.sum(axis=1).min()))
        if geometry.split:
            numeric = min(
                numeric, float(squares[:, ~geometry.nominal].sum(axis=1).min())
            )
        if d >= 2:
            # For each pair of rows only its two smallest gaps can win.
            projection = min(
                projection,
                float(np.partition(squares, 1, axis=1)[:, :2].sum(axis=1).min()),
            )
        total = float(np.logaddexp(total, np.logaddexp.reduce(geometry.logs(gaps))))
    with np.errstate(over="ignore"):
        psi = (
            float(np.exp((total - math.log(n * (n - 1) // 2)) / d)) if n >= 2 else None
        )
    return QualityReport(
        n,
        d,
        None,
        math.sqrt(nearest) if n >= 2 else None,
        math.sqrt(radius),
        math.sqrt(projection) if n >= 2 and d >= 2 else None,
        psi,
        numeric_min_distance=math.sqrt(numeric) if geometry.split and n >= 2 else None,
    )
