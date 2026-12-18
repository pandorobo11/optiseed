r"""Covering radius (fill distance) of a point set in the unit cube.

The covering radius of a design :math:`D = \{p_1, \dots, p_n\}` is

.. math::

    h(D) = \max_{x \in [0, 1]^d} \min_{1 \le i \le n} \lVert x - p_i \rVert_2,

the radius of the largest empty ball centered in the cube, also called the fill
distance or the minimax-distance criterion (Johnson, Moore and Ylvisaker,
1990; Pronzato and Müller, 2012). Lower is better.

The maximum over the whole cube has no cheap closed form, so
:func:`covering_radius` evaluates the inner minimum on a fixed probe set and
returns the largest value. Because every probe lies in the cube, the result is
a lower bound of :math:`h(D)` (up to floating-point rounding). Its accuracy can
degrade as the dimension grows: a fixed number of probes covers a
high-dimensional cube ever more sparsely, so the gap to the true covering
radius can widen.

Probe set
---------
The probes are

* the first :data:`PROBE_COUNT` points of a *scrambled* Sobol' sequence
  (:class:`scipy.stats.qmc.Sobol`) whose scrambling generator is
  ``numpy.random.Generator(numpy.random.PCG64(SeedSequence(PROBE_ENTROPY)))``,
  or, when ``n_dim`` exceeds :data:`SOBOL_MAX_DIM`, :data:`PROBE_COUNT`
  uniform points drawn from that same generator; plus
* the ``2**n_dim`` corners of the cube when ``n_dim <= MAX_CORNER_DIM``.

The probes must not coincide with a design that optiseed can generate,
otherwise every probe would be a design point and the estimate would collapse
to zero. An unscrambled Sobol' sequence is exactly what
``sample(..., "sobol", config=SobolConfig(scramble=False))`` returns, so it is
not used. Optiseed seeds are integers in ``[0, 2**63)`` and every sampler
builds its generator from ``PCG64(seed)``, that is, from a ``SeedSequence``
with at most two 32-bit words of entropy. :data:`PROBE_ENTROPY` is a 128-bit
constant (``>= 2**64``), so no user seed reproduces the probe generator.
This rules out the systematic collapse; isolated probe coordinates may still
coincide with design coordinates by chance.

The probe set depends only on ``n_dim`` and is fixed for given NumPy and SciPy
versions, the same reproducibility guarantee as the samplers themselves.

References
----------
Johnson, M. E., Moore, L. M., & Ylvisaker, D. (1990). Minimax and maximin
distance designs. *Journal of Statistical Planning and Inference*, 26(2),
131-148.

Pronzato, L., & Müller, W. G. (2012). Design of computer experiments: space
filling and beyond. *Statistics and Computing*, 22(3), 681-701.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from optiseed.core._mixed import Points
from optiseed.core.constraint import _constraint_mask, _Predicate
from optiseed.core.space import Space
from optiseed.core.validation import validate_unit_points

PROBE_COUNT: Final[int] = 2**14
"""Number of Sobol' (or uniform) probe points, ``2**14 = 16384``."""

MAX_TESTED_PROBES: Final[int] = 2**20
"""Maximum stream rows tested under a constraint, excluding cube corners."""

MAX_CORNER_DIM: Final[int] = 10
"""Largest dimension whose ``2**n_dim`` cube corners are added to the probes.

Corners are often where the largest empty ball lies. Up to ten dimensions
they add at most 1024 probes; above that they are omitted.
"""

PROBE_ENTROPY: Final[int] = 0x6F70_7469_7365_6564_2D63_6F76_6572_696E
"""Fixed 128-bit ``SeedSequence`` entropy of the probe generator.

It is the ASCII text ``"optiseed-coverin"`` read as a big-endian integer. It
is at least ``2**64`` and therefore differs from every optiseed seed, which
lies in ``[0, 2**63)``.
"""

SOBOL_MAX_DIM: Final[int] = int(qmc.Sobol.MAXDIM)
"""Largest dimension supported by :class:`scipy.stats.qmc.Sobol` (21201).

Above it the Sobol' probes are replaced by uniform probes from the same fixed
generator.
"""

PROBE_BATCH_ELEMENTS: Final[int] = 2**20
"""Target bound on ``rows * n_dim`` of one probe batch (8 MiB of float64).

Probes are generated and queried in batches of at most 1024 rows and at
least one row, so one batch holds at most ``max(2**20, n_dim)`` elements and
memory stays bounded in high dimensions (SciPy's own scrambling workspace is
not included in this bound).
"""

_MAX_BATCH_ROWS: Final[int] = 1024


def covering_radius(points: npt.ArrayLike) -> float:
    """Return a lower-bound estimate of the covering radius in the unit cube.

    The estimate is the largest Euclidean distance from a probe point to its
    nearest design point. The probes are the first ``PROBE_COUNT`` points of
    a scrambled Sobol' sequence with a fixed scrambling generator (uniform
    points from that generator when ``n_dim > SOBOL_MAX_DIM``) plus, when
    ``n_dim <= MAX_CORNER_DIM``, the ``2**n_dim`` corners of the cube; see
    the module documentation. The probe set depends only on ``n_dim``, so
    the result is deterministic for given NumPy and SciPy versions.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]`` and
        ``n_samples >= 1``.

    Returns
    -------
    float
        Estimated covering radius (lower is better). It does not exceed the
        true covering radius, up to floating-point rounding; the gap can grow
        with ``n_dim``.

    Raises
    ------
    ValueError
        If ``points`` is not a valid unit-cube point set.

    Examples
    --------
    >>> covering_radius([[0.25], [0.75]])
    0.25
    >>> round(covering_radius([[0.5, 0.5]]), 12)
    0.707106781187
    """
    unit = validate_unit_points(points)
    return _covering_radius(unit, _probe_batches(unit.shape[1]))


def _covering_radius(unit: Points, batches: Iterator[Points]) -> float:
    """Compute the metric on validated unit-cube points."""
    if unit.shape[1] >= 10:
        return _blocked_radius(unit, batches)
    tree = KDTree(unit)
    largest = 0.0
    for batch in batches:
        distances, _ = tree.query(batch)
        largest = max(largest, float(np.max(distances)))
    return largest


def _blocked_radius(unit: Points, batches: Iterator[Points]) -> float:
    """Screen probes by dot products, then refine the maximum directly."""
    n, d = unit.shape
    # Each probe batch has at most 1024 rows, so even for large designs
    # the largest matrix product or cdist result occupies at most 8 MiB.
    columns = 1024
    half_norms = 0.5 * np.einsum("ij,ij->i", unit, unit)
    # Unit-cube dot products are <= d, with O(d * eps) relative error.
    # Allow for errors in both norms, the product and both competing probes.
    slack = 16 * np.finfo(np.float64).eps * d**2
    largest = 0.0
    for probes in batches:
        best = np.full(len(probes), -np.inf)
        for start in range(0, n, columns):
            block = slice(start, start + columns)
            scores = probes @ unit[block].T
            scores -= half_norms[block]
            np.maximum(best, scores.max(axis=1), out=best)
            del scores  # Release this tile before allocating the next.
        squared = np.einsum("ij,ij->i", probes, probes) - 2.0 * best
        np.maximum(squared, 0.0, out=squared)

        # Subtraction can lose all precision near coincident points. Only
        # probes within rounding error of the maximum can set the radius.
        contenders = probes[squared >= squared.max() - slack]
        nearest = np.full(len(contenders), np.inf)
        for start in range(0, n, columns):
            points = unit[start : start + columns]
            distances = cdist(contenders, points, "sqeuclidean").min(axis=1)
            np.minimum(nearest, distances, out=nearest)
        largest = max(largest, float(nearest.max()))
    return math.sqrt(largest)


def _batch_rows(n_dim: int) -> int:
    """Return the power-of-two row count of a probe batch in ``n_dim``."""
    rows = max(1, min(_MAX_BATCH_ROWS, PROBE_BATCH_ELEMENTS // n_dim))
    return 1 << (rows.bit_length() - 1)


def _probe_generator() -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(PROBE_ENTROPY)))


def _probe_batches(n_dim: int) -> Iterator[npt.NDArray[np.float64]]:
    """Yield the probe set of ``n_dim`` dimensions in bounded batches."""
    yield from _stream(n_dim, PROBE_COUNT)
    yield from _corners(n_dim)


def _stream(n_dim: int, count: int) -> Iterator[Points]:
    rows = _batch_rows(n_dim)
    rng = _probe_generator()
    if n_dim <= SOBOL_MAX_DIM:
        sobol = qmc.Sobol(n_dim, scramble=True, rng=rng)
        for start in range(0, count, rows):
            yield sobol.random(min(rows, count - start))
    else:
        for start in range(0, count, rows):
            yield rng.random((min(rows, count - start), n_dim))


def _corners(n_dim: int) -> Iterator[Points]:
    if n_dim <= MAX_CORNER_DIM:
        yield ((np.arange(2**n_dim)[:, np.newaxis] >> np.arange(n_dim)) & 1).astype(
            np.float64
        )


def _batches(points: Points) -> Iterator[Points]:
    rows = _batch_rows(points.shape[1])
    for start in range(0, len(points), rows):
        yield points[start : start + rows]


class _ProbeFilter:
    """Count decisions over complete stream batches, excluding extra corners."""

    def __init__(self, space: Space, predicate: _Predicate):
        self.space = space
        self.predicate = predicate
        self.tested = self.accepted = 0

    def _keep(self, batch: Points) -> Points:
        if self.space._mixed:
            return batch[_constraint_mask(self.predicate, batch)]
        # Measure the accepted points where the predicate saw them: mapping to
        # original values rounds, which matters for narrow ranges with large
        # offsets, so normalize the tested values back instead of reusing the
        # pre-rounding unit coordinates.
        original = self.space.from_unit_cube(batch)
        accepted = original[_constraint_mask(self.predicate, original)]
        return self.space._to_unit_cube(accepted)

    def filter(self, stream: Iterator[Points]) -> Iterator[Points]:
        found = False
        for batch in stream:
            kept = self._keep(batch)
            remaining = PROBE_COUNT - self.accepted
            self.tested += len(batch)
            self.accepted += len(kept)
            if len(kept):
                found = True
                yield kept[:remaining]
                if self.accepted >= PROBE_COUNT:
                    break
        if not self.space._mixed:
            for corners in _corners(self.space.n_dim):
                kept = self._keep(corners)
                if len(kept):
                    found = True
                    yield kept
        if not found:
            raise ValueError(
                "expected at least one feasible probe, got none. "
                "Supply reference_points for a finite region."
            )
