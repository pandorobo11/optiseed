"""Minimum pairwise distance."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist, pdist

from optiseed.core.validation import validate_unit_points


def min_distance(points: npt.ArrayLike) -> float | None:
    """Return the smallest Euclidean distance between two points.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]``.

    Returns
    -------
    float or None
        The minimum pairwise distance (``0.0`` if a point is repeated), or
        ``None`` when ``n_samples < 2``.

    Raises
    ------
    ValueError
        If ``points`` is not a valid unit-cube point set.

    Examples
    --------
    >>> min_distance([[0.0, 0.0], [0.3, 0.4], [1.0, 1.0]])
    0.5
    """
    return _min_distance(validate_unit_points(points))


def _min_distance(unit: npt.NDArray[np.float64]) -> float | None:
    """Compute the metric on validated unit-cube points."""
    if unit.shape[0] < 2:
        return None
    return _closest_pair(unit)


def _closest_pair(unit: npt.NDArray[np.float64]) -> float:
    """Return the minimum distance among at least two validated points."""
    n, d = unit.shape
    # Tree construction dominates for small designs. In higher dimensions
    # poor pruning makes a blocked upper triangle faster than tree queries.
    if n < 1536:
        return math.sqrt(float(pdist(unit, "sqeuclidean").min()))
    if d <= 6:
        # Skip only the point itself. A duplicate is still at distance zero.
        distances, _ = KDTree(unit).query(unit, k=[2])
        return float(distances.min())

    side = 1024  # At most 8 MiB of squared distances per tile.
    best = math.inf
    for start in range(0, n, side):
        block = unit[start : start + side]
        within = pdist(block, "sqeuclidean").min(initial=math.inf)
        best = min(best, float(within))
        for other in range(start + side, n, side):
            tile = unit[other : other + side]
            best = min(best, float(cdist(block, tile, "sqeuclidean").min()))
        if best == 0.0:
            break
    return math.sqrt(best)
