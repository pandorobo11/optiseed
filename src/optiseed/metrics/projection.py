"""Minimum pairwise distance over two-dimensional projections."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import numpy.typing as npt

from optiseed.core.validation import validate_unit_points
from optiseed.metrics.distance import _closest_pair


def projection_2d_min_distance(points: npt.ArrayLike) -> float | None:
    """Return the smallest pairwise distance over all 2-D projections.

    Each pair of dimensions ``(k, l)`` with ``k < l`` defines a projection of
    the points onto a plane; the result is the minimum over all projections
    of the minimum pairwise Euclidean distance within that projection.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]``.

    Returns
    -------
    float or None
        The minimum projected distance, or ``None`` when ``n_dim < 2`` or
        ``n_samples < 2``.

    Raises
    ------
    ValueError
        If ``points`` is not a valid unit-cube point set.

    Examples
    --------
    >>> projection_2d_min_distance([[0.0, 0.0, 0.0], [0.3, 0.4, 1.0]])
    0.5
    """
    return _projection_2d_min_distance(validate_unit_points(points))


def _projection_2d_min_distance(unit: npt.NDArray[np.float64]) -> float | None:
    """Compute the metric on validated unit-cube points."""
    n_samples, n_dim = unit.shape
    if n_samples < 2 or n_dim < 2:
        return None
    return min(
        _closest_pair(unit[:, [first, second]])
        for first, second in combinations(range(n_dim), 2)
    )
