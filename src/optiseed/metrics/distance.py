"""Minimum pairwise distance."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist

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
    unit = validate_unit_points(points)
    if unit.shape[0] < 2:
        return None
    return float(np.min(pdist(unit)))
