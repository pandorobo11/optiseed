"""Centered L2 discrepancy."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core.validation import validate_unit_points


def centered_discrepancy(points: npt.ArrayLike) -> float:
    """Return the centered L2 discrepancy of points in the unit cube.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]``.

    Returns
    -------
    float
        ``scipy.stats.qmc.discrepancy(points, method="CD")``, the squared
        centered discrepancy of Hickernell (1998). Lower is more uniform. The
        value depends on ``n_dim``.

    Raises
    ------
    ValueError
        If ``points`` is not a valid unit-cube point set.

    Examples
    --------
    >>> round(centered_discrepancy([[0.25], [0.75]]), 6)
    0.020833
    """
    return _centered_discrepancy(validate_unit_points(points))


def _centered_discrepancy(unit: npt.NDArray[np.float64]) -> float:
    """Compute the metric on validated unit-cube points."""
    return float(qmc.discrepancy(unit, method="CD"))
