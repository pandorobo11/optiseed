r"""Maximum projection (MaxPro) criterion.

The criterion of Joseph, Gul and Ba (2015), eq. (5), for ``n`` points in
``p`` dimensions is

.. math::

    \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
        \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}.

It is computed in the log domain with log-sum-exp, which avoids overflow when
points are close in some coordinate. ``psi`` is infinite when a pair of
points shares any coordinate.

References
----------
Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371-380.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from optiseed.core.validation import validate_unit_points


def maxpro_criterion(points: npt.ArrayLike) -> float | None:
    """Return the MaxPro criterion ``psi`` of points in the unit cube.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]``.

    Returns
    -------
    float or None
        ``psi`` (lower is better); ``inf`` when two points share a coordinate
        and ``None`` when ``n_samples < 2``.

    Raises
    ------
    ValueError
        If ``points`` is not a valid unit-cube point set.

    Examples
    --------
    >>> round(maxpro_criterion([[0.0, 0.0], [0.5, 0.5]]), 12)
    4.0
    >>> maxpro_criterion([[0.0, 0.0], [0.5, 0.0]])
    inf
    """
    unit = validate_unit_points(points)
    if unit.shape[0] < 2:
        return None
    log_value = log_maxpro_criterion(unit)
    if log_value > math.log(np.finfo(np.float64).max):
        return math.inf
    return math.exp(log_value)


def log_maxpro_criterion(points: npt.NDArray[np.float64]) -> float:
    """Return ``log(psi)`` for a validated point set (no input checks).

    Parameters
    ----------
    points : numpy.ndarray
        Points of shape ``(n_samples, n_dim)`` with ``n_samples >= 2``.

    Returns
    -------
    float
        ``log(psi)``; ``inf`` when two points share a coordinate.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> round(math.exp(log_maxpro_criterion(np.array([[0.0], [0.5], [1.0]]))), 12)
    3.0
    """
    n_samples, n_dim = points.shape
    first, second = np.triu_indices(n_samples, k=1)
    differences = np.abs(points[first] - points[second])
    if np.any(differences == 0.0):
        return math.inf
    # 2 * log|d| rather than log(d**2): squaring underflows for tiny gaps.
    log_products = 2.0 * np.sum(np.log(differences), axis=1)
    return float((logsumexp(-log_products) - math.log(log_products.size)) / n_dim)


def log_maxpro_value_and_gradient(
    points: npt.NDArray[np.float64],
) -> tuple[float, npt.NDArray[np.float64]]:
    r"""Return ``log(psi)`` and its gradient with respect to every coordinate.

    Parameters
    ----------
    points : numpy.ndarray
        Points of shape ``(n_samples, n_dim)`` with ``n_samples >= 2``.

    Returns
    -------
    value : float
        ``log(psi)``; ``inf`` when two points share a coordinate.
    gradient : numpy.ndarray
        Array of the same shape as ``points``. All zeros when ``value`` is
        infinite.

    Notes
    -----
    With ``t_ij = -sum_k log((x_ik - x_jk)^2)`` and pair weights
    ``w_ij = softmax(t)_ij`` over the pairs ``i < j``,

    .. math::

        \frac{\partial \log \psi}{\partial x_{ik}}
        = -\frac{2}{p} \sum_{j \ne i} \frac{w_{ij}}{x_{ik} - x_{jk}}.

    Examples
    --------
    >>> import numpy as np
    >>> value, gradient = log_maxpro_value_and_gradient(np.array([[0.2], [0.6]]))
    >>> gradient.shape
    (2, 1)
    """
    n_samples, n_dim = points.shape
    differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    off_diagonal = ~np.eye(n_samples, dtype=bool)
    if np.any(differences[off_diagonal] == 0.0):
        return math.inf, np.zeros_like(points)
    differences[~off_diagonal] = 1.0
    terms = -2.0 * np.sum(np.log(np.abs(differences)), axis=2)
    first, second = np.triu_indices(n_samples, k=1)
    log_sum = float(logsumexp(terms[first, second]))
    weights = np.exp(terms - log_sum)
    weights[~off_diagonal] = 0.0
    gradient = (-2.0 / n_dim) * np.sum(weights[:, :, np.newaxis] / differences, axis=1)
    value = (log_sum - math.log(first.size)) / n_dim
    return value, gradient
