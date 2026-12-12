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


def log_maxpro_criterion(points: npt.NDArray[np.float64], n_fixed: int = 0) -> float:
    """Return ``log(psi)`` for a validated point set (no input checks).

    Parameters
    ----------
    points : numpy.ndarray
        Points of shape ``(n_samples, n_dim)`` with ``n_samples >= 2``.
    n_fixed : int, optional
        Number of leading rows that are held fixed. Pairs of two fixed rows
        are left out of the sum (and of the pair count), because they do not
        depend on the remaining rows; ``0`` (the default) gives ``psi`` of
        the whole set. Requires ``n_fixed < n_samples``.

    Returns
    -------
    float
        ``log(psi)`` over the included pairs; ``inf`` when an included pair
        shares a coordinate.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> round(math.exp(log_maxpro_criterion(np.array([[0.0], [0.5], [1.0]]))), 12)
    3.0

    Coincident fixed rows do not make the restricted criterion infinite:

    >>> points = np.array([[0.0], [0.0], [0.5]])
    >>> log_maxpro_criterion(points)
    inf
    >>> round(math.exp(log_maxpro_criterion(points, n_fixed=2)), 12)
    4.0
    """
    n_samples, n_dim = points.shape
    first, second = np.triu_indices(n_samples, k=1)
    if n_fixed > 0:
        # With first < second, a pair involves a free row iff second does.
        free_pairs = second >= n_fixed
        first, second = first[free_pairs], second[free_pairs]
    differences = np.abs(points[first] - points[second])
    if np.any(differences == 0.0):
        return math.inf
    # 2 * log|d| rather than log(d**2): squaring underflows for tiny gaps.
    log_products = 2.0 * np.sum(np.log(differences), axis=1)
    return float((logsumexp(-log_products) - math.log(log_products.size)) / n_dim)


def log_maxpro_value_and_gradient(
    points: npt.NDArray[np.float64], n_fixed: int = 0
) -> tuple[float, npt.NDArray[np.float64]]:
    r"""Return ``log(psi)`` and its gradient with respect to every coordinate.

    Parameters
    ----------
    points : numpy.ndarray
        Points of shape ``(n_samples, n_dim)`` with ``n_samples >= 2``.
    n_fixed : int, optional
        Number of leading fixed rows whose mutual pairs are left out, as in
        :func:`log_maxpro_criterion`.

    Returns
    -------
    value : float
        ``log(psi)`` over the included pairs; ``inf`` when an included pair
        shares a coordinate.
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
    included = ~np.eye(n_samples, dtype=bool)
    if n_fixed > 0:
        included[:n_fixed, :n_fixed] = False
    if np.any(differences[included] == 0.0):
        return math.inf, np.zeros_like(points)
    differences[~included] = 1.0
    terms = -2.0 * np.sum(np.log(np.abs(differences)), axis=2)
    first, second = np.triu_indices(n_samples, k=1)
    if n_fixed > 0:
        free_pairs = second >= n_fixed
        first, second = first[free_pairs], second[free_pairs]
    log_sum = float(logsumexp(terms[first, second]))
    weights = np.exp(terms - log_sum)
    weights[~included] = 0.0
    gradient = (-2.0 / n_dim) * np.sum(weights[:, :, np.newaxis] / differences, axis=1)
    value = (log_sum - math.log(first.size)) / n_dim
    return value, gradient
