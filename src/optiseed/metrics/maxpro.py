r"""Maximum projection (MaxPro) criterion.

The criterion of Joseph, Gul and Ba (2015), eq. (5), for ``n`` points in
``p`` dimensions is

.. math::

    \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
        \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}.

It is computed in the log domain with log-sum-exp, which avoids overflow when
points are close in some coordinate. ``psi`` is infinite when a pair of
points shares any coordinate.

For augmentation, :func:`log_maxpro_augment_criterion` and
:func:`log_maxpro_augment_value_and_gradient` evaluate the criterion over the
pairs that involve at least one free (new) point, leaving out the pairs of
two fixed (existing) points. They work on the ``(n_free, n_fixed + n_free)``
block of pair terms only, so their memory is
``O(n_free * (n_fixed + n_free))`` plus a bounded difference block, never
``O((n_fixed + n_free)**2)``.

References
----------
Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371-380.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from optiseed.core.validation import validate_unit_points

_BLOCK_ELEMENTS: Final[int] = 1 << 18
"""Maximum number of entries of a coordinate-difference block (2 MiB)."""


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


def free_log_products(
    fixed: npt.NDArray[np.float64], free: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the log pair products between the free rows and all rows.

    Parameters
    ----------
    fixed : numpy.ndarray
        Fixed points of shape ``(n_fixed, n_dim)``.
    free : numpy.ndarray
        Free points of shape ``(n_free, n_dim)`` with ``n_free >= 1``.

    Returns
    -------
    numpy.ndarray
        Array ``L`` of shape ``(n_free, n_fixed + n_free)`` with
        ``L[i, j] = sum_k 2 log|free[i, k] - other[j, k]|``, where ``other``
        is ``fixed`` followed by ``free``. ``L[i, n_fixed + i]`` (a free row
        paired with itself) is ``+inf``; an entry is ``-inf`` when the pair
        shares a coordinate. The coordinate differences are formed in blocks
        of at most ``_BLOCK_ELEMENTS`` entries.

    Examples
    --------
    >>> import numpy as np
    >>> free_log_products(np.array([[0.0]]), np.array([[0.5]])).round(6)
    array([[-1.386294,        inf]])
    """
    n_free, n_dim = free.shape
    n_fixed = fixed.shape[0]
    others = np.concatenate((fixed, free))
    log_products = np.empty((n_free, others.shape[0]))
    step = max(1, _BLOCK_ELEMENTS // (n_free * n_dim))
    with np.errstate(divide="ignore"):
        for start in range(0, others.shape[0], step):
            block = others[start : start + step]
            differences = np.abs(free[:, np.newaxis, :] - block[np.newaxis, :, :])
            log_products[:, start : start + block.shape[0]] = 2.0 * np.sum(
                np.log(differences), axis=2
            )
    rows = np.arange(n_free)
    log_products[rows, n_fixed + rows] = np.inf
    return log_products


def augment_log_sum(log_products: npt.NDArray[np.float64], n_fixed: int) -> float:
    """Return ``log`` of the sum of the pair terms over the free pairs.

    Parameters
    ----------
    log_products : numpy.ndarray
        Output of :func:`free_log_products` without ``-inf`` entries.
    n_fixed : int
        Number of fixed rows.

    Returns
    -------
    float
        ``log(sum_pairs 1 / prod_k (x_ik - x_jk)^2)`` over the pairs that
        involve at least one free row. Every free-free pair appears twice in
        ``log_products`` and is counted once.

    Examples
    --------
    >>> import numpy as np
    >>> products = free_log_products(np.array([[0.0]]), np.array([[0.5]]))
    >>> round(float(np.exp(augment_log_sum(products, 1))), 12)
    4.0
    """
    cross = float(logsumexp(-log_products[:, :n_fixed])) if n_fixed else -math.inf
    if log_products.shape[0] < 2:
        return cross
    inner = float(logsumexp(-log_products[:, n_fixed:])) - math.log(2.0)
    return float(np.logaddexp(cross, inner))


def augment_pair_count(n_fixed: int, n_free: int) -> int:
    """Return the number of pairs that involve at least one free row.

    Parameters
    ----------
    n_fixed : int
        Number of fixed rows.
    n_free : int
        Number of free rows.

    Returns
    -------
    int
        ``n_free * n_fixed + n_free * (n_free - 1) / 2``.

    Examples
    --------
    >>> augment_pair_count(3, 2)
    7
    """
    return n_free * n_fixed + n_free * (n_free - 1) // 2


def log_maxpro_augment_criterion(
    fixed: npt.NDArray[np.float64], free: npt.NDArray[np.float64]
) -> float:
    """Return ``log(psi)`` over the pairs that involve a free point.

    Pairs of two fixed points are left out of the sum and of the pair count:
    they do not depend on the free points, and leaving them out keeps the
    value finite when fixed points share a coordinate.

    Parameters
    ----------
    fixed : numpy.ndarray
        Fixed points of shape ``(n_fixed, n_dim)``.
    free : numpy.ndarray
        Free points of shape ``(n_free, n_dim)``, with at least one pair
        (``n_fixed + n_free >= 2`` and ``n_free >= 1``).

    Returns
    -------
    float
        ``log(psi)`` over the included pairs; ``inf`` when an included pair
        shares a coordinate.

    Examples
    --------
    >>> import math
    >>> import numpy as np
    >>> fixed = np.array([[0.0], [0.0]])
    >>> round(math.exp(log_maxpro_augment_criterion(fixed, np.array([[0.5]]))), 12)
    4.0
    """
    n_free, n_dim = free.shape
    log_products = free_log_products(fixed, free)
    if np.any(np.isneginf(log_products)):
        return math.inf
    log_sum = augment_log_sum(log_products, fixed.shape[0])
    pairs = augment_pair_count(fixed.shape[0], n_free)
    return float((log_sum - math.log(pairs)) / n_dim)


def log_maxpro_augment_value_and_gradient(
    fixed: npt.NDArray[np.float64], free: npt.NDArray[np.float64]
) -> tuple[float, npt.NDArray[np.float64]]:
    """Return :func:`log_maxpro_augment_criterion` and its free-point gradient.

    Parameters
    ----------
    fixed : numpy.ndarray
        Fixed points of shape ``(n_fixed, n_dim)``.
    free : numpy.ndarray
        Free points of shape ``(n_free, n_dim)``, as in
        :func:`log_maxpro_augment_criterion`.

    Returns
    -------
    value : float
        ``log(psi)`` over the included pairs; ``inf`` when an included pair
        shares a coordinate.
    gradient : numpy.ndarray
        Gradient with respect to ``free``, same shape as ``free``. All zeros
        when ``value`` is infinite.

    Notes
    -----
    The gradient is the formula of :func:`log_maxpro_value_and_gradient`
    restricted to the free rows; every pair that involves free row ``i``
    contributes to row ``i``.

    Examples
    --------
    >>> import numpy as np
    >>> value, gradient = log_maxpro_augment_value_and_gradient(
    ...     np.array([[0.2]]), np.array([[0.6]]))
    >>> gradient.shape
    (1, 1)
    """
    n_free, n_dim = free.shape
    n_fixed = fixed.shape[0]
    log_products = free_log_products(fixed, free)
    if np.any(np.isneginf(log_products)):
        return math.inf, np.zeros_like(free)
    log_sum = augment_log_sum(log_products, n_fixed)
    weights = np.exp(-log_products - log_sum)
    others = np.concatenate((fixed, free))
    gradient = np.zeros_like(free)
    rows = np.arange(n_free)
    step = max(1, _BLOCK_ELEMENTS // (n_free * n_dim))
    for start in range(0, others.shape[0], step):
        block = others[start : start + step]
        differences = free[:, np.newaxis, :] - block[np.newaxis, :, :]
        # A free row paired with itself has weight 0; avoid 0 / 0 there.
        local = n_fixed + rows - start
        inside = (local >= 0) & (local < block.shape[0])
        differences[rows[inside], local[inside]] = 1.0
        gradient += np.sum(
            weights[:, start : start + block.shape[0], np.newaxis] / differences,
            axis=1,
        )
    gradient *= -2.0 / n_dim
    value = (log_sum - math.log(augment_pair_count(n_fixed, n_free))) / n_dim
    return value, gradient
