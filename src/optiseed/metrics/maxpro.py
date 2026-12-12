r"""Maximum projection (MaxPro) criterion.

The criterion of Joseph, Gul and Ba (2015), eq. (5), for ``n`` points in
``p`` dimensions is

.. math::

    \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
        \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}.

It is computed in the log domain with log-sum-exp, which avoids overflow when
points are close in some coordinate. ``psi`` is infinite when a pair of
points shares any coordinate.

For a full design, pair terms are reduced in bounded blocks. The criterion
uses constant working space beyond the validated input. The gradient adds
only its (n, p) output. If the differences do not fit in one block,
the gradient recomputes pair terms after finding the log normalizer.

For augmentation, :func:`log_maxpro_augment_criterion` and
:func:`log_maxpro_augment_value_and_gradient` evaluate the criterion over the
pairs that involve at least one free (new) point, leaving out the pairs of
two fixed (existing) points. The criterion streams large designs in bounded
blocks. The gradient uses the ``(n_free, n_fixed + n_free)`` block of pair
terms, so its memory is
``O(n_free * (n_fixed + n_free))`` plus a bounded difference block, never
``O((n_fixed + n_free)**2)``.

References
----------
Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371-380.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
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
    return float((_pair_log_sum(points) - math.log(math.comb(n_samples, 2))) / n_dim)


def _triangle_terms(
    points: npt.NDArray[np.float64],
    first: npt.NDArray[np.intp],
    second: npt.NDArray[np.intp],
) -> npt.NDArray[np.float64]:
    """Evaluate one bounded upper triangle in the original pair order."""
    gaps = points[first] - points[second]
    np.abs(gaps, out=gaps)
    if gaps.min() == 0.0:
        return np.array([math.inf])
    np.log(gaps, out=gaps)
    return -2.0 * gaps.sum(axis=1)


def _differences(
    points: npt.NDArray[np.float64], rows: slice, cols: slice
) -> Iterator[tuple[slice, npt.NDArray[np.float64]]]:
    """Split coordinates too if even one pair exceeds the block budget."""
    for k in range(0, points.shape[1], _BLOCK_ELEMENTS):
        dims = slice(k, k + _BLOCK_ELEMENTS)
        gaps = points[rows, None, dims] - points[None, cols, dims]
        if rows == cols:
            diagonal = np.arange(len(gaps))
            gaps[diagonal, diagonal] = 1.0
        yield dims, gaps


def _pair_blocks(
    points: npt.NDArray[np.float64],
    n_fixed: int = 0,
) -> Iterator[tuple[slice, slice, npt.NDArray[np.float64]]]:
    """Yield upper-triangle tiles of negative log products, excluding self pairs."""
    n, p = points.shape
    side = max(1, math.isqrt(_BLOCK_ELEMENTS // p))
    # Align a tile boundary with the first free row. Fixed rows only
    # interact with free columns, even when the fixed prefix is very long.
    for i in range(n_fixed - math.ceil(n_fixed / side) * side, n, side):
        rows = slice(max(i, 0), i + side)
        for j in range(max(i, n_fixed), n, side):
            cols = slice(j, j + side)
            if i == j and len(points[rows]) == 1:
                continue
            terms = np.zeros((len(points[rows]), len(points[cols])))
            for _, gaps in _differences(points, rows, cols):
                np.abs(gaps, out=gaps)
                if gaps.min() == 0.0:
                    terms.fill(math.inf)
                    yield rows, cols, terms
                    return
                # Squaring tiny gaps before taking logs can underflow.
                np.log(gaps, out=gaps)
                terms -= 2.0 * gaps.sum(axis=2)
            if i == j:
                np.fill_diagonal(terms, -math.inf)
            yield rows, cols, terms


def _pair_log_sum(points: npt.NDArray[np.float64], n_fixed: int = 0) -> float:
    """Accumulate the pair sum relative to the largest term seen so far."""
    if not n_fixed and math.comb(len(points), 2) * points.shape[1] <= _BLOCK_ELEMENTS:
        return float(
            logsumexp(_triangle_terms(points, *np.triu_indices(len(points), k=1)))
        )

    maximum = -math.inf
    total = 0.0
    for rows, cols, terms in _pair_blocks(points, n_fixed):
        if rows == cols:
            terms = terms[np.triu_indices(len(terms), k=1)]
        peak = float(terms.max())
        if peak == math.inf:
            return math.inf
        if peak > maximum:
            total *= math.exp(maximum - peak)
            maximum = peak
        total += float(np.exp(terms - maximum).sum())
    return maximum + math.log(total)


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
    count = math.comb(n_samples, 2)
    gradient = np.zeros_like(points)
    if count * n_dim <= _BLOCK_ELEMENTS and n_samples * n_dim <= _BLOCK_ELEMENTS:
        # Preserve both reductions for the optimizer when the triangle fits.
        first, second = np.triu_indices(n_samples, k=1)
        terms = _triangle_terms(points, first, second)
        log_sum = float(logsumexp(terms))
        if log_sum == math.inf:
            return math.inf, gradient
        weights = np.zeros((n_samples, n_samples))
        weights[first, second] = weights[second, first] = np.exp(terms - log_sum)
        step = _BLOCK_ELEMENTS // (n_samples * n_dim)
        for start in range(0, n_samples, step):
            rows = slice(start, start + step)
            gaps = points[rows, None, :] - points[None, :, :]
            diagonal = np.arange(len(gaps))
            gaps[diagonal, start + diagonal] = 1.0
            gradient[rows] = (weights[rows, :, None] / gaps).sum(axis=1)
    else:
        log_sum = _pair_log_sum(points)
        if log_sum == math.inf:
            return math.inf, gradient
        for rows, cols, terms in _pair_blocks(points):
            weights = np.exp(terms - log_sum)
            for dims, gaps in _differences(points, rows, cols):
                contributions = weights[:, :, None] / gaps
                gradient[rows, dims] += contributions.sum(axis=1)
                # Diagonal tiles already include both orientations.
                if rows != cols:
                    gradient[cols, dims] -= contributions.sum(axis=0)
    gradient *= -2.0 / n_dim
    return (log_sum - math.log(count)) / n_dim, gradient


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
    if n_free * (len(fixed) + n_free) * n_dim > _BLOCK_ELEMENTS:
        log_sum = _pair_log_sum(np.concatenate((fixed, free)), len(fixed))
        return float(
            (log_sum - math.log(augment_pair_count(len(fixed), n_free))) / n_dim
        )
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
