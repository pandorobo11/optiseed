"""Greedy point selection from a candidate set, optionally around fixed points.

These helpers are shared by the candidate-based strategies: greedy farthest
point sampling (:mod:`optiseed.strategies.gfp`), best candidate sampling
(:mod:`optiseed.strategies.best_candidate`) and the augmentation of an
existing point set. All distances are squared Euclidean distances, which
select the same points as Euclidean distances. Ties go to the smallest
candidate index.

References
----------
Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
distance. *Theoretical Computer Science*, 38, 293-306.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist

_CHUNK_SIZE: Final[int] = 4096
"""Candidates per :func:`scipy.spatial.distance.cdist` call, to bound memory."""

MAX_REDRAWS: Final[int] = 10
"""Additional candidate draws before augmentation gives up on coincidences.

Candidates that coincide with an existing or already selected point (for
MaxPro: that share a coordinate with one) are never selected. With uniform
candidates such coincidences need a reused seed, and one redraw from the same
generator resolves them; the bound only stops a degenerate candidate sampler
from looping forever.
"""

Draw = Callable[[int], npt.NDArray[np.float64]]
"""Callable ``draw(count)`` returning candidates of shape ``(count, n_dim)``."""


def nearest_squared_distances(
    candidates: npt.NDArray[np.float64], fixed: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the squared distance from each candidate to its nearest fixed point.

    Parameters
    ----------
    candidates : numpy.ndarray
        Array of shape ``(n_candidates, n_dim)``.
    fixed : numpy.ndarray
        Array of shape ``(n_fixed, n_dim)`` with ``n_fixed >= 1``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_candidates,)``.

    Examples
    --------
    >>> import numpy as np
    >>> nearest_squared_distances(np.array([[0.0], [0.5]]), np.array([[0.1], [1.0]]))
    array([0.01, 0.16])
    """
    nearest = np.empty(candidates.shape[0])
    for start in range(0, candidates.shape[0], _CHUNK_SIZE):
        chunk = candidates[start : start + _CHUNK_SIZE]
        nearest[start : start + chunk.shape[0]] = np.min(
            cdist(chunk, fixed, "sqeuclidean"), axis=1
        )
    return nearest


def farthest_first_continue(
    candidates: npt.NDArray[np.float64],
    n_select: int,
    nearest: npt.NDArray[np.float64],
) -> npt.NDArray[np.intp]:
    """Continue a farthest-first traversal from given nearest distances.

    Repeatedly select the candidate with the largest entry of ``nearest``
    (ties to the smallest index), mark it as selected with ``-inf``, and
    lower ``nearest`` to the squared distance to the new point where that is
    smaller. The cost is ``O(n_candidates * n_select * n_dim)``.

    Parameters
    ----------
    candidates : numpy.ndarray
        Array of shape ``(n_candidates, n_dim)``.
    n_select : int
        Number of candidates to select, ``0 <= n_select`` and at most the
        number of entries of ``nearest`` that are not ``-inf``.
    nearest : numpy.ndarray
        Squared distance from each candidate to its nearest already chosen
        point (``inf`` when nothing is chosen yet), with ``-inf`` for
        candidates that are excluded. It is updated in place.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct candidate indices in selection order.

    Examples
    --------
    >>> import numpy as np
    >>> candidates = np.array([[0.0], [0.1], [1.0], [0.5]])
    >>> farthest_first_continue(candidates, 2, np.array([-np.inf, 0.01, 1.0, 0.25]))
    array([2, 3])
    """
    order = np.empty(n_select, dtype=np.intp)
    for position in range(n_select):
        selected = int(np.argmax(nearest))
        order[position] = selected
        nearest[selected] = -np.inf
        squared = np.sum((candidates - candidates[selected]) ** 2, axis=1)
        np.minimum(nearest, squared, out=nearest)
    return order


def farthest_first_augment(
    fixed: npt.NDArray[np.float64],
    n_select: int,
    draw: Draw,
    batch: int,
) -> npt.NDArray[np.float64]:
    """Select new points by farthest-first traversal around fixed points.

    ``batch * n_select`` candidates are drawn. The nearest distances start
    from the fixed points, so the first selected candidate is the one
    farthest from them; no random first point is used. A candidate at
    distance zero from a fixed or already selected point is never selected.
    When no selectable candidate is left, ``batch`` times the number of
    missing points is drawn again (at most :data:`MAX_REDRAWS` times).
    Without such coincidences, this is :func:`farthest_first_continue`
    started from the nearest distances to ``fixed``.

    Parameters
    ----------
    fixed : numpy.ndarray
        Fixed points of shape ``(n_fixed, n_dim)`` with ``n_fixed >= 1``.
    n_select : int
        Number of points to select, ``n_select >= 1``.
    draw : callable
        ``draw(count)`` returning ``count`` candidates of shape
        ``(count, n_dim)``.
    batch : int
        Candidates drawn per missing point.

    Returns
    -------
    numpy.ndarray
        The selected points, shape ``(n_select, n_dim)``, in selection order.

    Raises
    ------
    ValueError
        If the candidates do not contain ``n_select`` points distinct from
        the fixed points and from each other after :data:`MAX_REDRAWS`
        additional draws.

    Examples
    --------
    >>> import numpy as np
    >>> pool = np.array([[0.0], [0.375], [1.0], [0.625]])
    >>> farthest_first_augment(np.array([[0.0]]), 2, lambda count: pool, 2)
    array([[1.   ],
           [0.375]])
    """
    candidates = draw(batch * n_select)
    nearest = nearest_squared_distances(candidates, fixed)
    order: list[int] = []
    redraws = 0
    while len(order) < n_select:
        index = int(np.argmax(nearest))
        if not nearest[index] > 0.0:
            redraws = _check_redraws(redraws, len(order), n_select)
            extra = draw(batch * (n_select - len(order)))
            chosen = np.concatenate((fixed, candidates[order]))
            candidates = np.concatenate((candidates, extra))
            nearest = np.concatenate(
                (nearest, nearest_squared_distances(extra, chosen))
            )
            continue
        order.append(index)
        nearest[index] = -np.inf
        squared = np.sum((candidates - candidates[index]) ** 2, axis=1)
        np.minimum(nearest, squared, out=nearest)
    return candidates[order]


def best_candidate_index(
    candidates: npt.NDArray[np.float64], existing: npt.NDArray[np.float64]
) -> int:
    """Return the candidate farthest from its nearest existing point.

    Parameters
    ----------
    candidates : numpy.ndarray
        Array of shape ``(n_candidates, n_dim)``.
    existing : numpy.ndarray
        Already selected points, shape ``(n_existing, n_dim)`` with
        ``n_existing >= 1``.

    Returns
    -------
    int
        Index of the best candidate; ties go to the smallest index.

    Examples
    --------
    >>> import numpy as np
    >>> best_candidate_index(np.array([[0.1], [0.9], [0.5]]), np.array([[0.0]]))
    1
    """
    return int(np.argmax(nearest_squared_distances(candidates, existing)))


def maxpro_greedy_augment(
    fixed: npt.NDArray[np.float64],
    n_select: int,
    draw: Draw,
    batch: int,
) -> npt.NDArray[np.float64]:
    r"""Select new points one by one, each minimizing the MaxPro criterion.

    ``batch * n_select`` candidates are drawn. The next point is the
    candidate ``c`` that minimizes the terms it adds to the MaxPro sum
    (Joseph, Gul and Ba, 2015, eq. (5)),

    .. math::

        \sum_{x \in F \cup S} \frac{1}{\prod_{k=1}^{p} (c_k - x_k)^2},

    over the fixed points ``F`` and the points ``S`` selected so far, which
    is the sequential rule of ``MaxProAugment`` in the R package ``MaxPro``.
    Scores are kept in the log domain and updated with
    :func:`numpy.logaddexp` after each selection; ties go to the smallest
    candidate index. A candidate that shares a coordinate with a fixed or
    selected point scores ``inf`` and is never selected (this includes
    coinciding with it). When every remaining candidate scores ``inf``,
    ``batch`` times the number of missing points is drawn again (at most
    :data:`MAX_REDRAWS` times). The memory is ``O(n_candidates * n_dim)``.

    Parameters
    ----------
    fixed : numpy.ndarray
        Fixed points of shape ``(n_fixed, n_dim)`` with ``n_fixed >= 1``.
    n_select : int
        Number of points to select, ``n_select >= 1``.
    draw : callable
        ``draw(count)`` returning ``count`` candidates of shape
        ``(count, n_dim)``.
    batch : int
        Candidates drawn per missing point.

    Returns
    -------
    numpy.ndarray
        The selected points, shape ``(n_select, n_dim)``, in selection order.
        No selected point shares a coordinate with a fixed point or with
        another selected point.

    Raises
    ------
    ValueError
        If not enough candidates with a finite score are found after
        :data:`MAX_REDRAWS` additional draws.

    References
    ----------
    Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
    computer experiments. *Biometrika*, 102(2), 371-380.

    Examples
    --------
    >>> import numpy as np
    >>> pool = np.array([[0.1, 0.1], [0.5, 0.6], [0.9, 0.2]])
    >>> maxpro_greedy_augment(np.array([[0.05, 0.95]]), 2, lambda count: pool, 1)
    array([[0.9, 0.2],
           [0.5, 0.6]])
    """
    candidates = draw(batch * n_select)
    log_scores = _log_scores(candidates, fixed)
    available = np.ones(candidates.shape[0], dtype=bool)
    order: list[int] = []
    redraws = 0
    while len(order) < n_select:
        indices = np.flatnonzero(available & np.isfinite(log_scores))
        if indices.size == 0:
            redraws = _check_redraws(redraws, len(order), n_select)
            extra = draw(batch * (n_select - len(order)))
            chosen = np.concatenate((fixed, candidates[order]))
            candidates = np.concatenate((candidates, extra))
            log_scores = np.concatenate((log_scores, _log_scores(extra, chosen)))
            available = np.concatenate((available, np.ones(extra.shape[0], dtype=bool)))
            continue
        selected = int(indices[np.argmin(log_scores[indices])])
        order.append(selected)
        available[selected] = False
        np.logaddexp(
            log_scores,
            _log_inverse_products(candidates, candidates[selected]),
            out=log_scores,
        )
    return candidates[order]


def _check_redraws(redraws: int, n_found: int, n_select: int) -> int:
    """Return ``redraws + 1``, or raise when :data:`MAX_REDRAWS` is reached."""
    if redraws >= MAX_REDRAWS:
        raise ValueError(
            f"expected {n_select} new points distinct from the existing points "
            f"(for maxpro: sharing no coordinate with them), got only {n_found} "
            f"after {MAX_REDRAWS} additional candidate draws"
        )
    return redraws + 1


def _log_scores(
    candidates: npt.NDArray[np.float64], points: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return ``log sum_x 1 / prod_k (c_k - x_k)^2`` over ``points`` per candidate."""
    log_scores = np.full(candidates.shape[0], -np.inf)
    for point in points:
        np.logaddexp(
            log_scores, _log_inverse_products(candidates, point), out=log_scores
        )
    return log_scores


def _log_inverse_products(
    candidates: npt.NDArray[np.float64], point: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return ``log(1 / prod_k (c_k - point_k)^2)`` for every candidate ``c``."""
    with np.errstate(divide="ignore"):
        return -2.0 * np.sum(np.log(np.abs(candidates - point)), axis=1)
