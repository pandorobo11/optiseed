"""Greedy point selection from a candidate set, optionally around fixed points.

These helpers are shared by the candidate-based strategies: greedy farthest
point sampling (:mod:`optiseed.strategies.gfp`), best candidate sampling
(:mod:`optiseed.strategies.best_candidate`), the augmentation of an
existing point set, and the selection from a user-supplied candidate set
(:mod:`optiseed.strategies.select`). All distances are squared Euclidean
distances, which select the same points as Euclidean distances. Ties go to
the smallest candidate index; selection from a user-supplied candidate set
also treats scores within :data:`TIE_TOLERANCE` as ties.

References
----------
Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
distance. *Theoretical Computer Science*, 38, 293-306.

Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371-380.

Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments with
multiple types of factors: the MaxPro approach. *Journal of Quality
Technology*, 52(4), 343-354.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

_CHUNK_SIZE: Final[int] = 4096
"""Candidates per distance query chunk (``cdist`` or KDTree), to bound memory."""

_FIXED_CHUNK_SIZE: Final[int] = 1024
"""Fixed points per :func:`scipy.spatial.distance.cdist` call.

Together with :data:`_CHUNK_SIZE`, the distance temporary has at most
``4096 * 1024`` entries (32 MiB), however many fixed points there are.
"""

MAX_REDRAWS: Final[int] = 10
"""Additional candidate draws before augmentation gives up on coincidences.

Candidates that coincide with an existing or already selected point (for
MaxPro: that share a coordinate with one) are never selected. Coincidences
arise when the seed is reused so that candidates repeat existing points, or
when the bounds are so narrow that rounding maps distinct unit-cube
candidates onto the few representable coordinates already in use. Redraws
from the same generator usually resolve them; after ``MAX_REDRAWS`` redraws
augmentation raises ``ValueError`` instead of looping forever.
"""

Draw = Callable[[int], npt.NDArray[np.float64]]
"""Callable ``draw(count)`` returning candidates of shape ``(count, n_dim)``."""

Decode = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
"""Callable mapping unit-cube points to the coordinates returned to the caller."""


@dataclass(frozen=True)
class OutputCoordinates:
    """The coordinate system in which new points must be distinct.

    Candidates are scored in the unit cube, but the caller receives them in
    the coordinates of a search space. Rounding in the mapping between the
    two can make points that are distinct in the unit cube equal (or share
    a coordinate) after mapping, so coincidences are checked here.

    Parameters
    ----------
    existing : numpy.ndarray
        The existing points in the returned coordinates, shape
        ``(n_existing, n_dim)``.
    decode : callable
        Elementwise map from unit-cube points of shape ``(n, n_dim)`` to the
        returned coordinates, for example
        :meth:`optiseed.core.space.Space.from_unit_cube`.

    Examples
    --------
    >>> import numpy as np
    >>> output = OutputCoordinates(np.array([[2.0]]), lambda unit: 2.0 * unit)
    >>> output.decode(np.array([[0.25]])).tolist()
    [[0.5]]
    """

    existing: npt.NDArray[np.float64]
    decode: Decode


def identity_output(existing: npt.NDArray[np.float64]) -> OutputCoordinates:
    """Return :class:`OutputCoordinates` for points returned in the unit cube.

    Parameters
    ----------
    existing : numpy.ndarray
        Existing points in the unit cube, shape ``(n_existing, n_dim)``.

    Returns
    -------
    OutputCoordinates
        ``existing`` with the identity map.

    Examples
    --------
    >>> import numpy as np
    >>> identity_output(np.array([[0.5]])).decode(np.array([[0.25]])).tolist()
    [[0.25]]
    """
    return OutputCoordinates(existing, _identity)


def shares_coordinate(
    points: npt.NDArray[np.float64], others: npt.NDArray[np.float64]
) -> bool:
    """Return whether ``points`` share a coordinate with ``others`` or each other.

    Parameters
    ----------
    points : numpy.ndarray
        Array of shape ``(n_points, n_dim)``.
    others : numpy.ndarray
        Array of shape ``(n_others, n_dim)``.

    Returns
    -------
    bool
        ``True`` if, in some dimension, two rows of ``points`` or a row of
        ``points`` and a row of ``others`` have the same value.

    Examples
    --------
    >>> import numpy as np
    >>> shares_coordinate(np.array([[0.1, 0.2]]), np.array([[0.3, 0.2]]))
    True
    >>> shares_coordinate(np.array([[0.1, 0.2], [0.4, 0.5]]), np.array([[0.3, 0.9]]))
    False
    """
    for column in range(points.shape[1]):
        values = points[:, column]
        if np.unique(values).size < values.size:
            return True
        if np.any(np.isin(values, others[:, column])):
            return True
    return False


class Chosen:
    """Fixed and selected points in the returned coordinates.

    ``conflicts`` tells whether a unit-cube candidate, once mapped, coincides
    with one of them (``by_coordinate=False``) or shares a coordinate with
    one of them (``by_coordinate=True``).
    """

    def __init__(
        self, output: OutputCoordinates, n_select: int, *, by_coordinate: bool
    ) -> None:
        n_fixed, n_dim = output.existing.shape
        self._decode = output.decode
        self._by_coordinate = by_coordinate
        self._points = np.empty((n_fixed + n_select, n_dim))
        self._points[:n_fixed] = output.existing
        self._count = n_fixed

    def conflicts(self, candidate: npt.NDArray[np.float64]) -> bool:
        """Return whether the unit-cube ``candidate`` conflicts once mapped."""
        row = self._decode(candidate[np.newaxis, :])[0]
        chosen = self._points[: self._count]
        if self._by_coordinate:
            return bool(np.any(chosen == row))
        return bool(np.any(np.all(chosen == row, axis=1)))

    def add(self, candidate: npt.NDArray[np.float64]) -> None:
        """Record the unit-cube ``candidate`` as chosen."""
        self._points[self._count] = self._decode(candidate[np.newaxis, :])[0]
        self._count += 1


def _identity(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return ``points`` unchanged."""
    return points


def nearest_squared_distances(
    candidates: npt.NDArray[np.float64],
    fixed: npt.NDArray[np.float64],
    *,
    use_tree: bool = False,
) -> npt.NDArray[np.float64]:
    """Return the squared distance from each candidate to its nearest fixed point.

    Parameters
    ----------
    candidates : numpy.ndarray
        Array of shape ``(n_candidates, n_dim)``.
    fixed : numpy.ndarray
        Array of shape ``(n_fixed, n_dim)`` with ``n_fixed >= 1``.
    use_tree : bool, default False
        Use exact KDTree queries for large low-dimensional candidate batches.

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
    tree = KDTree(fixed, leafsize=32) if use_tree else None
    nearest = np.empty(candidates.shape[0])
    for start in range(0, candidates.shape[0], _CHUNK_SIZE):
        chunk = candidates[start : start + _CHUNK_SIZE]
        target = nearest[start : start + chunk.shape[0]]
        if tree is not None:
            # Squaring the rounded query distances can turn distinct scores
            # into ties. Recompute from coordinates as in sqeuclidean.
            _, indices = tree.query(chunk)
            delta = fixed[indices] - chunk
            np.square(delta, out=delta)
            np.sum(delta, axis=1, out=target)
            continue
        # Each pairwise distance is computed independently, and the minimum
        # of block minima is the overall minimum, so the result does not
        # depend on the block size.
        target[:] = np.min(
            cdist(chunk, fixed[:_FIXED_CHUNK_SIZE], "sqeuclidean"), axis=1
        )
        for fixed_start in range(_FIXED_CHUNK_SIZE, fixed.shape[0], _FIXED_CHUNK_SIZE):
            block = fixed[fixed_start : fixed_start + _FIXED_CHUNK_SIZE]
            np.minimum(
                target, np.min(cdist(chunk, block, "sqeuclidean"), axis=1), out=target
            )
    return nearest


TIE_TOLERANCE: Final[float] = 1e-9
"""Relative difference below which selection from a finite pool sees a tie.

Mathematically equal scores (for example, on a grid of decimal values) can
differ by rounding; with this tolerance the smallest candidate index wins
such ties instead of the rounding error. It is relative for squared
distances and absolute for MaxPro log scores. The rounding grows with the
offset of the bounds relative to their width (for example ``[1e4, 1e4 +
0.3]``), which needs a tolerance near ``1e-9`` on a grid; tighter values such
as ``1e-12`` break ties already for offsets of about 100 widths. It is used
only for the selection from a user-supplied candidate set, so sampling and
augmentation results do not depend on it.
"""


def _update_nearest(
    candidates: npt.NDArray[np.float64],
    index: int,
    nearest: npt.NDArray[np.float64],
    squared: npt.NDArray[np.float64],
) -> None:
    """Lower nearest distances using one reusable row of squared distances."""
    cdist(candidates[index : index + 1], candidates, "sqeuclidean", out=squared)
    np.minimum(nearest, squared[0], out=nearest)


def farthest_first_from_index(
    candidates: npt.NDArray[np.float64],
    n_select: int,
    first: int,
    *,
    tolerance: float = 0.0,
) -> npt.NDArray[np.intp]:
    """Start a farthest-first traversal at a prescribed candidate.

    Parameters
    ----------
    candidates : numpy.ndarray
        Unit-cube candidates of shape ``(n_candidates, n_dim)``.
    n_select : int
        Number of points to select, including the first.
    first : int
        Index of the first candidate.
    tolerance : float, default 0.0
        Relative tie tolerance for :func:`farthest_first_continue`.

    Returns
    -------
    numpy.ndarray
        Candidate indices in selection order.
    """
    order = np.empty(n_select, dtype=np.intp)
    order[0] = first
    if n_select > 1:
        candidates = np.ascontiguousarray(candidates, dtype=np.float64)
        nearest = cdist(candidates[first : first + 1], candidates, "sqeuclidean")[0]
        nearest[first] = -np.inf
        order[1:] = farthest_first_continue(
            candidates, n_select - 1, nearest, tolerance=tolerance, update_last=False
        )
    return order


def farthest_first_continue(
    candidates: npt.NDArray[np.float64],
    n_select: int,
    nearest: npt.NDArray[np.float64],
    *,
    tolerance: float = 0.0,
    update_last: bool = True,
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
    tolerance : float, default 0.0
        Candidates whose entry of ``nearest`` is at least
        ``(1 - tolerance)`` times the largest one count as tied, and the
        smallest index among them is selected.
    update_last : bool, default True
        Set to False when discarding ``nearest`` after the traversal to skip
        computing distances to the final point.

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
    if n_select == 0:
        return order
    candidates = np.ascontiguousarray(candidates, dtype=np.float64)
    squared = np.empty((1, len(candidates)), dtype=np.float64)
    for position in range(n_select):
        selected = int(np.argmax(nearest))
        if tolerance > 0.0:
            selected = int(np.argmax(nearest >= nearest[selected] * (1.0 - tolerance)))
        order[position] = selected
        nearest[selected] = -np.inf
        if update_last or position + 1 < n_select:
            _update_nearest(candidates, selected, nearest, squared)
    return order


def farthest_first_augment(
    fixed: npt.NDArray[np.float64],
    n_select: int,
    draw: Draw,
    batch: int,
    *,
    output: OutputCoordinates | None = None,
) -> npt.NDArray[np.float64]:
    """Select new points by farthest-first traversal around fixed points.

    ``batch * n_select`` candidates are drawn. The nearest distances start
    from the fixed points, so the first selected candidate is the one
    farthest from them; no random first point is used. A candidate at
    distance zero from a fixed or already selected point is never selected,
    and neither is one that coincides with such a point after mapping to the
    returned coordinates of ``output``. When no selectable candidate is left,
    ``batch`` times the number of missing points is drawn again (at most
    :data:`MAX_REDRAWS` times).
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
    output : OutputCoordinates, optional
        The coordinates in which the selected points must be distinct from
        the fixed points and from each other; by default the unit cube
        (:func:`identity_output` of ``fixed``).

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
    chosen = Chosen(
        identity_output(fixed) if output is None else output,
        n_select,
        by_coordinate=False,
    )
    candidates = np.ascontiguousarray(draw(batch * n_select), dtype=np.float64)
    nearest = nearest_squared_distances(candidates, fixed)
    squared = np.empty((1, len(candidates)), dtype=np.float64)
    order: list[int] = []
    redraws = 0
    while len(order) < n_select:
        index = int(np.argmax(nearest))
        if nearest[index] > 0.0 and chosen.conflicts(candidates[index]):
            # Chosen points only accumulate, so the conflict is permanent.
            nearest[index] = -np.inf
            continue
        if not nearest[index] > 0.0:
            redraws = _check_redraws(redraws, len(order), n_select)
            extra = draw(batch * (n_select - len(order)))
            selected = np.concatenate((fixed, candidates[order]))
            candidates = np.concatenate((candidates, extra))
            squared = np.empty((1, len(candidates)), dtype=np.float64)
            nearest = np.concatenate(
                (nearest, nearest_squared_distances(extra, selected))
            )
            continue
        order.append(index)
        chosen.add(candidates[index])
        nearest[index] = -np.inf
        if len(order) < n_select:
            _update_nearest(candidates, index, nearest, squared)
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
    *,
    output: OutputCoordinates | None = None,
) -> npt.NDArray[np.float64]:
    r"""Select new points one by one, each minimizing the MaxPro criterion.

    ``batch * n_select`` candidates are drawn. The next point is the
    candidate ``c`` that minimizes the terms it adds to the MaxPro sum
    (Joseph, Gul and Ba, 2015, eq. (5)),

    .. math::

        \sum_{x \in F \cup S} \frac{1}{\prod_{k=1}^{p} (c_k - x_k)^2},

    over the fixed points ``F`` and the points ``S`` selected so far, which
    is the sequential rule of ``MaxProAugment`` in the R package ``MaxPro``.
    Scores are updated after each selection, switching to log space on
    underflow or overflow. Ties go to the smallest candidate index. A
    candidate that shares a coordinate with a fixed or selected point
    scores ``inf`` and is never selected (this includes
    coinciding with it); neither is one that shares a coordinate with such a
    point after mapping to the returned coordinates of ``output``. When
    every remaining candidate is excluded,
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
    output : OutputCoordinates, optional
        The coordinates in which the selected points must share no
        coordinate with the fixed points or with each other; by default the
        unit cube (:func:`identity_output` of ``fixed``).

    Returns
    -------
    numpy.ndarray
        The selected points, shape ``(n_select, n_dim)``, in selection order.
        No selected point shares a coordinate with a fixed point or with
        another selected point, in the unit cube or in the returned
        coordinates.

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
    chosen = Chosen(
        identity_output(fixed) if output is None else output,
        n_select,
        by_coordinate=True,
    )
    selected = np.empty((n_select, fixed.shape[1]))
    count = 0
    redraws = 0
    while True:
        # A redraw replaces an exhausted pool. Only accepted points survive.
        candidates = np.asfortranarray(
            draw(batch * (n_select - count)), dtype=np.float64
        )
        scores = _AugmentScores(candidates)
        for point in fixed:
            scores.add(point)
        for point in selected[:count]:
            scores.add(point)

        while True:
            index = int(np.argmin(scores.values))
            if not np.isfinite(scores.values[index]):
                break
            scores.values[index] = np.inf
            candidate = candidates[index]
            if chosen.conflicts(candidate):
                # Chosen points only accumulate, so the conflict is permanent.
                continue
            selected[count] = candidate
            count += 1
            if count == n_select:
                return selected
            chosen.add(candidate)
            scores.add(candidate)
        redraws = _check_redraws(redraws, count, n_select)


class _AugmentScores:
    """Running MaxPro sums for one candidate pool, with permanent inf masks."""

    def __init__(self, candidates: npt.NDArray[np.float64]) -> None:
        self.values = np.zeros(len(candidates))
        self._candidates = candidates
        self._gaps = np.empty_like(candidates)
        self._terms = np.empty_like(self.values)
        self._log = False

    def add(self, point: npt.NDArray[np.float64]) -> None:
        """Accumulate one point, keeping the old sums intact until success."""
        if not self._log:
            try:
                # Exact zero gaps give +inf on division. A nonzero gap or
                # product rounding to zero raises *before* the reciprocal.
                with np.errstate(under="raise", over="raise", divide="ignore"):
                    np.subtract(self._candidates, point, out=self._gaps)
                    np.square(self._gaps, out=self._gaps)
                    np.prod(self._gaps, axis=1, out=self._terms)
                    np.reciprocal(self._terms, out=self._terms)
                    np.add(self.values, self._terms, out=self._terms)
            except FloatingPointError:
                # Zero initial sums become -inf and excluded rows stay +inf.
                with np.errstate(divide="ignore"):
                    np.log(self.values, out=self.values)
                self._log = True
            else:
                self.values, self._terms = self._terms, self.values
                return

        with np.errstate(under="ignore"):
            np.logaddexp(
                self.values,
                _log_inverse_products(self._candidates, point),
                out=self.values,
            )


def farthest_first_select(
    candidates: npt.NDArray[np.float64],
    n_select: int,
    fixed: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.intp]:
    """Select candidates from a finite pool by farthest-first traversal.

    With fixed points, the nearest distances start from them, so the first
    selected candidate is the one farthest from them. Without fixed points,
    the first selected candidate is the one nearest to the centre of the unit
    cube. Ties, up to a relative difference of :data:`TIE_TOLERANCE`, go to
    the smallest candidate index. The memory is
    ``O(n_candidates * n_dim)`` and the time
    ``O(n_candidates * (n_fixed + n_select) * n_dim)``.

    Parameters
    ----------
    candidates : numpy.ndarray
        Distinct unit-cube candidates, shape ``(n_candidates, n_dim)``.
    n_select : int
        Number of candidates to select, ``1 <= n_select <= n_candidates``.
    fixed : numpy.ndarray or None
        Fixed points of shape ``(n_fixed, n_dim)`` with ``n_fixed >= 1``, or
        ``None``.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct candidate indices in selection order.

    Examples
    --------
    >>> import numpy as np
    >>> pool = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    >>> farthest_first_select(pool, 3, None).tolist()
    [2, 0, 4]
    >>> farthest_first_select(pool, 2, np.array([[0.0]])).tolist()
    [4, 2]
    """
    if fixed is not None:
        return farthest_first_continue(
            candidates,
            n_select,
            nearest_squared_distances(candidates, fixed),
            tolerance=TIE_TOLERANCE,
            update_last=False,
        )
    return farthest_first_from_index(
        candidates, n_select, _nearest_to_centre(candidates), tolerance=TIE_TOLERANCE
    )


def maxpro_greedy_select(
    candidates: npt.NDArray[np.float64],
    n_select: int,
    fixed: npt.NDArray[np.float64] | None,
    offsets: npt.NDArray[np.float64],
) -> npt.NDArray[np.intp]:
    r"""Select candidates from a finite pool one by one, minimizing MaxPro.

    The next candidate ``c`` minimizes the terms it adds to the MaxPro sum of
    Joseph, Gul and Ba (2020), eq. (9),

    .. math::

        \sum_{x \in F \cup S} \frac{1}{\prod_{k=1}^{p}
        (|c_k - x_k| + o_k)^2},

    over the fixed points ``F`` and the points ``S`` selected so far. An
    offset ``o_k = 0`` gives the continuous-factor term of the original
    criterion (Joseph, Gul and Ba, 2015, eq. (5)), as in
    :func:`maxpro_greedy_augment`; ``o_k = 1 / m_k`` is the term of a
    discrete numeric factor with ``m_k`` levels, which stays finite when
    ``c_k = x_k``. Without fixed points, the first selected candidate is the
    one nearest to the centre of the unit cube. Selected candidates are never
    selected again; ties, up to a relative difference of
    :data:`TIE_TOLERANCE` in the score (including several infinite scores),
    go to the smallest candidate index. Scores are kept in the log domain, so the
    memory is ``O(n_candidates * n_dim)`` and the time
    ``O(n_candidates * (n_fixed + n_select) * n_dim)``.

    Parameters
    ----------
    candidates : numpy.ndarray
        Distinct unit-cube candidates, shape ``(n_candidates, n_dim)``.
    n_select : int
        Number of candidates to select, ``1 <= n_select <= n_candidates``.
    fixed : numpy.ndarray or None
        Fixed points of shape ``(n_fixed, n_dim)`` with ``n_fixed >= 1``, or
        ``None``.
    offsets : numpy.ndarray
        Non-negative offset ``o_k`` per dimension, shape ``(n_dim,)``.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct candidate indices in selection order.

    Examples
    --------
    >>> import numpy as np
    >>> grid = np.array([[i / 2, j / 2] for i in range(3) for j in range(3)])
    >>> maxpro_greedy_select(grid, 3, None, np.full(2, 1 / 3)).tolist()
    [4, 0, 8]
    """
    if fixed is not None:
        log_scores = _log_scores(candidates, fixed, offsets)
        first = _tolerant_argmin(log_scores)
    else:
        first = _nearest_to_centre(candidates)
        log_scores = np.full(candidates.shape[0], -np.inf)
    order = np.empty(n_select, dtype=np.intp)
    selected = first
    for position in range(n_select):
        order[position] = selected
        # NaN marks selected candidates; logaddexp keeps them NaN.
        with np.errstate(invalid="ignore"):
            np.logaddexp(
                log_scores,
                _log_inverse_products(candidates, candidates[selected], offsets),
                out=log_scores,
            )
        log_scores[selected] = np.nan
        if position + 1 < n_select:
            selected = _tolerant_argmin(log_scores)
    return order


def _tolerant_argmin(log_scores: npt.NDArray[np.float64]) -> int:
    """Return the smallest index whose log score ties the smallest one.

    NaN entries are skipped; if every other entry is ``inf``, the first of
    them is returned. A log difference of :data:`TIE_TOLERANCE` is a relative
    difference of the score.
    """
    values = np.where(np.isnan(log_scores), np.inf, log_scores)
    best = values[int(np.argmin(values))]
    if not np.isfinite(best):
        return int(np.argmax(~np.isnan(log_scores)))
    return int(np.argmax(values <= best + TIE_TOLERANCE))


def _nearest_to_centre(candidates: npt.NDArray[np.float64]) -> int:
    """Return the index of the candidate nearest to the unit-cube centre.

    Ties, up to a relative difference of :data:`TIE_TOLERANCE`, go to the
    smallest index.
    """
    squared = np.sum((candidates - 0.5) ** 2, axis=1)
    best = squared[int(np.argmin(squared))]
    return int(np.argmax(squared <= best * (1.0 + TIE_TOLERANCE)))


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
    candidates: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return ``log sum_x 1 / prod_k (|c_k - x_k| + o_k)^2`` per candidate."""
    log_scores = np.full(candidates.shape[0], -np.inf)
    for point in points:
        np.logaddexp(
            log_scores,
            _log_inverse_products(candidates, point, offsets),
            out=log_scores,
        )
    return log_scores


def _log_inverse_products(
    candidates: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return ``log(1 / prod_k (|c_k - point_k| + o_k)^2)`` for every ``c``.

    Without ``offsets`` all ``o_k`` are zero.
    """
    differences = np.abs(candidates - point)
    if offsets is not None:
        differences += offsets
    with np.errstate(divide="ignore"):
        return -2.0 * np.sum(np.log(differences), axis=1)
