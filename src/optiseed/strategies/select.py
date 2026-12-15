"""Selection of space-filling points from a user-supplied candidate set.

The candidates and the existing points are mapped to the unit cube of the
space. Duplicate candidates and candidates equal to an existing point (in the
coordinates of the space) are removed first, keeping the first occurrence, so
no point is selected twice and the smallest index wins ties. The remaining
candidates are selected greedily with the shared helpers of
:mod:`optiseed.strategies._greedy`; no randomness is involved.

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

import numpy as np
import numpy.typing as npt

from optiseed.core._mixed import capacity, capacity_description, format_count
from optiseed.core.config import SelectConfig
from optiseed.core.space import Space
from optiseed.core.validation import validate_positive_int
from optiseed.metrics._mixed import Geometry
from optiseed.strategies._greedy import farthest_first_select, maxpro_greedy_select
from optiseed.strategies._mixed import greedy


def select_indices(
    candidates: npt.ArrayLike,
    n_samples: object,
    space: Space,
    existing: npt.ArrayLike | None,
    config: SelectConfig,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp], int]:
    """Validate the arguments and select ``n_samples`` candidates.

    Parameters
    ----------
    candidates : array_like
        Candidates of shape ``(n_candidates, space.n_dim)``, finite and within
        the bounds.
    n_samples : int
        Number of candidates to select, at least 1 and at most the number of
        distinct candidates that differ from every existing point.
    space : Space
        Search space of the candidates.
    existing : array_like or None
        Already chosen points of shape ``(n_existing, space.n_dim)`` with
        ``n_existing >= 1``, finite and within the bounds, or ``None``.
    config : SelectConfig
        The selection config.

    Returns
    -------
    candidates : numpy.ndarray
        The validated candidates as a new ``float64`` array.
    indices : numpy.ndarray
        ``n_samples`` distinct row indices into ``candidates``, in selection
        order.
    n_existing : int
        Number of existing points (``0`` for ``None``).

    Raises
    ------
    ValueError
        If any argument is invalid or too few selectable candidates exist.

    Examples
    --------
    >>> space = Space([[0.0, 4.0]])
    >>> _, indices, _ = select_indices(
    ...     [[0.0], [1.0], [2.0], [3.0], [4.0]], 3, space, None, SelectConfig())
    >>> indices.tolist()
    [2, 0, 4]
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    if not isinstance(config, SelectConfig):
        raise ValueError(
            f"expected config to be a SelectConfig, got {type(config).__name__}"
        )
    try:
        points = space._validate_points(candidates)
    except ValueError as error:
        raise ValueError(f"invalid candidates: {error}") from error
    count = validate_positive_int(n_samples, "n_samples")
    fixed: npt.NDArray[np.float64] | None = None
    if existing is not None:
        try:
            fixed = space._validate_points(existing)
        except ValueError as error:
            raise ValueError(f"invalid existing points: {error}") from error
    pool = selectable_rows(points, fixed)
    if count > pool.size:
        size = capacity(space)
        if size is not None:
            used = 0 if fixed is None else len(set(map(tuple, fixed)))
            raise ValueError(
                f"expected n_samples <= {pool.size}, got {format_count(count)}. "
                f"{capacity_description(space, size, used)} "
                f"The candidate pool covers {pool.size} of the available combinations."
            )
        raise ValueError(
            f"expected n_samples <= {pool.size}, the number of distinct "
            f"candidates that differ from every existing point, got {count}"
        )
    if space._mixed:
        old = np.empty((0, space.n_dim)) if fixed is None else fixed
        order = greedy(
            Geometry(space),
            points[pool],
            old,
            count,
            total=len(old) + count,
            projection=config.criterion == "maxpro",
            select=True,
        )
        return points, pool[order], len(old)
    unit = np.ascontiguousarray(space.to_unit_cube(points[pool]))
    fixed_unit = (
        None if fixed is None else np.ascontiguousarray(space.to_unit_cube(fixed))
    )
    if config.criterion == "maximin":
        order = farthest_first_select(unit, count, fixed_unit)
    else:
        order = maxpro_greedy_select(
            unit, count, fixed_unit, discrete_offsets(unit, fixed_unit)
        )
    n_existing = 0 if fixed is None else int(fixed.shape[0])
    return points, pool[order], n_existing


def selectable_rows(
    candidates: npt.NDArray[np.float64], existing: npt.NDArray[np.float64] | None
) -> npt.NDArray[np.intp]:
    """Return the indices of the first occurrence of each selectable candidate.

    A candidate is selectable when it differs from every existing point and
    from every candidate with a smaller index. ``-0.0`` equals ``0.0``.

    Parameters
    ----------
    candidates : numpy.ndarray
        Array of shape ``(n_candidates, n_dim)``.
    existing : numpy.ndarray or None
        Array of shape ``(n_existing, n_dim)``, or ``None``.

    Returns
    -------
    numpy.ndarray
        Increasing candidate indices.

    Examples
    --------
    >>> import numpy as np
    >>> rows = np.array([[0.0], [1.0], [0.0], [2.0]])
    >>> selectable_rows(rows, np.array([[2.0]])).tolist()
    [0, 1]
    """
    n_candidates = candidates.shape[0]
    rows = candidates + 0.0  # Map -0.0 to 0.0 so that equal values match.
    if existing is not None:
        rows = np.concatenate((rows, existing + 0.0))
    _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    keep = np.zeros(n_candidates, dtype=bool)
    keep[first[first < n_candidates]] = True
    if existing is not None:
        taken = np.zeros(first.size, dtype=bool)
        taken[inverse[n_candidates:]] = True
        keep &= ~taken[inverse[:n_candidates]]
    return np.flatnonzero(keep)


def discrete_offsets(
    candidates: npt.NDArray[np.float64], existing: npt.NDArray[np.float64] | None
) -> npt.NDArray[np.float64]:
    """Return the MaxPro offset of each dimension for a candidate set.

    A dimension is treated as a discrete numeric factor when its values
    repeat among the distinct rows of the candidates and existing points
    (as on a grid), and as a continuous factor otherwise. A discrete
    dimension with ``m`` distinct values gets the offset ``1 / m`` of
    Joseph, Gul and Ba (2020), eq. (9); a continuous one gets ``0``, which
    is the original MaxPro term. The inference is a heuristic: a single
    repeated value makes the whole dimension discrete, and existing points
    count both for repeats and for the number of levels.

    Parameters
    ----------
    candidates : numpy.ndarray
        Distinct unit-cube candidates, shape ``(n_candidates, n_dim)``.
    existing : numpy.ndarray or None
        Unit-cube existing points, shape ``(n_existing, n_dim)``, or ``None``.

    Returns
    -------
    numpy.ndarray
        Offsets of shape ``(n_dim,)``.

    Examples
    --------
    >>> import numpy as np
    >>> grid = np.array([[0.0, 0.1], [0.0, 0.7], [1.0, 0.4]])
    >>> discrete_offsets(grid, None).tolist()
    [0.5, 0.0]
    """
    rows = candidates if existing is None else np.concatenate((candidates, existing))
    rows = np.unique(rows + 0.0, axis=0)
    offsets = np.zeros(rows.shape[1])
    for column in range(rows.shape[1]):
        levels = np.unique(rows[:, column]).size
        if levels < rows.shape[0]:
            offsets[column] = 1.0 / levels
    return offsets
