"""Greedy farthest point (GFP) sampling.

References
----------
Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
distance. *Theoretical Computer Science*, 38, 293-306.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from optiseed.core.config import GFPConfig
from optiseed.core.space import Space
from optiseed.strategies._candidates import (
    CandidateSampler,
    draw_candidates,
    uniform_candidates,
)
from optiseed.strategies._greedy import (
    OutputCoordinates,
    farthest_first_augment,
    farthest_first_continue,
)


def farthest_first_order(
    candidates: npt.NDArray[np.float64], n_select: int, first_index: int
) -> npt.NDArray[np.intp]:
    """Return the indices chosen by farthest-first traversal.

    Starting from ``first_index``, repeatedly select the candidate whose
    distance to its nearest already-selected point is largest; ties go to the
    smallest index. Nearest distances are maintained per candidate and updated
    after each selection, so the cost is ``O(len(candidates) * n_select *
    n_dim)``.

    Parameters
    ----------
    candidates : numpy.ndarray
        Array of shape ``(n_candidates, n_dim)``.
    n_select : int
        Number of indices to select, ``1 <= n_select <= n_candidates``.
    first_index : int
        Index of the first selected candidate.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct candidate indices in selection order.

    Examples
    --------
    >>> import numpy as np
    >>> farthest_first_order(np.array([[0.0], [0.1], [1.0], [0.5]]), 3, 0)
    array([0, 2, 3])
    """
    nearest = np.full(candidates.shape[0], np.inf)
    nearest[first_index] = -np.inf
    squared = np.sum((candidates - candidates[first_index]) ** 2, axis=1)
    np.minimum(nearest, squared, out=nearest)
    rest = farthest_first_continue(candidates, n_select - 1, nearest)
    return np.concatenate((np.array([first_index], dtype=np.intp), rest))


def sample_unit(
    n_samples: int,
    n_dim: int,
    config: GFPConfig,
    rng: np.random.Generator,
    *,
    candidate_sampler: CandidateSampler = uniform_candidates,
) -> npt.NDArray[np.float64]:
    """Return a greedy farthest point design in the unit cube.

    Exactly ``config.candidate_ratio * n_samples`` uniform candidates are
    drawn; the first point is a uniformly random candidate and the rest are
    chosen by :func:`farthest_first_order`.

    Parameters
    ----------
    n_samples : int
        Number of points.
    n_dim : int
        Number of dimensions.
    config : GFPConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.
    candidate_sampler : CandidateSampler, optional
        Replaces the uniform candidate generator (useful for testing).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` of distinct candidates.

    Examples
    --------
    >>> import numpy as np
    >>> sample_unit(3, 2, GFPConfig(), np.random.default_rng(0)).shape
    (3, 2)
    """
    count = config.candidate_ratio * n_samples
    candidates = draw_candidates(candidate_sampler, count, n_dim, rng)
    first_index = int(rng.integers(count))
    return candidates[farthest_first_order(candidates, n_samples, first_index)]


def augment_unit(
    existing: npt.NDArray[np.float64],
    n_new: int,
    config: GFPConfig,
    rng: np.random.Generator,
    output: OutputCoordinates | None = None,
    *,
    candidate_sampler: CandidateSampler = uniform_candidates,
) -> npt.NDArray[np.float64]:
    """Return ``n_new`` greedy farthest points that extend ``existing``.

    ``config.candidate_ratio * n_new`` uniform candidates are drawn and
    selected with
    :func:`~optiseed.strategies._greedy.farthest_first_augment`: the nearest
    distances of the traversal start from the existing points, so the first
    new point is the candidate farthest from them; no random first point is
    drawn. A candidate that coincides with an existing or already added point
    (in the unit cube or in the coordinates of ``output``) is never selected;
    if too few remain (only possible when the seed is reused so that
    candidates repeat existing points, or through rounding in ``output``),
    more candidates are drawn from ``rng``.

    Parameters
    ----------
    existing : numpy.ndarray
        Existing points in the unit cube, shape ``(n_existing, n_dim)`` with
        ``n_existing >= 1``.
    n_new : int
        Number of points to add.
    config : GFPConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.
    output : OutputCoordinates, optional
        The coordinates in which the new points are returned; the new points
        are distinct from each other and from ``output.existing`` there (and
        so in the unit cube). By default the unit cube.
    candidate_sampler : CandidateSampler, optional
        Replaces the uniform candidate generator (useful for testing).

    Returns
    -------
    numpy.ndarray
        The new points only, shape ``(n_new, n_dim)``, distinct from each
        other and from the existing points.

    Raises
    ------
    ValueError
        If ``candidate_sampler`` keeps returning only coincident candidates.

    Examples
    --------
    >>> import numpy as np
    >>> existing = np.array([[0.1, 0.1], [0.9, 0.9]])
    >>> augment_unit(existing, 3, GFPConfig(), np.random.default_rng(0)).shape
    (3, 2)
    """
    n_dim = existing.shape[1]

    def draw(count: int) -> npt.NDArray[np.float64]:
        return draw_candidates(candidate_sampler, count, n_dim, rng)

    return farthest_first_augment(
        existing, n_new, draw, config.candidate_ratio, output=output
    )


def generate(
    n_samples: int, space: Space, config: GFPConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Generate a greedy farthest point design in ``space``.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Target search space.
    config : GFPConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    """
    return space.from_unit_cube(sample_unit(n_samples, space.n_dim, config, rng))
