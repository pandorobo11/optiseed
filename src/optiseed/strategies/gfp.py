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
    order = np.empty(n_select, dtype=np.intp)
    order[0] = first_index
    for position in range(1, n_select):
        last = candidates[order[position - 1]]
        squared = np.sum((candidates - last) ** 2, axis=1)
        np.minimum(nearest, squared, out=nearest)
        nearest[order[:position]] = -np.inf
        order[position] = np.argmax(nearest)
    return order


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
