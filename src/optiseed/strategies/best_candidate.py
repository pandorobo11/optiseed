"""Mitchell's best candidate sampling.

References
----------
Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray
tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157-164.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist

from optiseed.core.config import BestCandidateConfig
from optiseed.core.space import Space
from optiseed.strategies._candidates import (
    CandidateSampler,
    draw_candidates,
    uniform_candidates,
)

_CHUNK_SIZE = 4096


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
    nearest = np.empty(candidates.shape[0])
    for start in range(0, candidates.shape[0], _CHUNK_SIZE):
        chunk = candidates[start : start + _CHUNK_SIZE]
        nearest[start : start + chunk.shape[0]] = np.min(
            cdist(chunk, existing, "sqeuclidean"), axis=1
        )
    return int(np.argmax(nearest))


def sample_unit(
    n_samples: int,
    n_dim: int,
    config: BestCandidateConfig,
    rng: np.random.Generator,
    *,
    candidate_sampler: CandidateSampler = uniform_candidates,
) -> npt.NDArray[np.float64]:
    """Return a best candidate design in the unit cube.

    The first point is one uniform draw. The k-th point (``k >= 2``) is the
    best of ``config.candidates_per_point * (k - 1)`` fresh uniform
    candidates according to :func:`best_candidate_index`.

    Parameters
    ----------
    n_samples : int
        Number of points.
    n_dim : int
        Number of dimensions.
    config : BestCandidateConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.
    candidate_sampler : CandidateSampler, optional
        Replaces the uniform candidate generator (useful for testing).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)``.

    Examples
    --------
    >>> import numpy as np
    >>> sample_unit(3, 2, BestCandidateConfig(), np.random.default_rng(0)).shape
    (3, 2)
    """
    points = np.empty((n_samples, n_dim))
    points[0] = draw_candidates(candidate_sampler, 1, n_dim, rng)[0]
    for k in range(2, n_samples + 1):
        count = config.candidates_per_point * (k - 1)
        candidates = draw_candidates(candidate_sampler, count, n_dim, rng)
        points[k - 1] = candidates[best_candidate_index(candidates, points[: k - 1])]
    return points


def generate(
    n_samples: int,
    space: Space,
    config: BestCandidateConfig,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Generate a best candidate design in ``space``.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Target search space.
    config : BestCandidateConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    """
    return space.from_unit_cube(sample_unit(n_samples, space.n_dim, config, rng))
