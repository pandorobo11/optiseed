"""Mitchell's best candidate sampling.

References
----------
Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray
tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157-164.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

from optiseed.core.config import BestCandidateConfig
from optiseed.core.space import Space
from optiseed.strategies._candidates import (
    CandidateSampler,
    draw_candidates,
    uniform_candidates,
)
from optiseed.strategies._greedy import (
    MAX_REDRAWS,
    Chosen,
    OutputCoordinates,
    identity_output,
    nearest_squared_distances,
)

# For the growing candidate batches, tree construction and queries pay
# off beyond a few hundred points. Pruning becomes less effective as d grows.
_TREE_MIN_POINTS: Final = 512
_TREE_MAX_DIM: Final = 5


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
    candidates according to
    :func:`~optiseed.strategies._greedy.best_candidate_index`.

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
    first = draw_candidates(candidate_sampler, 1, n_dim, rng)
    rest = augment_unit(
        first, n_samples - 1, config, rng, candidate_sampler=candidate_sampler
    )
    return np.concatenate((first, rest))


def augment_unit(
    existing: npt.NDArray[np.float64],
    n_new: int,
    config: BestCandidateConfig,
    rng: np.random.Generator,
    output: OutputCoordinates | None = None,
    *,
    candidate_sampler: CandidateSampler = uniform_candidates,
) -> npt.NDArray[np.float64]:
    """Return ``n_new`` best candidate points that extend ``existing``.

    The k-th new point (``k >= 1``) is the best of
    ``config.candidates_per_point * (n_existing + k - 1)`` fresh uniform
    candidates according to
    :func:`~optiseed.strategies._greedy.best_candidate_index`, measured against
    the existing points and the ``k - 1`` points added before it (the
    candidate farthest from its nearest such point; ties go to the smallest
    index). This is the rule of :func:`sample_unit` with the existing points
    in place of the first points. A candidate that coincides with an existing
    or added point (in the unit cube or in the coordinates of ``output``) is
    never selected; the next best candidate is taken instead. When every
    candidate coincides with an existing or added point (only possible when
    the seed is reused so that candidates repeat existing points, or through
    rounding in ``output``), the candidates are drawn again from ``rng``,
    at most :data:`~optiseed.strategies._greedy.MAX_REDRAWS` times.

    Parameters
    ----------
    existing : numpy.ndarray
        Existing points in the unit cube, shape ``(n_existing, n_dim)`` with
        ``n_existing >= 1``.
    n_new : int
        Number of points to add, ``n_new >= 0``.
    config : BestCandidateConfig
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
    >>> config = BestCandidateConfig()
    >>> augment_unit(existing, 3, config, np.random.default_rng(0)).shape
    (3, 2)
    """
    n_existing, n_dim = existing.shape
    chosen = Chosen(
        identity_output(existing) if output is None else output,
        n_new,
        by_coordinate=False,
    )
    points = np.empty((n_existing + n_new, n_dim))
    points[:n_existing] = existing
    for index in range(n_existing, n_existing + n_new):
        count = config.candidates_per_point * index
        for _ in range(MAX_REDRAWS + 1):
            candidates = draw_candidates(candidate_sampler, count, n_dim, rng)
            nearest = nearest_squared_distances(
                candidates,
                points[:index],
                use_tree=index >= _TREE_MIN_POINTS and n_dim <= _TREE_MAX_DIM,
            )
            best = _best_selectable(candidates, nearest, chosen)
            if best is not None:
                break
        else:
            raise ValueError(
                f"expected {n_new} new points distinct from the existing points, "
                f"got only {index - n_existing} after {MAX_REDRAWS} additional "
                "candidate draws"
            )
        points[index] = candidates[best]
        chosen.add(candidates[best])
    return points[n_existing:]


def _best_selectable(
    candidates: npt.NDArray[np.float64],
    nearest: npt.NDArray[np.float64],
    chosen: Chosen,
) -> int | None:
    """Return the farthest candidate that coincides with no chosen point, if any."""
    while True:
        best = int(np.argmax(nearest))
        if not nearest[best] > 0.0:
            return None
        if not chosen.conflicts(candidates[best]):
            return best
        nearest[best] = -np.inf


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
