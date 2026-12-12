"""Uniform candidate generation shared by the candidate-based strategies."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

CandidateSampler = Callable[[int, int, np.random.Generator], npt.NDArray[np.float64]]
"""Callable ``(count, n_dim, rng) -> array of shape (count, n_dim)`` in ``[0, 1]``."""


def uniform_candidates(
    count: int, n_dim: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Draw ``count`` uniform candidates in the unit cube.

    Parameters
    ----------
    count : int
        Number of candidates.
    n_dim : int
        Number of dimensions.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(count, n_dim)`` with values in ``[0, 1)``.
    """
    return rng.random((count, n_dim))


def draw_candidates(
    sampler: CandidateSampler, count: int, n_dim: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Call ``sampler`` and check that it returned the requested shape.

    Parameters
    ----------
    sampler : CandidateSampler
        Candidate generator.
    count : int
        Number of candidates to request.
    n_dim : int
        Number of dimensions.
    rng : numpy.random.Generator
        Source of randomness passed to ``sampler``.

    Returns
    -------
    numpy.ndarray
        The candidates as a ``float64`` array of shape ``(count, n_dim)``.

    Raises
    ------
    ValueError
        If ``sampler`` returned an array of another shape.
    """
    candidates = np.asarray(sampler(count, n_dim, rng), dtype=np.float64)
    if candidates.shape != (count, n_dim):
        raise ValueError(
            f"expected candidate sampler to return shape {(count, n_dim)}, "
            f"got {candidates.shape}"
        )
    return candidates
