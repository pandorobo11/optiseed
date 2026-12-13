"""Configuration and results for constrained candidate generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from optiseed.core.space import Space
from optiseed.core.validation import (
    validate_points,
    validate_positive_int,
    validate_seed,
)


@dataclass(frozen=True)
class FeasibleConfig:
    """Evaluation limit for generating feasible candidates.

    Parameters
    ----------
    max_candidates : int, optional
        Maximum number of Sobol' points to test, from 1 up to ``2**30``.
        Defaults to ``2**20``.

    Examples
    --------
    >>> FeasibleConfig(max_candidates=512).max_candidates
    512
    """

    max_candidates: int = 2**20

    def __post_init__(self) -> None:
        limit = validate_positive_int(self.max_candidates, "max_candidates")
        if limit > 2**30:
            raise ValueError(f"expected max_candidates <= 2**30, got {limit}")
        object.__setattr__(self, "max_candidates", limit)


@dataclass(frozen=True, eq=False)
class FeasibleCandidates:
    """Feasible candidate points collected in scrambled Sobol' order.

    Parameters
    ----------
    points : numpy.ndarray
        Feasible points in real coordinates, copied to a read-only
        ``float64`` array.
    space : Space
        Search space.
    seed : int
        Effective seed used to scramble the Sobol' sequence.
    n_evaluated : int
        Total candidate points tested, including the complete final batch.
    n_accepted : int
        Total feasible points found before truncating to ``n_feasible``.
    constraint_text : str or None
        Original constraint expression, or ``None`` if a Python callable was
        passed.

    Examples
    --------
    >>> from optiseed.api import feasible_candidates
    >>> pool = feasible_candidates(Space([[0, 1]]), "x0 >= 0", 3, seed=0)
    >>> pool.points.shape, pool.feasible_fraction
    ((3, 1), 1.0)
    """

    points: npt.NDArray[np.float64]
    space: Space
    seed: int
    n_evaluated: int
    n_accepted: int
    constraint_text: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.space, Space):
            raise ValueError(f"expected Space, got {type(self.space).__name__}")
        points = validate_points(self.points, self.space.bounds)
        evaluated = validate_positive_int(self.n_evaluated, "n_evaluated")
        accepted = validate_positive_int(self.n_accepted, "n_accepted")
        if not len(points) <= accepted <= evaluated:
            raise ValueError(
                f"expected {len(points)} <= n_accepted <= {evaluated}, got {accepted}"
            )
        if self.constraint_text is not None and not isinstance(
            self.constraint_text, str
        ):
            raise ValueError(
                f"expected constraint_text as str or None, "
                f"got {type(self.constraint_text).__name__}"
            )
        points.setflags(write=False)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "seed", validate_seed(self.seed))
        object.__setattr__(self, "n_evaluated", evaluated)
        object.__setattr__(self, "n_accepted", accepted)

    @property
    def feasible_fraction(self) -> float:
        """Fraction of evaluated candidates that satisfied the constraint.

        Returns
        -------
        float
            ``n_accepted / n_evaluated``.
        """
        return self.n_accepted / self.n_evaluated
