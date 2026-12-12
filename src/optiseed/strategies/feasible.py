"""Filter a single scrambled Sobol sequence in bounded batches."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core.constraint import ConstraintExpression, parse_constraint
from optiseed.core.feasible import FeasibleCandidates, FeasibleConfig
from optiseed.core.rng import make_generator, resolve_seed
from optiseed.core.space import Space
from optiseed.core.validation import validate_positive_int


def feasible_candidates(
    space: Space,
    constraint: str
    | ConstraintExpression
    | Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]],
    n_feasible: int,
    *,
    seed: int | None = None,
    config: FeasibleConfig | None = None,
) -> FeasibleCandidates:
    """Collect the first feasible rows of a scrambled Sobol sequence.

    Parameters
    ----------
    space : Space
        Search space.
    constraint : str, ConstraintExpression or callable
        Expression or vectorized function taking real coordinates of shape
        ``(m, space.n_dim)`` and returning a boolean array of shape ``(m,)``.
        For reproducibility, use a deterministic predicate acting row by row.
    n_feasible : int
        Positive pool size. Start with ten times the desired selection size.
    seed : int, optional
        Seed for scrambling. None draws and records an effective seed.
    config : FeasibleConfig, optional
        Evaluation budget.

    Returns
    -------
    FeasibleCandidates
        Exactly ``n_feasible`` rows and statistics for all evaluated batches.

    Raises
    ------
    ValueError
        If inputs are invalid or the evaluation budget is exhausted.

    Examples
    --------
    >>> from optiseed.api import select
    >>> space = Space([[0, 1], [0, 1]])
    >>> pool = feasible_candidates(space, "x0 + x1 <= 1", 40, seed=0)
    >>> select(pool.points, 4, space=space).points.shape
    (4, 2)
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected Space, got {type(space).__name__}")
    target = validate_positive_int(n_feasible, "n_feasible")
    if config is None:
        config = FeasibleConfig()
    if not isinstance(config, FeasibleConfig):
        raise ValueError(f"expected FeasibleConfig, got {type(config).__name__}")
    if isinstance(constraint, str):
        constraint = parse_constraint(constraint, space)
    text = None
    if isinstance(constraint, ConstraintExpression):
        if constraint.space != space:
            raise ValueError(
                "expected constraint for the same space, got different names or bounds"
            )
        text = constraint.text
    elif not callable(constraint):
        raise ValueError(
            f"expected constraint text or callable, got {type(constraint).__name__}"
        )

    if target > config.max_candidates:
        raise ValueError(
            f"expected n_feasible <= max_candidates ({config.max_candidates}), "
            f"got {target}"
        )

    effective = resolve_seed(seed)
    engine = qmc.Sobol(space.n_dim, scramble=True, rng=make_generator(effective))
    evaluated = accepted = 0
    chunks = []
    while evaluated < config.max_candidates:
        # Decompose an arbitrary remaining budget into powers of two.
        remaining = config.max_candidates - evaluated
        size = 1 << min(10, remaining.bit_length() - 1)
        batch = space.from_unit_cube(engine.random(size))
        batch.setflags(write=False)
        mask = constraint(batch)
        # A masked array would pass as an ndarray, but its masked entries
        # (such as the square root of a negative number) are not decisions.
        if not isinstance(mask, np.ndarray) or isinstance(mask, np.ma.MaskedArray):
            raise ValueError(
                f"expected boolean array of shape ({size},), got {type(mask).__name__}"
            )
        if mask.shape != (size,) or mask.dtype != np.bool_:
            raise ValueError(
                f"expected boolean array of shape ({size},), got "
                f"{mask.dtype} {mask.shape}"
            )
        evaluated += size
        count = int(np.count_nonzero(mask))
        if count:
            chunks.append(batch[mask][: target - accepted])
            accepted += count
            if accepted >= target:
                return FeasibleCandidates(
                    np.concatenate(chunks), space, effective, evaluated, accepted, text
                )
    raise ValueError(
        f"expected {target} feasible points, got {accepted} from {evaluated} "
        f"candidates "
        f"(feasible fraction {accepted / evaluated:.6g}). Increase max_candidates, "
        "reduce n_feasible or relax the constraint."
    )
