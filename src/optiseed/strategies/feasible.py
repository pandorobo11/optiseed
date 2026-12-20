"""Filter constrained candidates in bounded batches."""

from __future__ import annotations

from collections.abc import Callable
from itertools import chain

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core._mixed import (
    capacity,
    capacity_description,
    decode_ids,
    draw_ids,
    format_count,
    from_grid,
)
from optiseed.core.constraint import (
    ConstraintExpression,
    _constraint_mask,
    _InfeasibleError,
    _resolve_constraint,
)
from optiseed.core.feasible import FeasibleCandidates, FeasibleConfig
from optiseed.core.rng import make_generator, resolve_seed
from optiseed.core.space import Continuous, Space, _log_unit
from optiseed.core.validation import validate_positive_int
from optiseed.strategies._hit_and_run import _batches, _supported, _unsupported
from optiseed.strategies._linprog import linprog

type _Array = npt.NDArray[np.float64]
type _Box = tuple[_Array, _Array]


def _sampling_box(constraint: ConstraintExpression) -> tuple[_Box | None, bool]:
    """Return optional unit bounds and whether the rows appear infeasible."""
    space = constraint.space
    a, b = constraint._linear_rows(relax_roundoff=True)
    if not len(b):
        return None, False
    lower, upper = space.bounds.T
    # Use linear unit variables even for log axes to preserve affine rows.
    # Scale rows to make HiGHS tolerances independent of declared units.
    with np.errstate(all="ignore"):
        matrix = a * (upper - lower)
        rhs = b - a @ lower
        scale = np.maximum(np.max(np.abs(matrix), axis=1), np.abs(rhs))
        scale[scale == 0] = 1
        matrix /= scale[:, None]
        rhs /= scale
    if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
        return None, False
    # HiGHS can drop tiny coefficients. Relax them explicitly using
    # min(a_j * u_j) = min(a_j, 0) for u_j in [0, 1].
    tiny = np.abs(matrix) <= 1e-9
    rhs -= np.where(tiny, np.minimum(matrix, 0), 0).sum(axis=1)
    matrix[tiny] = 0
    lo, hi = np.zeros(space.n_dim), np.ones(space.n_dim)
    objective = np.zeros(space.n_dim)
    # Also check feasibility when only finite coordinates occur in the rows.
    checked = False
    for k, parameter in enumerate(space.parameters):
        if not isinstance(parameter, Continuous):
            continue
        if checked and not matrix[:, k].any():
            continue
        for sign in (1, -1):
            objective[k] = sign
            result = linprog(
                objective,
                A_ub=matrix,
                b_ub=rhs,
                bounds=(0, 1),
                method="highs",
                options={
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
            # Presolve can report infeasibility even for a feasible system.
            # Discard all partial bounds and let the predicate decide.
            if not result.success:
                return None, result.status == 2
            checked = True
            # For y <= 0, y @ rhs + min((c - y @ A) @ u) is a lower
            # bound even with imperfect dual feasibility. Pad outwards by
            # ten solver tolerances and clip to the original unit interval.
            y = np.minimum(result.ineqlin.marginals, 0)
            residual = objective - y @ matrix
            bound = y @ rhs + np.minimum(residual, 0).sum() - 1e-8
            if sign == 1:
                lo[k] = max(0, bound)
            else:
                hi[k] = min(1, -bound)
        objective[k] = 0
        if parameter.scale == "log" and (lo[k] > 0 or hi[k] < 1):
            # The LP is affine in original units. Map its padded endpoints
            # monotonically into Sobol coordinates, allowing for rounding
            # both in reconstruction and in the logarithms.
            x = lower[k] + np.array([lo[k], hi[k]]) * (upper[k] - lower[k])
            x = np.nextafter(x, [lower[k], upper[k]])
            unit = _log_unit(parameter, np.clip(x, lower[k], upper[k]))
            lo[k] = max(0.0, unit[0] - 1e-12)
            hi[k] = min(1.0, unit[1] + 1e-12)
    if np.any(lo >= hi) or (not lo.any() and np.all(hi == 1)):
        return None, False
    return (lo, hi - lo), False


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
    """Generate feasible candidate points inside a constrained region.

    Rejection draws scrambled Sobol' batches or samples finite products without
    replacement. Keeps the first ``n_feasible`` passing points, skipping
    repeated mixed rows. Statistics include every row of the final batch.

    Linear inequalities in parsed expressions can tighten the Sobol'
    sampling box along continuous axes. Log axes retain logarithmic
    spacing inside the tightened bounds. The original predicate still tests
    every candidate. If any linear solve fails, sampling uses the declared
    bounds, as it always does for callables. A solver report of infeasibility
    adds a hint only if sampling exhausts the evaluation budget without
    accepting any candidate.

    On linear-scale continuous spaces with parsed constraints, automatic
    sampling keeps the rejection prefix and fills any shortfall by hit-and-run.
    A nonzero continuous coefficient in a numeric equality requires direct
    hit-and-run on such a space. The walk uses a band of relative half-width
    1e-9 instead of the predicate's 1e-6 (see
    :func:`~optiseed.api.parse_constraint`).
    In dimension ``d``, the log barrier near its minimum sets the scale of
    the walk. Up to 64 chains start at random interior points, discard
    ``10*d**2`` transitions and take every ``4*d``-th state thereafter.
    The target is uniform on the feasible region. Finite chains may be
    correlated and incompletely mixed.

    Parameters
    ----------
    space : Space
        Search space to sample from.
    constraint : str, ConstraintExpression or callable
        Constraint expression or vectorized callable taking read-only values and codes
        of shape ``(m, space.n_dim)`` and returning a boolean array of shape
        ``(m,)``. For reproducible results, use a deterministic row-by-row
        function.
    n_feasible : int
        Number of feasible candidates to collect. A good starting point is
        about ten times the number of points you plan to select.
    seed : int, optional
        Seed for candidate generation. ``None`` draws and records a
        fresh effective seed.
    config : FeasibleConfig, optional
        Sampler and per-phase budget (default ``2**20`` candidates each).

    Returns
    -------
    FeasibleCandidates
        Exactly ``n_feasible`` feasible points, along with the effective seed
        and evaluation counts for all tested batches.

    Raises
    ------
    ValueError
        If any input is invalid or the evaluation budget is reached before
        ``n_feasible`` feasible points are found.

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
    constraint = _resolve_constraint(constraint, space)
    text = constraint.text if isinstance(constraint, ConstraintExpression) else None

    if target > config.max_candidates:
        raise ValueError(
            f"expected n_feasible <= max_candidates ({config.max_candidates}), "
            f"got {target}"
        )

    expression = constraint if isinstance(constraint, ConstraintExpression) else None
    direct = config.sampler == "hit-and-run"
    supported = expression is not None and _supported(space)
    if expression is not None and expression._continuous_equality:
        if not supported:
            raise ValueError(
                "expected only linear-scale continuous parameters for an equality "
                f"with a continuous parameter, got {_unsupported(space)}; use a "
                "range instead of `==`, such as `0.99 <= a + b <= 1.01`"
            )
        if config.sampler == "rejection":
            raise ValueError(
                "expected sampler 'auto' or 'hit-and-run' for an equality with a "
                "continuous parameter, got 'rejection'; change the sampler or use "
                "a range instead of `==`"
            )
        direct = True
    if direct and expression is None:
        raise ValueError(
            "expected text constraints for sampler 'hit-and-run', got a callable; "
            "write the constraints as text, or use sampler 'auto' or 'rejection'"
        )
    if direct and not supported:
        raise ValueError(
            "expected only linear-scale continuous parameters for sampler "
            f"'hit-and-run', got {_unsupported(space)}; use sampler 'auto' or "
            "'rejection'"
        )

    effective = resolve_seed(seed)
    rng = make_generator(effective)
    size_limit = capacity(space) if space._mixed else None
    box, infeasible = (
        _sampling_box(expression)
        if not direct and size_limit is None and expression is not None
        else (None, False)
    )
    budget = (
        min(size_limit, config.max_candidates)
        if size_limit is not None
        else config.max_candidates
    )
    used: list[int] = []
    seen: set[tuple[float, ...]] = set()
    engine = (
        qmc.Sobol(space.n_dim, scramble=True, rng=rng)
        if not direct and size_limit is None
        else None
    )
    collected = 0
    evaluated = accepted = 0
    chunks = []
    while not direct and evaluated < budget:
        # Decompose an arbitrary remaining budget into powers of two.
        remaining = budget - evaluated
        size = 1 << min(10, remaining.bit_length() - 1)
        if size_limit is not None:
            batch = decode_ids(space, draw_ids(size_limit, used, size, rng))
        else:
            assert engine is not None
            unit = engine.random(size)
            if box is not None:
                offset, width = box
                unit = offset + unit * width
            batch = (
                from_grid(space, unit, 30, rng)
                if space._mixed
                else space.from_unit_cube(unit)
            )
        mask = _constraint_mask(constraint, batch)
        evaluated += size
        count = int(np.count_nonzero(mask))
        if count:
            accepted += count
            passed = batch[mask]
            if space._mixed and size_limit is None:
                keep = []
                for i, row in enumerate(passed):
                    if tuple(row) not in seen:
                        keep.append(i)
                        seen.add(tuple(row))
                passed = passed[keep]
            chunks.append(passed[: target - collected])
            collected += len(passed)
            if collected >= target:
                return FeasibleCandidates(
                    np.concatenate(chunks), space, effective, evaluated, accepted, text
                )
    rejection_accepted = accepted
    walk_error = ""
    if supported and config.sampler != "rejection":
        assert expression is not None
        draws = _batches(expression, rng, budget)
        try:
            first = next(draws)
        except ValueError as exc:
            if direct:
                raise
            infeasible = infeasible or isinstance(exc, _InfeasibleError)
            walk_error = f" Hit-and-run could not start: {exc}."
        else:
            for batch in chain((first,), draws):
                passed = batch[expression(batch)]
                evaluated += len(batch)
                accepted += len(passed)
                chunks.append(passed[: target - collected])
                collected += len(passed)
                if collected >= target:
                    return FeasibleCandidates(
                        np.concatenate(chunks),
                        space,
                        effective,
                        evaluated,
                        accepted,
                        text,
                        "hit-and-run" if direct else "both",
                    )
    # The solver's verdict can be numerical noise; never suggest that the
    # linear lines have no solution once any candidate satisfied them.
    if accepted:
        infeasible, walk_error = False, ""
    if infeasible:
        raise ValueError(
            "the linear constraint lines appear to have no solution inside the "
            f"bounds (0 of {evaluated} tested candidates passed); check the "
            "constraints or parameter bounds"
        )
    advice = "Raise `max_candidates`, lower `n_feasible`, or relax the constraint."
    if space._mixed:
        if size_limit is not None and evaluated == size_limit:
            noun = "point" if target == 1 else "points"
            hint = _exhaustion_hint(target, collected, size_limit, accepted < evaluated)
            raise ValueError(
                f"expected {format_count(target)} feasible {noun}, got {collected} "
                f"(evaluated {evaluated}, accepted {accepted}, unique {collected}). "
                "The finite space is exhausted. "
                f"{capacity_description(space, size_limit)} {hint}"
            )
        raise ValueError(
            f"expected {target} distinct feasible points, got {collected} from "
            f"{evaluated} candidates ({accepted} passed the constraint). {advice}"
        )
    summary = f"expected {target} feasible points, "
    if evaluated > budget:
        summary = (
            f"Rejection {summary}got {rejection_accepted} from {budget} candidates. "
            f"Hit-and-run accepted {accepted - rejection_accepted} of "
            f"{evaluated - budget}. Overall, "
        )
    raise ValueError(
        f"{summary}got {accepted} from {evaluated} "
        f"candidates "
        f"(feasible fraction {accepted / evaluated:.6g}). {advice}{walk_error}"
    )


def _exhaustion_hint(target: int, found: int, size: int, rejected: bool) -> str:
    """Name only the remedies that can work for an exhausted finite space.

    ``found`` feasible combinations exist; relaxing the constraint can raise
    that to at most ``size``, the number of combinations in the space.
    """
    fewer = f"request at most {_candidates(found)}"
    if not rejected:
        return f"{fewer.capitalize()}."
    if target <= size:
        return (
            f"{fewer.capitalize()} or relax the constraint."
            if found
            else ("Relax the constraint.")
        )
    relax = f"relax the constraint and request at most {_candidates(size)}"
    return f"{fewer.capitalize()}, or {relax}." if found else f"{relax.capitalize()}."


def _candidates(count: int) -> str:
    return f"{format_count(count)} candidate{'' if count == 1 else 's'}"
