"""Rough runtime estimate of MaxPro designs, used to warn before a slow run.

MaxPro is the only method whose runtime grows quickly enough to make the GUI
feel stuck. In an all-continuous space (including log-scale parameters), cached
swaps cost ``O(n)`` plus periodic ``O(n_free * n * d)`` refreshes (uncached
swaps cost ``O(n * d)``), continuous refinement costs ``O(n**2 * d)`` per
evaluation (about 500 evaluations with the default ``max_iterations=200``), and
augmentation first selects its starting points greedily from ``100 * n_new``
candidates in ``O(100 * n_new * (n_existing + n_new) * d)`` time.

Spaces with any integer, discrete, categorical or boolean parameter use the
mixed-space MaxPro path, which evaluates pairwise terms in the log domain
throughout: the greedy augmentation start costs
``O(candidates * n_total * d)`` with candidates capped by the combinations a
finite space has left, and uncached annealing swaps recompute two rows of log
gaps in ``O(n_total * d)`` time, except for proposals that are skipped because
they exchange equal values or would repeat a row. The full criterion, which
costs ``O(pairs * d)``, is evaluated a few times whatever the swap budget is and
again at regular intervals during annealing. L-BFGS-B refinement runs only when
continuous columns exist and costs ``O(pairs * d)`` per evaluation; its number
of evaluations is estimated empirically from ``max_iterations`` and the number
of free continuous variables.

The estimate below models these stages with constants calibrated on a single
process of an Apple-silicon Mac. It is **machine-dependent** and only meant to
be right within a factor of about two or three; it decides whether a warning is
shown, nothing else.

This module uses the library only through :mod:`optiseed.api` and does not
import Streamlit.

Examples
--------
>>> config = api.MaxProConfig()
>>> estimate_maxpro_seconds(1500, 6, config) > SLOW_THRESHOLD_SECONDS
True
>>> maxpro_slow_estimate(16, 2, {"continuous": True}) is None
True
>>> mixed = api.Space.from_parameters(
...     (api.Continuous("x", 0, 1), api.Integer("n", 1, 20),
...      api.Categorical("c", ("a", "b", "c")), api.Boolean("on"))
... )
>>> estimate_maxpro_seconds(500, mixed, config) > SLOW_THRESHOLD_SECONDS
True
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from optiseed import api
from optiseed.gui import state

Ids = npt.NDArray[np.int64]

SLOW_THRESHOLD_SECONDS: Final[float] = 5.0
"""Estimated MaxPro runtime above which the GUI shows a warning."""

SWAP_SECONDS: Final[float] = 1.6e-9
"""Amortized seconds per cached swap per point per ``n_dim + 6``.

Includes initialization, objective refreshes and cache rebuilds. Calibrated
with default swap budgets on 50, 200, 1000 and 2000 points in 2, 5 and 10
dimensions. The dimension term accounts for the full pair passes.
"""

SWAP_DIM_OFFSET: Final[int] = 6
"""Dimension-independent share of a cached swap's per-point cost."""

SWAP_OVERHEAD_SECONDS: Final[float] = 7e-6
"""Fixed seconds per cached swap (Python overhead of one iteration)."""

# Mirrors the strategy's size limit. The minimum gaps are unknown before
# sampling, so approximate the numerical cutoff by 32 dimensions (roughly
# 650 / (3 * log(1000)) for minimum Latin gaps of order n**(-1.5)).
_SWAP_CACHE_BYTES: Final[int] = 64 * 1024**2
_SWAP_CACHE_DIM: Final[int] = 32

REFINE_SECONDS: Final[float] = 7e-7
"""Seconds of the continuous refinement per point pair and dimension.

Calibrated with the default ``max_iterations`` of :data:`REFINE_ITERATIONS`;
other values scale the estimate linearly.
"""

REFINE_ITERATIONS: Final[int] = 200
"""``max_iterations`` at which :data:`REFINE_SECONDS` was calibrated."""

REFINE_LOG_SECONDS: Final[float] = 4.5e-6
"""Seconds of the continuous refinement per point pair and dimension when the
pair products underflow and the refinement falls back to the slower
log-domain computation (from about :data:`REFINE_LOG_FULL_DIM` dimensions)."""

REFINE_LOG_START_DIM: Final[int] = 100
"""Dimension up to which the refinement costs :data:`REFINE_SECONDS`."""

REFINE_LOG_FULL_DIM: Final[int] = 150
"""Dimension from which the refinement costs :data:`REFINE_LOG_SECONDS`; the
cost is interpolated linearly in between."""

GREEDY_SECONDS: Final[float] = 5e-10
"""Seconds of augmentation's greedy start per candidate, per point it is
compared with, per ``n_dim + 2``. Timed separately with 100 existing points
and 1600 new ones, taking 0.53 s at two dimensions and 1.08 s at six."""

GREEDY_DIM_OFFSET: Final[int] = 2
"""Dimension-independent share of the greedy start's per-pair cost."""

GREEDY_LOG_SECONDS: Final[float] = 2.8e-9
"""Per-pair, per-dimension cost after switching to log scores."""

GREEDY_LOG_DIM: Final[int] = 190
"""Approximate onset of greedy score overflow for uniform candidates.
With 50 existing and 50 new points, the greedy start took 0.042 s at
180 dimensions and 0.27 s at 200. The transition depends on pool size
and the smallest gaps in the actual data."""

MIXED_GREEDY_SECONDS: Final[float] = 5e-9
"""Seconds of the mixed greedy start per candidate, per point it is compared
with, per ``n_dim + MIXED_GREEDY_DIM_OFFSET``.

Mixed greedy scoring always computes log MaxPro terms together with squared
distances and nominal masks. Calibrated on 5- and 10-dimensional mixed spaces
with 1 to 400 new points and 50 to 1000 existing points.
"""

MIXED_GREEDY_DIM_OFFSET: Final[int] = 5
"""Dimension-independent share of the mixed greedy start's per-pair cost
(``logaddexp``, minimum updates and candidate argmin)."""

MIXED_SWAP_SECONDS: Final[float] = 1.2e-8
"""Seconds per scored mixed annealing swap per total point per
``n_dim + MIXED_SWAP_DIM_OFFSET``.

Mixed annealing has no swap cache and evaluates log gaps before and after each
proposal (roughly twice the uncached continuous log-domain swap rate).
Calibrated across 2-, 5-, 10- and 20-dimensional mixed spaces with 50 to 800
total points.
"""

MIXED_SWAP_DIM_OFFSET: Final[int] = 7
"""Dimension-independent share of a mixed swap's per-point cost (``exp``,
``logaddexp`` reduction and row-deletion indexing)."""

MIXED_SWAP_OVERHEAD_SECONDS: Final[float] = 2e-5
"""Fixed seconds per scored mixed annealing swap (row deletion and NumPy
dispatch)."""

MIXED_ATTEMPT_SECONDS: Final[float] = 6.5e-6
"""Fixed seconds per proposed mixed annealing swap, scored or skipped (random
draws and duplicate-row set checks).

Measured in a full 1024-point space, where almost every proposal is skipped.
"""

MIXED_OBJECTIVE_SECONDS: Final[float] = 2e-9
"""Seconds per evaluation of the full mixed criterion without its gradient, per
point pair per ``n_dim + MIXED_OBJECTIVE_DIM_OFFSET``.

Calibrated on 5- to 12-dimensional mixed spaces with 60,000 to 50 million
pairs.
"""

MIXED_OBJECTIVE_DIM_OFFSET: Final[int] = 22
"""Dimension-independent share of a full criterion evaluation's per-pair cost
(pair indexing and ``logaddexp`` reduction)."""

MIXED_REFINE_EVAL_SECONDS: Final[float] = 1.05e-8
"""Seconds per mixed L-BFGS-B objective-and-gradient evaluation per point pair
per ``n_dim + MIXED_REFINE_DIM_OFFSET``.

Mixed refinement always evaluates log terms and accumulates gradients over all
``n_dim`` columns with unbuffered scatter (``np.add.at`` / ``np.subtract.at``).
Calibrated from measured refinement times and evaluation counts across 2-, 5-,
10- and 20-dimensional mixed spaces with 1,000 to 239,800 pairs.
"""

MIXED_REFINE_DIM_OFFSET: Final[int] = 6
"""Dimension-independent share of a mixed refinement evaluation's per-pair
cost (``logaddexp`` reduction, ``exp`` weights and scatter indexing)."""

MIXED_REFINE_EVALS_PER_ITER: Final[float] = 2.5
"""Approximate L-BFGS-B evaluations per ``max_iterations`` when refinement runs
to the iteration limit (about 500 evaluations at ``max_iterations=200``)."""

MIXED_REFINE_EVALS_PER_VAR: Final[float] = 2.0
"""Evaluation scale per free continuous variable (``n_new * n_continuous``).

Combined harmonically with ``MIXED_REFINE_EVALS_PER_ITER * max_iterations`` so
small continuous subproblems converge well below the iteration cap while large
ones approach it.
"""

# Mirrors optiseed.strategies.maxpro.AUGMENT_CANDIDATE_RATIO (pinned by
# tests/test_gui_runtime.py).
_AUGMENT_CANDIDATE_RATIO: Final[int] = 100
# The share of skipped swaps in a finite space is estimated from this many random
# proposals.
_SIMULATED_SWAPS: Final[int] = 20_000
# Mixed annealing recomputes the full criterion every max(1024, n_new) swaps
# (optiseed.strategies._mixed_maxpro._anneal).
_MIXED_REFRESH_SWAPS: Final[int] = 1024

# Mirrors MaxProConfig._swap_budget (pinned by tests/test_gui_runtime.py).
_SWAP_FACTOR: Final[int] = 10
_MIN_SWAPS: Final[int] = 1000
_MAX_SWAPS: Final[int] = 60000


def swap_budget(config: api.MaxProConfig, n_free: int, n_dim: int) -> int:
    """Return the number of annealing swaps MaxPro attempts.

    Mirrors the library's resolution of ``swap_iterations``: an explicit value
    is used as is, and ``None`` means ``min(max(10 * n_free * n_dim, 1000),
    60000)``.

    Parameters
    ----------
    config : MaxProConfig
        MaxPro configuration.
    n_free : int
        Number of points being placed.
    n_dim : int
        Number of dimensions.

    Returns
    -------
    int
        The swap budget.

    Examples
    --------
    >>> swap_budget(api.MaxProConfig(), 200, 6)
    12000
    >>> swap_budget(api.MaxProConfig(swap_iterations=30), 200, 6)
    30
    """
    if config.swap_iterations is not None:
        return config.swap_iterations
    return min(max(_SWAP_FACTOR * n_free * n_dim, _MIN_SWAPS), _MAX_SWAPS)


def _level_count(parameter: state.Parameter) -> int | None:
    """Return a parameter's number of levels, or ``None`` if it is continuous."""
    if isinstance(parameter, api.Continuous):
        return None
    if isinstance(parameter, api.Integer):
        return parameter.upper - parameter.lower + 1
    if isinstance(parameter, api.Boolean):
        return 2
    return len(parameter.levels)


def _row_ids(space: api.Space, points: npt.NDArray[np.float64]) -> Ids:
    """Return the number of each point in a finite space, last column fastest."""
    ids = np.zeros(len(points), dtype=np.int64)
    for column, parameter in enumerate(space.parameters):
        count = _level_count(parameter)
        assert count is not None
        codes = (
            np.searchsorted(parameter.levels, points[:, column])
            if isinstance(parameter, api.Discrete)
            else points[:, column] - space.bounds[column, 0]
        )
        ids = ids * count + codes.astype(np.int64)
    return ids


def _scored_swap_share(levels: list[int], used: Ids, n_free: int) -> float:
    """Return the share of swap proposals that are scored in a finite space.

    Annealing skips a proposal that exchanges equal values or would repeat a
    row. How often that happens depends on which combinations are ``used`` by
    existing points, so the rule is applied to random pairs of unused
    combinations. The other ``n_free - 2`` moving rows are taken to be spread
    evenly over the unused combinations.
    """
    capacity = math.prod(levels)
    # Fixed random numbers: the same input gives the same estimate.
    rng = np.random.default_rng(0)
    if capacity <= 4 * len(used):
        unused = np.setdiff1d(np.arange(capacity), used)
        a, b = rng.choice(unused, (2, _SIMULATED_SWAPS))
    else:
        a, b = rng.integers(capacity, size=(2, _SIMULATED_SWAPS))
        unused_pair = ~np.isin(a, used) & ~np.isin(b, used)
        a, b = a[unused_pair], b[unused_pair]
    a, b = a[a != b], b[a != b]
    columns = rng.integers(len(levels), size=len(a))
    counts = np.array(levels)[columns]
    stride = np.array([math.prod(levels[i + 1 :]) for i in range(len(levels))])[columns]
    # Exchanging the values of a column moves both rows by the same distance.
    shift = (b // stride % counts - a // stride % counts) * stride
    targets = np.stack((a + shift, b - shift))
    # Both rows are taken out first, so they may trade places. Otherwise both
    # targets must be free of existing points and of the other moving rows.
    trade = targets[0] == b
    others = capacity - len(used) - 2
    vacant = others - (n_free - 2)
    both_vacant = vacant * (vacant - 1) / max(others * (others - 1), 1)
    unused_targets = ~np.isin(targets, used).any(axis=0)
    scored = np.where(trade, 1.0, unused_targets * both_vacant) * (shift != 0)
    return float(scored.mean())


def _estimate_mixed_seconds(
    n_new: int,
    space: api.Space,
    config: api.MaxProConfig,
    *,
    n_existing: int,
    existing: npt.NDArray[np.float64] | None,
) -> float:
    """Return a rough runtime estimate for a mixed-space MaxPro design."""
    n_dim = space.n_dim
    n_total = n_new + n_existing
    if n_existing == 0 and n_new < 2:
        # A single point is returned as drawn: no annealing, no refinement.
        return 0.0
    levels = [_level_count(parameter) for parameter in space.parameters]
    finite = [count for count in levels if count is not None]
    n_continuous = len(levels) - len(finite)
    candidates = _AUGMENT_CANDIDATE_RATIO * n_new
    # Without occupied combinations, only swaps of equal values are skipped.
    share = (n_continuous + sum(1 - 1 / count for count in finite)) / n_dim
    if not n_continuous:
        capacity = math.prod(finite)
        used = np.empty(0, dtype=np.int64)
        # Without the points, existing rows count as evenly spread, like new ones.
        n_free = n_new + n_existing
        remaining = capacity - n_existing
        numbered = capacity < 2**62  # Combinations fit in 64-bit integers.
        if numbered and existing is not None:
            used = np.unique(_row_ids(space, existing))
            n_free = n_new
            remaining = capacity - len(used)
        if n_new > remaining:
            # Rejected before any work: there are not enough distinct points.
            return 0.0
        candidates = min(candidates, remaining)
        if numbered and n_new >= 2:
            share = _scored_swap_share(finite, used, n_free)
    pairs = n_new * n_existing + n_new * (n_new - 1) / 2
    seconds = 0.0
    evaluations = 0.0
    if n_existing:
        seconds += (
            MIXED_GREEDY_SECONDS
            * candidates
            * n_total
            * (n_dim + MIXED_GREEDY_DIM_OFFSET)
        )
    if n_new >= 2:
        swaps = swap_budget(config, n_new, n_dim)
        scored = swaps * share
        seconds += swaps * MIXED_ATTEMPT_SECONDS + scored * (
            MIXED_SWAP_SECONDS * n_total * (n_dim + MIXED_SWAP_DIM_OFFSET)
            + MIXED_SWAP_OVERHEAD_SECONDS
        )
        # Once before annealing, twice to compare the result with the start,
        # and at regular intervals in between. Two new rows among many existing
        # ones dominate the criterion, so that nearly every scored swap
        # evaluates it in full; with few existing points that costs little.
        evaluations += 3
        evaluations += scored / (1 if n_new == 2 else max(_MIXED_REFRESH_SWAPS, n_new))
    if config.continuous and n_continuous:
        budget = MIXED_REFINE_EVALS_PER_ITER * config.max_iterations
        by_vars = MIXED_REFINE_EVALS_PER_VAR * n_new * n_continuous
        evals = budget * by_vars / (budget + by_vars)
        seconds += (
            MIXED_REFINE_EVAL_SECONDS
            * pairs
            * (n_dim + MIXED_REFINE_DIM_OFFSET)
            * evals
        )
        # Before and after refinement.
        evaluations += 2
    seconds += (
        MIXED_OBJECTIVE_SECONDS
        * pairs
        * (n_dim + MIXED_OBJECTIVE_DIM_OFFSET)
        * evaluations
    )
    return seconds


def estimate_maxpro_seconds(
    n_new: int,
    space: int | api.Space,
    config: api.MaxProConfig,
    *,
    n_existing: int = 0,
    existing: npt.NDArray[np.float64] | None = None,
) -> float:
    """Return a rough estimate of the runtime of one MaxPro design, in seconds.

    The estimate is machine-dependent (calibrated on an Apple-silicon Mac)
    and only meant to be right within a factor of about two or three.

    Parameters
    ----------
    n_new : int
        Number of points being placed (``n_samples``, or ``n_new`` when
        augmenting).
    space : Space or int
        Search space, or a number of dimensions for an all-continuous space.
        Spaces with any integer, discrete, categorical or boolean parameter
        use the mixed-space model; spaces whose parameters are all continuous
        (including log-scale ones) use the continuous model.
    config : MaxProConfig
        MaxPro configuration; ``swap_iterations``, ``continuous`` and
        ``max_iterations`` are taken into account.
    n_existing : int, default 0
        Number of existing points kept fixed when augmenting.
    existing : numpy.ndarray, optional
        The existing points, valid for ``space``; ``n_existing`` is then their
        number. Only a finite space needs them, as they decide which
        combinations are left; ``None`` assumes distinct random points.

    Returns
    -------
    float
        Estimated seconds, or 0.0 when a finite space has too few combinations
        left for the new points, which the library rejects.

    Examples
    --------
    >>> on = estimate_maxpro_seconds(500, 6, api.MaxProConfig())
    >>> off = estimate_maxpro_seconds(
    ...     500, 6, api.MaxProConfig(continuous=False))
    >>> 0 < off < on
    True
    """
    if existing is not None:
        n_existing = len(existing)
    if isinstance(space, api.Space):
        if state.is_mixed(space):
            return _estimate_mixed_seconds(
                n_new,
                space,
                config,
                n_existing=n_existing,
                existing=existing,
            )
        n_dim = space.n_dim
    else:
        n_dim = space
    n_total = n_new + n_existing
    if n_existing == 0 and n_new < 2:
        # A single point is returned as drawn: no annealing, no refinement.
        return 0.0
    seconds = 0.0
    if n_existing:
        candidates = _AUGMENT_CANDIDATE_RATIO * n_new
        greedy = GREEDY_LOG_SECONDS if n_dim >= GREEDY_LOG_DIM else GREEDY_SECONDS
        seconds += greedy * candidates * n_total * (n_dim + GREEDY_DIM_OFFSET)
    # Annealing needs at least two points to swap.
    if n_new >= 2:
        swaps = swap_budget(config, n_new, n_dim)
        per_swap = (
            SWAP_SECONDS * n_total * (n_dim + SWAP_DIM_OFFSET) + SWAP_OVERHEAD_SECONDS
        )
        if (
            n_dim == 1
            or swaps < n_new
            or n_new * n_total * 8 > _SWAP_CACHE_BYTES
            or n_dim > _SWAP_CACHE_DIM
        ):
            # Original log-domain swap calibration.
            per_swap = 6e-9 * n_total * (n_dim + 4) + 1e-5
        seconds += swaps * per_swap
    if config.continuous:
        pairs = n_new * n_existing + n_new * (n_new - 1) / 2
        scale = config.max_iterations / REFINE_ITERATIONS
        seconds += refine_seconds_per_pair_dimension(n_dim) * pairs * n_dim * scale
    return seconds


def refine_seconds_per_pair_dimension(n_dim: int) -> float:
    """Return the refinement cost per point pair and dimension, in seconds.

    The refinement multiplies the per-dimension terms of every pair directly
    while the products stay well inside the floating-point range and falls
    back to a slower log-domain computation when they underflow, which
    happens for most pairs from about :data:`REFINE_LOG_FULL_DIM` dimensions.

    Parameters
    ----------
    n_dim : int
        Number of dimensions.

    Returns
    -------
    float
        :data:`REFINE_SECONDS` up to :data:`REFINE_LOG_START_DIM` dimensions,
        :data:`REFINE_LOG_SECONDS` from :data:`REFINE_LOG_FULL_DIM` on, and a
        linear interpolation in between.

    Examples
    --------
    >>> refine_seconds_per_pair_dimension(6) == REFINE_SECONDS
    True
    >>> refine_seconds_per_pair_dimension(300) == REFINE_LOG_SECONDS
    True
    """
    if n_dim <= REFINE_LOG_START_DIM:
        return REFINE_SECONDS
    if n_dim >= REFINE_LOG_FULL_DIM:
        return REFINE_LOG_SECONDS
    share = (n_dim - REFINE_LOG_START_DIM) / (
        REFINE_LOG_FULL_DIM - REFINE_LOG_START_DIM
    )
    return REFINE_SECONDS + share * (REFINE_LOG_SECONDS - REFINE_SECONDS)


def rounded_duration(seconds: float) -> tuple[int, Literal["s", "min"]]:
    """Return a duration rounded for display, with its unit.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    tuple of (int, {"s", "min"})
        Whole seconds (at least 1) below 90 s, whole minutes from 90 s on.

    Examples
    --------
    >>> rounded_duration(0.2), rounded_duration(6.4), rounded_duration(200.0)
    ((1, 's'), (6, 's'), (3, 'min'))
    """
    if seconds < 90:
        return max(round(seconds), 1), "s"
    return round(seconds / 60), "min"


@dataclass(frozen=True)
class SlowEstimate:
    """A MaxPro run estimated to be slow enough to warn about.

    Parameters
    ----------
    seconds : float
        Estimated runtime in seconds.
    continuous : bool
        Whether the continuous refinement runs (it decides the advice):
        ``False`` when ``continuous`` is off or the space has no continuous
        parameters.
    """

    seconds: float
    continuous: bool


def maxpro_slow_estimate(
    n_new: int,
    space: int | api.Space,
    config_values: Mapping[str, object],
    *,
    n_existing: int = 0,
    existing: npt.NDArray[np.float64] | None = None,
    repeats: int = 1,
    threshold: float = SLOW_THRESHOLD_SECONDS,
) -> SlowEstimate | None:
    """Return the estimate of a slow MaxPro run, or ``None`` if it is fast.

    The GUI words the result in the page's language.

    Parameters
    ----------
    n_new : int
        Number of points being placed.
    space : Space or int
        Search space, or a number of dimensions for an all-continuous space.
    config_values : Mapping of str to object
        MaxPro config widget values, as accepted by
        :func:`optiseed.gui.state.build_config`.
    n_existing : int, default 0
        Number of existing points kept fixed when augmenting.
    existing : numpy.ndarray, optional
        The existing points, as for :func:`estimate_maxpro_seconds`.
    repeats : int, default 1
        Number of MaxPro designs run one after another (the **Repeats** of
        the Compare methods tab); the estimate is multiplied by it.
    threshold : float, default SLOW_THRESHOLD_SECONDS
        Estimated seconds above which an estimate is returned.

    Returns
    -------
    SlowEstimate or None
        The estimate, or ``None`` when it is at most ``threshold`` or the
        config values are invalid (their error is shown when the run is
        requested).

    Examples
    --------
    >>> maxpro_slow_estimate(1500, 6, {"continuous": True}).continuous
    True
    >>> maxpro_slow_estimate(100, 6, {"continuous": True}) is None
    True
    """
    try:
        config = state.build_config("maxpro", config_values)
    except ValueError:
        return None
    assert isinstance(config, api.MaxProConfig)
    seconds = repeats * estimate_maxpro_seconds(
        n_new,
        space,
        config,
        n_existing=n_existing,
        existing=existing,
    )
    if seconds <= threshold:
        return None
    has_continuous = not isinstance(space, api.Space) or any(
        isinstance(p, api.Continuous) for p in space.parameters
    )
    return SlowEstimate(seconds, config.continuous and has_continuous)
