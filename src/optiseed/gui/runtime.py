"""Rough runtime estimate of MaxPro designs, used to warn before a slow run.

MaxPro is the only method whose runtime grows quickly enough to make the GUI
feel stuck: cached swaps cost ``O(n)`` plus periodic ``O(n_free * n * d)``
refreshes (uncached swaps cost ``O(n * d)``), and the continuous
refinement costs ``O(n**2 * d)`` per evaluation (about 500 evaluations with
the default ``max_iterations=200``); augmentation first selects its starting
points greedily from ``100 * n_new`` candidates, which costs
``O(100 * n_new * (n_existing + n_new) * d)``. The estimate below models these
stages with constants calibrated on a single process of an Apple-silicon Mac. It
is **machine-dependent** and only meant to be right within a factor of about
two or three; it decides whether a warning is shown, nothing else.

This module uses the library only through :mod:`optiseed.api` and does not
import Streamlit.

Examples
--------
>>> config = api.MaxProConfig()
>>> estimate_maxpro_seconds(1500, 6, config) > SLOW_THRESHOLD_SECONDS
True
>>> maxpro_warning(16, 2, {"continuous": True}) is None
True
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

from optiseed import api
from optiseed.gui import state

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

# Mirrors optiseed.strategies.maxpro.AUGMENT_CANDIDATE_RATIO (pinned by
# tests/test_gui_runtime.py).
_AUGMENT_CANDIDATE_RATIO: Final[int] = 100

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


def estimate_maxpro_seconds(
    n_new: int,
    n_dim: int,
    config: api.MaxProConfig,
    *,
    n_existing: int = 0,
) -> float:
    """Return a rough estimate of the runtime of one MaxPro design, in seconds.

    The estimate is machine-dependent (calibrated on an Apple-silicon Mac)
    and only meant to be right within a factor of about two or three.

    Parameters
    ----------
    n_new : int
        Number of points being placed (``n_samples``, or ``n_new`` when
        augmenting).
    n_dim : int
        Number of dimensions.
    config : MaxProConfig
        MaxPro configuration; ``swap_iterations``, ``continuous`` and
        ``max_iterations`` are taken into account.
    n_existing : int, default 0
        Number of existing points kept fixed when augmenting.

    Returns
    -------
    float
        Estimated seconds.

    Examples
    --------
    >>> on = estimate_maxpro_seconds(500, 6, api.MaxProConfig())
    >>> off = estimate_maxpro_seconds(
    ...     500, 6, api.MaxProConfig(continuous=False))
    >>> 0 < off < on
    True
    """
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


def format_seconds(seconds: float) -> str:
    """Return a short, rounded duration such as ``"about 7 s"``.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Seconds below 90 s, whole minutes from 90 s on.

    Examples
    --------
    >>> format_seconds(6.4), format_seconds(200.0)
    ('about 6 s', 'about 3 min')
    """
    amount, unit = rounded_duration(seconds)
    return f"about {amount} {unit}"


@dataclass(frozen=True)
class SlowEstimate:
    """A MaxPro run estimated to be slow enough to warn about.

    Parameters
    ----------
    seconds : float
        Estimated runtime in seconds.
    continuous : bool
        Whether the continuous refinement is on (it decides the advice).
    """

    seconds: float
    continuous: bool


def maxpro_slow_estimate(
    n_new: int,
    n_dim: int,
    config_values: Mapping[str, object],
    *,
    n_existing: int = 0,
    repeats: int = 1,
    threshold: float = SLOW_THRESHOLD_SECONDS,
) -> SlowEstimate | None:
    """Return the estimate of a slow MaxPro run, or ``None`` if it is fast.

    Parameters are those of :func:`maxpro_warning`, which words the result
    in English; the GUI words it in the page's language.

    Parameters
    ----------
    n_new : int
        Number of points being placed.
    n_dim : int
        Number of dimensions.
    config_values : Mapping of str to object
        MaxPro config widget values, as accepted by
        :func:`optiseed.gui.state.build_config`.
    n_existing : int, default 0
        Number of existing points kept fixed when augmenting.
    repeats : int, default 1
        Number of MaxPro designs run one after another; the estimate is
        multiplied by it.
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
        n_new, n_dim, config, n_existing=n_existing
    )
    if seconds <= threshold:
        return None
    return SlowEstimate(seconds, config.continuous)


def maxpro_warning(
    n_new: int,
    n_dim: int,
    config_values: Mapping[str, object],
    *,
    n_existing: int = 0,
    repeats: int = 1,
    threshold: float = SLOW_THRESHOLD_SECONDS,
) -> str | None:
    """Return the GUI warning for a slow MaxPro run, or ``None``.

    Parameters
    ----------
    n_new : int
        Number of points being placed.
    n_dim : int
        Number of dimensions.
    config_values : Mapping of str to object
        MaxPro config widget values, as accepted by
        :func:`optiseed.gui.state.build_config`.
    n_existing : int, default 0
        Number of existing points kept fixed when augmenting.
    repeats : int, default 1
        Number of MaxPro designs run one after another (the **Repeats** of
        the Compare methods tab); the estimate is multiplied by it.
    threshold : float, default SLOW_THRESHOLD_SECONDS
        Estimated seconds above which a warning is returned.

    Returns
    -------
    str or None
        The warning text, or ``None`` when the estimate is at most
        ``threshold`` or the config values are invalid (their error is shown
        when the run is requested).

    Examples
    --------
    >>> maxpro_warning(1500, 6, {"continuous": True}) is not None
    True
    >>> maxpro_warning(100, 6, {"continuous": True}) is None
    True
    """
    estimate = maxpro_slow_estimate(
        n_new,
        n_dim,
        config_values,
        n_existing=n_existing,
        repeats=repeats,
        threshold=threshold,
    )
    if estimate is None:
        return None
    advice = (
        "turn off continuous or reduce the number of points"
        if estimate.continuous
        else "reduce the number of points or the swap iterations"
    )
    return (
        f"MaxPro may take {format_seconds(estimate.seconds)} for this design "
        f"(rough estimate; varies by machine). To speed it up, {advice}."
    )
