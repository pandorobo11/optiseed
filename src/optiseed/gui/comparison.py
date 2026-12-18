"""Comparison of several sampling methods on one space, for the GUI.

The **Compare methods** tab of the Streamlit page runs :func:`optiseed.api.sample`
for several methods with the same number of points, space and seed, and
compares their quality reports. Everything that can be decided without
Streamlit lives here as plain functions: building the validated request,
sharing one effective seed between the methods, caching results by their full
inputs, timing, and choosing the best value of every metric. The library is
used only through :mod:`optiseed.api`, and Streamlit is not imported.

When the seed is blank, the first method is sampled with ``seed=None``, so the
library draws the effective seed (:func:`optiseed.api.sample` records it in
``Design.seed``); every other method then uses that seed. The GUI does not
draw seeds itself.

A comparison can be repeated with several seeds to see how much the metrics
depend on the seed. Repeat 1 uses the effective seed; the seeds of the other
repeats are derived from it by :func:`repeat_seeds`. Every method uses the
same seed within a repeat. :func:`summarize` averages the metrics over the
repeats, and :func:`assess` gives an overall assessment (Pareto front and mean
rank) on a chosen :data:`FOCUS_METRICS` set.

Examples
--------
>>> request = build_comparison(
...     n_samples=4,
...     space=api.Space([[0.0, 1.0], [0.0, 1.0]]),
...     methods=["sobol", "lhs"],
...     config_values={},
...     seed_text="7",
... )
>>> result = run_comparison(request, {})
>>> [r.method for r in result.results], result.seed
(['sobol', 'lhs'], 7)
>>> result.results[1].design == api.sample(4, request.space, "lhs", seed=7)
True
"""

from __future__ import annotations

import csv
import dataclasses
import io
import math
import statistics
import time
import zipfile
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from optiseed import api
from optiseed.gui import state

Direction = Literal["lower", "higher"]
"""Whether a lower or a higher metric value is better."""

METRIC_DIRECTIONS: Final[Mapping[str, Direction]] = {
    "centered_discrepancy": "lower",
    "min_distance": "higher",
    "covering_radius": "lower",
    "projection_2d_min_distance": "higher",
    "maxpro_criterion": "lower",
    "numeric_min_distance": "higher",
}
"""Better direction of every :class:`~optiseed.api.QualityReport` metric.

The keys are the report's fields except ``n_samples``, ``n_dim`` and the
region fields (:data:`optiseed.gui.state.REGION_FIELDS`), in report order.
"""

DIRECTION_ARROWS: Final[Mapping[Direction, str]] = {"lower": "↓", "higher": "↑"}
"""Arrow shown next to a metric name for each direction."""

BEST_MARK: Final[str] = "★"
"""Mark appended to the best value of a metric in :func:`metrics_table`."""

TIME_COLUMN: Final[str] = "time [s]"
"""Column of :func:`metrics_table` with the wall-clock sampling time."""

METRICS_CSV_TIME_COLUMN: Final[str] = "time_s"
"""Column of :func:`metrics_csv` with the wall-clock sampling time in seconds."""

ZIP_TIMESTAMP: Final[tuple[int, int, int, int, int, int]] = (1980, 1, 1, 0, 0, 0)
"""Modification time of every member of :func:`comparison_zip` (fixed, so
the archive bytes depend only on the comparison)."""

ZIP_CREATE_SYSTEM_UNIX: Final[int] = 3
"""ZIP "made by" system of every member of :func:`zip_archive` (Unix), set
explicitly because :mod:`zipfile` otherwise records the current platform."""

MAX_REPEATS: Final[int] = 10
"""Largest number of repeats of one comparison."""

MAX_CACHE_ENTRIES: Final[int] = 60
"""Number of method results kept by :func:`run_comparison`'s cache.

Enough for every method (five) with :data:`MAX_REPEATS` repeats, with some
room for an earlier comparison, while keeping the session memory bounded.
"""

FOCUS_METRICS: Final[Mapping[str, tuple[str, ...]]] = {
    "All metrics": (
        "centered_discrepancy",
        "min_distance",
        "covering_radius",
        "projection_2d_min_distance",
        "maxpro_criterion",
        "numeric_min_distance",
    ),
    "Coverage": ("min_distance", "covering_radius", "numeric_min_distance"),
    "Projection": ("projection_2d_min_distance", "maxpro_criterion"),
    "Uniformity": ("centered_discrepancy",),
}
"""Metrics used by :func:`assess` for each focus, in report order.

``numeric_min_distance`` is a spacing metric like ``min_distance``, so it
belongs to ``"Coverage"``; it is assessed only for spaces that mix numeric
with categorical or boolean dimensions (see
:func:`optiseed.gui.state.hidden_metrics`).
"""

DEFAULT_FOCUS: Final[str] = "All metrics"
"""Focus of :func:`assess` unless another is chosen."""

MEAN_RANK_COLUMN: Final[str] = "mean rank"
"""Column of :func:`metrics_table` with the mean rank of :func:`assess`."""

PARETO_COLUMN: Final[str] = "Pareto"
"""Column of :func:`metrics_table` marking the Pareto front of :func:`assess`."""

PARETO_MARK: Final[str] = "✓"
"""Mark of a method on the Pareto front in :func:`metrics_table`."""

BEST_RELATIVE_TOLERANCE: Final[float] = 1e-12
"""Relative tolerance under which values tie for the best of a metric."""

CacheKey = tuple[Hashable, ...]
"""Key of one method result in the comparison cache; see :func:`cache_key`."""


@dataclass(frozen=True)
class ComparisonRequest:
    """Validated inputs of one comparison.

    Parameters
    ----------
    n_samples : int
        Number of points of every design.
    space : Space
        Search space shared by every method.
    configs : tuple of (Method, Config)
        Methods to compare with their configs, in display order; each method
        appears at most once.
    seed : int or None
        Seed shared by every method, or ``None`` to draw one.
    repeats : int, default 1
        Number of repeats, ``1 <= repeats <= MAX_REPEATS``; see
        :func:`repeat_seeds`.

    Examples
    --------
    >>> request = ComparisonRequest(2, api.Space([[0.0, 1.0]]),
    ...                             (("sobol", api.SobolConfig()),), 0)
    >>> request.methods, request.repeats
    (('sobol',), 1)
    """

    n_samples: int
    space: api.Space
    configs: tuple[tuple[api.Method, api.Config], ...]
    seed: int | None
    repeats: int = 1

    @property
    def methods(self) -> tuple[api.Method, ...]:
        """Return the compared methods in display order.

        Returns
        -------
        tuple of Method
            Method names.
        """
        return tuple(method for method, _ in self.configs)


@dataclass(frozen=True)
class MethodResult:
    """The design of one method in a comparison, with its quality report.

    Parameters
    ----------
    design : Design
        Design returned by :func:`optiseed.api.sample`.
    report : QualityReport
        Report of :func:`optiseed.api.evaluate` for ``design``.
    seconds : float
        Wall-clock time of :func:`optiseed.api.sample` in seconds (for
        display only).

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> MethodResult(design, api.evaluate(design), 0.5).method
    'sobol'
    """

    design: api.Design
    report: api.QualityReport
    seconds: float

    @property
    def method(self) -> api.Method:
        """Return the sampling method of the design.

        Returns
        -------
        Method
            ``design.method``.
        """
        return self.design.method


@dataclass(frozen=True)
class Comparison:
    """Result of :func:`run_comparison`.

    Parameters
    ----------
    seed : int
        Effective seed used by every method in repeat 1.
    seed_drawn : bool
        Whether ``seed`` was drawn because the seed input was blank.
    results : tuple of MethodResult
        Repeat 1: one result per method, in the order of the request.
    repeat_results : tuple of tuple of MethodResult, default ()
        Repeats 2, 3, ...: one result per method each, in the same order as
        ``results``.

    Examples
    --------
    >>> request = build_comparison(n_samples=2, space=api.Space([[0.0, 1.0]]),
    ...                            methods=["sobol"], config_values={},
    ...                            seed_text="")
    >>> comparison = run_comparison(request, {})
    >>> comparison.seed_drawn, comparison.seed == comparison.results[0].design.seed
    (True, True)
    >>> comparison.n_repeats
    1
    """

    seed: int
    seed_drawn: bool
    results: tuple[MethodResult, ...]
    repeat_results: tuple[tuple[MethodResult, ...], ...] = ()

    @property
    def runs(self) -> tuple[tuple[MethodResult, ...], ...]:
        """Return the results of every repeat, repeat 1 first.

        Returns
        -------
        tuple of tuple of MethodResult
            ``(results, *repeat_results)``.
        """
        return (self.results, *self.repeat_results)

    @property
    def n_repeats(self) -> int:
        """Return the number of repeats.

        Returns
        -------
        int
            ``1 + len(repeat_results)``.
        """
        return 1 + len(self.repeat_results)

    @property
    def seeds(self) -> tuple[int, ...]:
        """Return the seed of every repeat, repeat 1 first.

        Returns
        -------
        tuple of int
            Seed of the first design of each repeat.
        """
        return tuple(run[0].design.seed for run in self.runs)


def metric_names() -> tuple[str, ...]:
    """Return the metric fields of :class:`~optiseed.api.QualityReport`.

    Returns
    -------
    tuple of str
        Every report field except ``n_samples``, ``n_dim`` and the region
        fields (:data:`optiseed.gui.state.REGION_FIELDS`), in report order.

    Examples
    --------
    >>> metric_names()[:2]
    ('centered_discrepancy', 'min_distance')
    """
    return tuple(
        field.name
        for field in dataclasses.fields(api.QualityReport)
        if field.name not in ("n_samples", "n_dim", *state.REGION_FIELDS)
    )


def metric_header(metric: str) -> str:
    """Return a metric's column header: its name and direction arrow.

    Parameters
    ----------
    metric : str
        A key of :data:`METRIC_DIRECTIONS`.

    Returns
    -------
    str
        ``"<metric> ↓"`` when lower is better, ``"<metric> ↑"`` otherwise.

    Raises
    ------
    ValueError
        If ``metric`` has no direction.

    Examples
    --------
    >>> metric_header("covering_radius"), metric_header("min_distance")
    ('covering_radius ↓', 'min_distance ↑')
    """
    if metric not in METRIC_DIRECTIONS:
        raise ValueError(
            f"expected one of {', '.join(METRIC_DIRECTIONS)}, got {metric!r}"
        )
    return f"{metric} {DIRECTION_ARROWS[METRIC_DIRECTIONS[metric]]}"


def best_indices(values: Sequence[float | None], direction: Direction) -> set[int]:
    """Return the positions of the best values of one metric.

    ``None`` (an undefined metric) and NaN are never best. Values within a
    relative tolerance of :data:`BEST_RELATIVE_TOLERANCE` of the best tie, and
    all of them are returned. Nothing is best unless at least two values are
    defined, because a single value is not a comparison.

    Parameters
    ----------
    values : sequence of float or None
        One value per method.
    direction : {"lower", "higher"}
        Whether lower or higher values are better.

    Returns
    -------
    set of int
        Indices into ``values``.

    Raises
    ------
    ValueError
        If ``direction`` is neither ``"lower"`` nor ``"higher"``.

    Examples
    --------
    >>> sorted(best_indices([0.3, None, 0.1, 0.1], "lower"))
    [2, 3]
    >>> best_indices([0.3, None, 0.1], "higher")
    {0}
    >>> best_indices([None, 0.2], "lower")
    set()
    """
    if direction not in ("lower", "higher"):
        raise ValueError(f"expected direction 'lower' or 'higher', got {direction!r}")
    defined = {
        index: float(value)
        for index, value in enumerate(values)
        if value is not None and not math.isnan(value)
    }
    if len(defined) < 2:
        return set()
    pick = min if direction == "lower" else max
    best = pick(defined.values())
    return {
        index
        for index, value in defined.items()
        if value == best
        or math.isclose(value, best, rel_tol=BEST_RELATIVE_TOLERANCE, abs_tol=0.0)
    }


def build_comparison(
    *,
    n_samples: int,
    space: api.Space,
    methods: Sequence[str],
    config_values: Mapping[str, Mapping[str, object]],
    seed_text: str,
    repeats: int = 1,
) -> ComparisonRequest:
    """Convert the widget values of the comparison tab into a request.

    Each method is validated as by :func:`optiseed.gui.state.build_request`.

    Parameters
    ----------
    n_samples : int
        Value of the number-of-points widget.
    space : Space
        Search space, for example from
        :meth:`optiseed.gui.state.BoundsInput.to_space`.
    methods : sequence of str
        Selected method names, in display order (at least one, no repeats).
    config_values : Mapping of str to Mapping of str to object
        Config widget values by method; a missing method uses its defaults.
    seed_text : str
        Value of the seed text input; see :func:`optiseed.gui.state.parse_seed`.
    repeats : int, default 1
        Value of the repeats widget, ``1 <= repeats <= MAX_REPEATS``.

    Returns
    -------
    ComparisonRequest
        The validated inputs.

    Raises
    ------
    ValueError
        If no method is selected, a method repeats, ``repeats`` is out of
        range, or any value is invalid.

    Examples
    --------
    >>> request = build_comparison(
    ...     n_samples=8, space=api.Space([[0.0, 1.0]]), methods=["gfp"],
    ...     config_values={"gfp": {"candidate_ratio": 3}}, seed_text=" 5 ")
    >>> request.configs, request.seed
    ((('gfp', GFPConfig(candidate_ratio=3)),), 5)
    """
    if not methods:
        raise ValueError("expected at least one method to compare, got none")
    _validate_repeats(repeats)
    repeated = sorted({method for method in methods if list(methods).count(method) > 1})
    if repeated:
        raise ValueError(f"expected each method once, got repeated {repeated}")
    configs: list[tuple[api.Method, api.Config]] = []
    seed: int | None = None
    for method in methods:
        request = state.build_request(
            n_samples=n_samples,
            space=space,
            method=method,
            config_values=config_values.get(method, {}),
            seed_text=seed_text,
        )
        configs.append((request.method, request.config))
        seed = request.seed
    return ComparisonRequest(
        n_samples=n_samples,
        space=space,
        configs=tuple(configs),
        seed=seed,
        repeats=repeats,
    )


def _validate_repeats(repeats: object) -> None:
    if (
        isinstance(repeats, bool)
        or not isinstance(repeats, int)
        or not 1 <= repeats <= MAX_REPEATS
    ):
        raise ValueError(
            f"expected repeats to be an integer from 1 to {MAX_REPEATS}, "
            f"got {repeats!r}"
        )


def repeat_seeds(seed: int, repeats: int) -> tuple[int, ...]:
    """Return the seed of every repeat of a comparison.

    Repeat 1 uses ``seed`` itself, so one repeat gives the same results as a
    comparison without repeats. Repeat ``r >= 2`` uses word ``r - 2`` of
    ``numpy.random.SeedSequence(seed).generate_state(repeats - 1,
    dtype=numpy.uint64)``, shifted right by one bit so that it is a valid seed
    (``0 <= seed < 2**63``). The words do not depend on ``repeats``, so adding
    repeats keeps the seeds (and cached results) of the earlier ones.

    Parameters
    ----------
    seed : int
        Effective seed of repeat 1, ``0 <= seed < 2**63``.
    repeats : int
        Number of repeats, ``1 <= repeats <= MAX_REPEATS``.

    Returns
    -------
    tuple of int
        ``repeats`` seeds, ``seed`` first.

    Raises
    ------
    ValueError
        If ``seed`` is not a valid seed or ``repeats`` is out of range.

    Examples
    --------
    >>> repeat_seeds(7, 1)
    (7,)
    >>> seeds = repeat_seeds(7, 3)
    >>> seeds[0], seeds[:2] == repeat_seeds(7, 2)
    (7, True)
    >>> all(0 <= value < 2**63 for value in seeds)
    True
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError(f"expected a seed 0 <= seed < 2**63, got {seed!r}")
    _validate_repeats(repeats)
    words = np.random.SeedSequence(seed).generate_state(repeats - 1, dtype=np.uint64)
    return (seed, *(int(word) >> 1 for word in words))


def is_current(
    stored: ComparisonRequest | None, current: ComparisonRequest | None
) -> bool:
    """Return whether a stored comparison still belongs to the current inputs.

    A comparison is shown only for the inputs it was computed from. Requests
    are compared by value (number of points, space, methods with their
    configs, and the seed entered, or ``None`` for a blank seed), so a blank
    seed stays current although every press draws a new one.

    Parameters
    ----------
    stored : ComparisonRequest or None
        Request of the stored comparison, or ``None`` if there is none.
    current : ComparisonRequest or None
        Request built from the current inputs, or ``None`` if they are
        invalid.

    Returns
    -------
    bool
        ``True`` if both are set and equal.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> request = ComparisonRequest(2, space, (("sobol", api.SobolConfig()),), 0)
    >>> is_current(request, ComparisonRequest(
    ...     2, api.Space([[0.0, 1.0]]), (("sobol", api.SobolConfig()),), 0))
    True
    >>> is_current(request, ComparisonRequest(
    ...     3, space, (("sobol", api.SobolConfig()),), 0))
    False
    >>> is_current(request, None), is_current(None, request)
    (False, False)
    """
    return stored is not None and current is not None and stored == current


def cache_key(
    n_samples: int,
    space: api.Space,
    method: api.Method,
    config: api.Config,
    seed: int,
) -> CacheKey:
    """Return the cache key of one method result from all of its inputs.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Search space.
    method : Method
        Sampling method.
    config : Config
        Config of ``method`` (a frozen, hashable dataclass).
    seed : int
        Effective seed.

    Returns
    -------
    tuple
        A hashable key; equal keys give equal designs. The space enters as
        its immutable ``parameters`` tuple: names and bounds alone cannot
        tell apart kinds, level orders or middle levels.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> key = cache_key(4, space, "sobol", api.SobolConfig(), 1)
    >>> key == cache_key(4, api.Space([[0.0, 1.0]]), "sobol", api.SobolConfig(), 1)
    True
    >>> key == cache_key(4, space, "sobol", api.SobolConfig(), 2)
    False
    >>> def levels(*values):
    ...     space = api.Space.from_parameters((api.Discrete("d", values),))
    ...     return cache_key(4, space, "sobol", api.SobolConfig(), 1)
    >>> levels(0, 1, 3) == levels(0, 2, 3)
    False
    """
    return (n_samples, space.parameters, method, config, seed)


def run_comparison(
    request: ComparisonRequest,
    cache: MutableMapping[CacheKey, MethodResult],
    *,
    on_method: Callable[[int, api.Method], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Comparison:
    """Sample and evaluate every method of a request with one shared seed.

    With ``request.seed`` set, every method uses it. Otherwise the first
    method is sampled with ``seed=None`` and the effective seed it records is
    used for the others, so the comparison is fair and can be reproduced by
    entering that seed. With ``request.repeats > 1``, every method is then
    sampled again with each further seed of :func:`repeat_seeds`.

    Results are looked up in and stored into ``cache`` under
    :func:`cache_key`; a cached result keeps its original time. The cache is
    trimmed to the :data:`MAX_CACHE_ENTRIES` most recently used results.

    Parameters
    ----------
    request : ComparisonRequest
        Validated inputs.
    cache : MutableMapping
        Results by :func:`cache_key`, for example a dict in Streamlit's
        session state. Updated in place.
    on_method : callable or None, default None
        Called as ``on_method(step, method)`` before each method is looked up
        or sampled, for example to update a progress bar. ``step`` counts
        from 0 over all repeats (``repeat_index * n_methods + position``),
        up to ``repeats * n_methods - 1``.
    clock : callable, default time.perf_counter
        Returns the current time in seconds.

    Returns
    -------
    Comparison
        The effective seed and one result per method and repeat.

    Raises
    ------
    ValueError
        If the request has no method, its repeats are out of range, or
        :func:`optiseed.api.sample` rejects the inputs.

    Examples
    --------
    >>> request = build_comparison(n_samples=4, space=api.Space([[0.0, 1.0]]),
    ...                            methods=["sobol", "lhs"], config_values={},
    ...                            seed_text="3")
    >>> cache = {}
    >>> first = run_comparison(request, cache)
    >>> len(cache), run_comparison(request, cache) == first
    (2, True)
    >>> repeated = run_comparison(dataclasses.replace(request, repeats=3), cache)
    >>> len(cache), repeated.results == first.results, repeated.n_repeats
    (6, True, 3)
    """
    if not request.configs:
        raise ValueError("expected at least one method to compare, got none")
    _validate_repeats(request.repeats)
    count = len(request.configs)
    seed = request.seed
    runs: list[tuple[MethodResult, ...]] = []
    seeds: tuple[int | None, ...] = (seed,)
    for repeat_index in range(request.repeats):
        if repeat_index > 0:
            seed = seeds[repeat_index]
        results: list[MethodResult] = []
        for position, (method, config) in enumerate(request.configs):
            if on_method is not None:
                on_method(repeat_index * count + position, method)
            result = _method_result(request, method, config, seed, cache, clock)
            seed = result.design.seed
            results.append(result)
        runs.append(tuple(results))
        if repeat_index == 0:
            seeds = repeat_seeds(runs[0][0].design.seed, request.repeats)
    return Comparison(
        seed=runs[0][0].design.seed,
        seed_drawn=request.seed is None,
        results=runs[0],
        repeat_results=tuple(runs[1:]),
    )


def _method_result(
    request: ComparisonRequest,
    method: api.Method,
    config: api.Config,
    seed: int | None,
    cache: MutableMapping[CacheKey, MethodResult],
    clock: Callable[[], float],
) -> MethodResult:
    result = None
    if seed is not None:
        result = cache.pop(
            cache_key(request.n_samples, request.space, method, config, seed), None
        )
    if result is None:
        start = clock()
        design = api.sample(
            request.n_samples, request.space, method, config=config, seed=seed
        )
        seconds = clock() - start
        result = MethodResult(design, api.evaluate(design), seconds)
    key = cache_key(
        request.n_samples, request.space, method, config, result.design.seed
    )
    cache[key] = result
    # Trim after every insertion so that a comparison failing part-way cannot
    # leave the cache above its limit.
    while len(cache) > MAX_CACHE_ENTRIES:
        del cache[next(iter(cache))]
    return result


@dataclass(frozen=True)
class MethodSummary:
    """Metrics of one method averaged over the repeats of a comparison.

    Parameters
    ----------
    method : Method
        Sampling method.
    means : Mapping of str to float or None
        Mean of every metric of :func:`metric_names` over the repeats, or
        ``None`` when the metric is undefined in at least one repeat.
    sds : Mapping of str to float or None
        Sample standard deviation (``n - 1`` in the denominator) of every
        metric, or ``None`` with one repeat or an undefined mean.
    partial : tuple of str
        Metrics that are defined in some repeats but not in others (their
        mean is ``None``).
    mean_seconds : float
        Mean wall-clock sampling time in seconds.

    Examples
    --------
    >>> summary = MethodSummary("sobol", {"min_distance": 0.5},
    ...                         {"min_distance": None}, (), 0.1)
    >>> summary.means["min_distance"]
    0.5
    """

    method: api.Method
    means: Mapping[str, float | None]
    sds: Mapping[str, float | None]
    partial: tuple[str, ...]
    mean_seconds: float


@dataclass(frozen=True)
class Assessment:
    """Overall assessment of the methods of a comparison; see :func:`assess`.

    Parameters
    ----------
    focus : str
        Key of :data:`FOCUS_METRICS` that chose the metrics.
    metrics : tuple of str
        Metrics of the focus that were assessed (defined for every method).
    excluded : tuple of str
        Metrics of the focus left out because their mean is undefined for at
        least one method. Metrics that are not applicable to the space at all
        (:func:`optiseed.gui.state.inapplicable_metrics`) are in neither
        ``metrics`` nor ``excluded``.
    pareto : tuple of bool
        Whether each method, in comparison order, is on the Pareto front;
        empty when no metric was assessed.
    mean_ranks : tuple of float
        Mean rank of each method over ``metrics`` (1 is best); empty when no
        metric was assessed.

    Examples
    --------
    >>> Assessment("Uniformity", (), ("centered_discrepancy",), (), ()).assessed
    False
    """

    focus: str
    metrics: tuple[str, ...]
    excluded: tuple[str, ...]
    pareto: tuple[bool, ...]
    mean_ranks: tuple[float, ...]

    @property
    def assessed(self) -> bool:
        """Return whether at least one metric was assessed.

        Returns
        -------
        bool
            ``True`` if ``metrics`` is not empty.
        """
        return bool(self.metrics)


def summarize(comparison: Comparison) -> tuple[MethodSummary, ...]:
    """Average every metric and the time of each method over the repeats.

    A metric that is ``None`` (or NaN) in any repeat of a method is undefined
    for that method: its mean and standard deviation are ``None``, and it is
    listed in :attr:`MethodSummary.partial` when other repeats define it.
    Infinite values are kept: when some repeats are infinite with one sign,
    the mean is that infinity and the standard deviation is undefined; when
    both ``inf`` and ``-inf`` occur, the metric is undefined (and partial).

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.

    Returns
    -------
    tuple of MethodSummary
        One summary per method, in comparison order.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> first = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, 3.0)
    >>> second = api.QualityReport(2, 1, 0.3, 0.5, 0.25, 0.2, 3.0)
    >>> (summary,) = summarize(Comparison(0, False, (
    ...     MethodResult(design, first, 1.0),),
    ...     ((MethodResult(design, second, 2.0),),)))
    >>> summary.means["centered_discrepancy"], summary.sds["min_distance"]
    (0.2, 0.0)
    >>> summary.means["projection_2d_min_distance"], summary.partial
    (None, ('projection_2d_min_distance',))
    >>> summary.mean_seconds
    1.5
    >>> infinite = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, math.inf)
    >>> (summary,) = summarize(Comparison(0, False, (
    ...     MethodResult(design, first, 1.0),),
    ...     ((MethodResult(design, infinite, 2.0),),)))
    >>> summary.means["maxpro_criterion"], summary.sds["maxpro_criterion"]
    (inf, None)
    """
    summaries: list[MethodSummary] = []
    runs = comparison.runs
    for position, result in enumerate(comparison.results):
        means: dict[str, float | None] = {}
        sds: dict[str, float | None] = {}
        partial: list[str] = []
        for metric in metric_names():
            raw: list[float | None] = [
                getattr(run[position].report, metric) for run in runs
            ]
            values = [
                float(value)
                for value in raw
                if value is not None and not math.isnan(value)
            ]
            if len(values) < len(raw):
                means[metric] = sds[metric] = None
                if values:
                    partial.append(metric)
                continue
            infinite = {value for value in values if math.isinf(value)}
            if len(infinite) > 1:  # both inf and -inf: no meaningful mean
                means[metric] = sds[metric] = None
                partial.append(metric)
            elif infinite:
                means[metric] = infinite.pop()
                sds[metric] = None
            else:
                means[metric] = _mean(values)
                sds[metric] = _sample_sd(values) if len(values) > 1 else None
        summaries.append(
            MethodSummary(
                method=result.method,
                means=means,
                sds=sds,
                partial=tuple(partial),
                mean_seconds=statistics.fmean(run[position].seconds for run in runs),
            )
        )
    return tuple(summaries)


def _mean(values: Sequence[float]) -> float:
    """Return the mean of finite values without intermediate overflow."""
    try:
        return statistics.fmean(values)
    except OverflowError:
        # Exact rational arithmetic: the mean of finite floats is finite.
        return float(statistics.mean(values))


def _sample_sd(values: Sequence[float]) -> float:
    """Return the sample standard deviation of finite values (``inf`` if it
    overflows)."""
    try:
        return statistics.stdev(values)
    except OverflowError:
        scale = max(abs(value) for value in values)
        return statistics.stdev([value / scale for value in values]) * scale


def _tie(a: float, b: float) -> bool:
    return a == b or math.isclose(a, b, rel_tol=BEST_RELATIVE_TOLERANCE, abs_tol=0.0)


def _metric_ranks(column: Sequence[float], direction: Direction) -> list[float]:
    """Rank one metric's values from 1 (best), tied values sharing their
    average rank.

    The values are sorted from best to worst and split into tie groups once:
    a value joins the group of the value before it when the two are within
    :data:`BEST_RELATIVE_TOLERANCE`. Chaining adjacent values makes the
    grouping transitive, so the ranks are a consistent order that
    :func:`pareto_front` and :func:`mean_ranks` share.
    """
    sign = 1.0 if direction == "lower" else -1.0
    order = sorted(range(len(column)), key=lambda i: sign * column[i])
    ranks = [0.0] * len(column)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and _tie(column[order[stop - 1]], column[order[stop]]):
            stop += 1
        rank = (start + 1 + stop) / 2
        for index in order[start:stop]:
            ranks[index] = rank
        start = stop
    return ranks


def _rank_table(
    values: Sequence[Sequence[float]], directions: Sequence[Direction]
) -> list[list[float]]:
    """Return the per-metric ranks (rows: methods, columns: metrics)."""
    _check_values(values, directions)
    columns = [
        _metric_ranks([row[column] for row in values], direction)
        for column, direction in enumerate(directions)
    ]
    return [[ranks[index] for ranks in columns] for index in range(len(values))]


def _check_values(
    values: Sequence[Sequence[float]], directions: Sequence[Direction]
) -> None:
    for direction in directions:
        if direction not in ("lower", "higher"):
            raise ValueError(
                f"expected direction 'lower' or 'higher', got {direction!r}"
            )
    for index, row in enumerate(values):
        if len(row) != len(directions):
            raise ValueError(
                f"expected {len(directions)} value(s) per method as directions, "
                f"got {len(row)} for method {index}"
            )
        if any(math.isnan(value) for value in row):
            raise ValueError(f"expected values that are not NaN, got {list(row)}")


def pareto_front(
    values: Sequence[Sequence[float]], directions: Sequence[Direction]
) -> set[int]:
    """Return the methods that no other method dominates.

    Method ``a`` dominates method ``b`` when ``a`` is at least as good as
    ``b`` on every metric and better on at least one. Better and tied are
    decided by the per-metric ranks of :func:`mean_ranks` (tie groups of
    values within a relative tolerance of :data:`BEST_RELATIVE_TOLERANCE`,
    chained between neighbors), so methods with equal values do not
    dominate each other, dominance has no cycles, and the front is never
    empty when there is a method. Infinite values are allowed and compare as
    usual (``inf`` is worst for a lower-is-better metric).

    Parameters
    ----------
    values : sequence of sequence of float
        One row per method with one value per metric.
    directions : sequence of {"lower", "higher"}
        Better direction of each metric.

    Returns
    -------
    set of int
        Indices of the non-dominated methods (every method if there is no
        metric).

    Raises
    ------
    ValueError
        If a direction is unknown, a row has another length than
        ``directions``, or a value is NaN.

    Examples
    --------
    >>> sorted(pareto_front([[0.1, 0.5], [0.2, 0.9], [0.3, 0.4]],
    ...                     ["lower", "higher"]))
    [0, 1]
    >>> sorted(pareto_front([[1.0], [1.0]], ["lower"]))
    [0, 1]
    """
    ranks = _rank_table(values, directions)
    return {
        index
        for index, row in enumerate(ranks)
        if not any(
            all(a <= b for a, b in zip(other, row, strict=True))
            and any(a < b for a, b in zip(other, row, strict=True))
            for other in ranks
        )
    }


def mean_ranks(
    values: Sequence[Sequence[float]], directions: Sequence[Direction]
) -> list[float]:
    """Return each method's rank averaged over the metrics.

    Every metric ranks the methods from 1 (best) upwards; tied values share
    the average of their ranks. Ties are decided once per metric: sorted from
    best to worst, a value ties with the value before it when the two are
    within a relative tolerance of :data:`BEST_RELATIVE_TOLERANCE`, so a
    chain of close values forms one group. The ranks are then averaged over
    the metrics.

    Parameters
    ----------
    values : sequence of sequence of float
        One row per method with one value per metric.
    directions : sequence of {"lower", "higher"}
        Better direction of each metric (at least one).

    Returns
    -------
    list of float
        Mean rank of each method, in the order of ``values``.

    Raises
    ------
    ValueError
        If there is no metric, a direction is unknown, a row has another
        length than ``directions``, or a value is NaN.

    Examples
    --------
    >>> mean_ranks([[0.1, 0.5], [0.2, 0.9], [0.1, 0.4]], ["lower", "higher"])
    [1.75, 2.0, 2.25]
    """
    if not directions:
        raise ValueError("expected at least one metric to rank, got none")
    return [sum(row) / len(directions) for row in _rank_table(values, directions)]


def assess(comparison: Comparison, focus: str = DEFAULT_FOCUS) -> Assessment:
    """Assess the compared methods on the mean metrics of a focus.

    The metrics of ``focus`` (:data:`FOCUS_METRICS`) whose mean
    (:func:`summarize`) is defined for every method are assessed; the others
    are listed in :attr:`Assessment.excluded`, except metrics that are not
    applicable to the compared space
    (:func:`optiseed.gui.state.inapplicable_metrics`) or hidden for it
    (:func:`optiseed.gui.state.hidden_metrics`), which are left out of
    both. The time is never assessed.
    The assessment is relative to the compared methods only.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.
    focus : str, default DEFAULT_FOCUS
        A key of :data:`FOCUS_METRICS`.

    Returns
    -------
    Assessment
        Pareto front (:func:`pareto_front`) and mean ranks
        (:func:`mean_ranks`) of the methods.

    Raises
    ------
    ValueError
        If ``focus`` is unknown.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> good = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, 3.0)
    >>> bad = api.QualityReport(2, 1, 0.2, 0.4, 0.25, None, 2.0)
    >>> assessment = assess(Comparison(0, False, (
    ...     MethodResult(design, good, 0.0), MethodResult(design, bad, 0.0))),
    ...     "Coverage")
    >>> assessment.metrics, assessment.pareto, assessment.mean_ranks
    (('min_distance', 'covering_radius'), (True, False), (1.25, 1.75))
    >>> assess(Comparison(0, False, (MethodResult(design, good, 0.0),)),
    ...        "Projection").excluded
    ('projection_2d_min_distance',)
    """
    if focus not in FOCUS_METRICS:
        raise ValueError(
            f"expected focus to be one of {', '.join(FOCUS_METRICS)}, got {focus!r}"
        )
    summaries = summarize(comparison)
    skipped = {*inapplicable_metrics(comparison), *hidden_metrics(comparison)}
    applicable = [m for m in FOCUS_METRICS[focus] if m not in skipped]
    metrics = tuple(
        metric
        for metric in applicable
        if all(summary.means[metric] is not None for summary in summaries)
    )
    excluded = tuple(metric for metric in applicable if metric not in metrics)
    if not metrics:
        return Assessment(focus, metrics, excluded, (), ())
    values = [
        [_defined(summary.means[metric]) for metric in metrics] for summary in summaries
    ]
    directions = [METRIC_DIRECTIONS[metric] for metric in metrics]
    front = pareto_front(values, directions)
    return Assessment(
        focus=focus,
        metrics=metrics,
        excluded=excluded,
        pareto=tuple(index in front for index in range(len(summaries))),
        mean_ranks=tuple(mean_ranks(values, directions)),
    )


def inapplicable_metrics(comparison: Comparison) -> dict[str, str]:
    """Return the metrics not applicable to the designs of a comparison.

    Parameters
    ----------
    comparison : Comparison
        Results of :func:`run_comparison`.

    Returns
    -------
    dict of str to str
        The reason of each metric that is not applicable (see
        :func:`optiseed.gui.state.inapplicable_metrics`).
    """
    design = comparison.results[0].design
    return state.inapplicable_metrics(design.space, design.points.shape[0])


def hidden_metrics(comparison: Comparison) -> tuple[str, ...]:
    """Return the metrics left out of the comparison of a space.

    Parameters
    ----------
    comparison : Comparison
        Results of :func:`run_comparison`.

    Returns
    -------
    tuple of str
        Metrics of :func:`optiseed.gui.state.hidden_metrics` for the
        compared space.
    """
    return state.hidden_metrics(comparison.results[0].design.space)


def _defined(value: float | None) -> float:
    if value is None:  # pragma: no cover - filtered by the caller
        raise ValueError("expected a defined metric value, got None")
    return value


def metrics_table(
    comparison: Comparison,
    assessment: Assessment | None = None,
    *,
    not_applicable: str = state.NOT_APPLICABLE,
) -> dict[str, list[str]]:
    """Return one row per method with every metric and the time, for display.

    Metric columns are headed by :func:`metric_header`. Values are the means
    over the repeats (:func:`summarize`), formatted with six significant
    digits and, with more than one repeat, followed by ``± <sd>`` (the sample
    standard deviation with two significant digits). Undefined metrics are
    shown as ``None``, and metrics that are not applicable to the compared
    space (:func:`optiseed.gui.state.inapplicable_metrics`) as
    ``not_applicable``; metrics hidden for the space
    (:func:`optiseed.gui.state.hidden_metrics`) have no column. The best
    mean of each metric (:func:`best_indices`) is
    followed by :data:`BEST_MARK`. With an ``assessment`` that assessed at
    least one metric, the columns :data:`MEAN_RANK_COLUMN` (the best mean rank
    marked) and :data:`PARETO_COLUMN` (:data:`PARETO_MARK` for methods on the
    front) follow ``"method"``. The time column holds the mean time and is
    not marked.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.
    assessment : Assessment or None, default None
        Result of :func:`assess` for ``comparison``, or ``None`` for no
        assessment columns.
    not_applicable : str, default "not applicable"
        Text of a metric that is not applicable, in the page's language.

    Returns
    -------
    dict of str to list of str
        Columns ``"method"``, the assessment columns, one per metric, and
        :data:`TIME_COLUMN`.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> report = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, 3.0)
    >>> worse = api.QualityReport(2, 1, 0.2, 0.25, 0.25, None, 2.0)
    >>> table = metrics_table(Comparison(0, False, (
    ...     MethodResult(design, report, 0.0123), MethodResult(design, worse, 1.0))))
    >>> table["centered_discrepancy ↓"], table["min_distance ↑"]
    (['0.1 ★', '0.2'], ['0.5 ★', '0.25'])
    >>> table["covering_radius ↓"], table["projection_2d_min_distance ↑"]
    (['0.25 ★', '0.25 ★'], ['None', 'None'])
    >>> table["time [s]"]
    ['0.0123', '1']
    >>> repeated = Comparison(0, False, (MethodResult(design, report, 1.0),),
    ...                       ((MethodResult(design, worse, 2.0),),))
    >>> metrics_table(repeated)["centered_discrepancy ↓"]
    ['0.15 ± 0.071']
    """
    summaries = summarize(comparison)
    table: dict[str, list[str]] = {"method": [s.method for s in summaries]}
    if assessment is not None and assessment.assessed:
        best_rank = best_indices(list(assessment.mean_ranks), "lower")
        table[MEAN_RANK_COLUMN] = [
            f"{rank:.3g} {BEST_MARK}" if index in best_rank else f"{rank:.3g}"
            for index, rank in enumerate(assessment.mean_ranks)
        ]
        table[PARETO_COLUMN] = [
            PARETO_MARK if on_front else "" for on_front in assessment.pareto
        ]
    repeated = comparison.n_repeats > 1
    inapplicable = inapplicable_metrics(comparison)
    hidden = hidden_metrics(comparison)
    for metric in metric_names():
        if metric in hidden:
            continue
        if metric in inapplicable:
            table[metric_header(metric)] = [not_applicable] * len(summaries)
            continue
        means = [summary.means[metric] for summary in summaries]
        best = best_indices(means, METRIC_DIRECTIONS[metric])
        table[metric_header(metric)] = [
            _format_metric(
                summary.means[metric],
                summary.sds[metric] if repeated else None,
                index in best,
            )
            for index, summary in enumerate(summaries)
        ]
    table[TIME_COLUMN] = [f"{summary.mean_seconds:.3g}" for summary in summaries]
    return table


def _format_metric(value: float | None, sd: float | None, best: bool) -> str:
    if value is None:
        return "None"
    text = f"{value:.6g}"
    if sd is not None:
        text = f"{text} ± {sd:.2g}"
    return f"{text} {BEST_MARK}" if best else text


def metrics_csv(comparison: Comparison) -> bytes:
    """Serialize the metrics of every method and repeat as a CSV table.

    There is one row per method and repeat (the repeats of the first method,
    then those of the next, in comparison order), with the columns
    ``method``, ``repeat`` (from 1), ``n_samples``, ``seed``, every metric of
    :func:`metric_names` under its plain name, and
    :data:`METRICS_CSV_TIME_COLUMN`. Floats are written with :func:`repr`, so
    they read back exactly (an infinite metric as ``inf`` or ``-inf``); an
    undefined (``None`` or NaN) metric is an empty cell. The metric columns
    are the same for every space, so a metric hidden from
    :func:`metrics_table` (:func:`optiseed.gui.state.hidden_metrics`) is an
    empty column. Unlike :func:`metrics_table`, there are no arrows, best
    marks, means or rounding.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.

    Returns
    -------
    bytes
        UTF-8 CSV with a header row and one line per method and repeat, for a
        download button.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> report = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, 1 / 3)
    >>> header, row = metrics_csv(Comparison(0, False, (
    ...     MethodResult(design, report, 0.0125),))).decode().splitlines()
    >>> header.split(",")[:5]
    ['method', 'repeat', 'n_samples', 'seed', 'centered_discrepancy']
    >>> header.split(",")[-2:]
    ['numeric_min_distance', 'time_s']
    >>> row
    'sobol,1,2,0,0.1,0.5,0.25,,0.3333333333333333,,0.0125'
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    metrics = metric_names()
    writer.writerow(
        ("method", "repeat", "n_samples", "seed", *metrics, METRICS_CSV_TIME_COLUMN)
    )
    for position in range(len(comparison.results)):
        for repeat, run in enumerate(comparison.runs, start=1):
            result = run[position]
            values: list[float | None] = [
                getattr(result.report, metric) for metric in metrics
            ]
            writer.writerow(
                (
                    result.method,
                    repeat,
                    result.design.n_samples,
                    result.design.seed,
                    *(_raw_number(value) for value in values),
                    _raw_number(result.seconds),
                )
            )
    return buffer.getvalue().encode("utf-8")


def summary_csv(comparison: Comparison, focus: str = DEFAULT_FOCUS) -> bytes:
    """Serialize the summary and assessment of every method as a CSV table.

    There is one row per method, in comparison order, with the columns
    ``method``, ``repeats``, ``<metric>_mean`` and ``<metric>_sd`` for every
    metric of :func:`metric_names` (:func:`summarize`), ``time_s_mean``,
    ``mean_rank``, ``pareto`` (``true`` or ``false``) and ``focus``
    (:func:`assess`). Floats are written with :func:`repr` (an infinite mean
    as ``inf`` or ``-inf``); an undefined value (a metric undefined in some
    repeat, the standard deviation of one repeat or of infinite values, or
    the assessment when no metric of the focus is defined for every method)
    is an empty cell.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.
    focus : str, default DEFAULT_FOCUS
        A key of :data:`FOCUS_METRICS`.

    Returns
    -------
    bytes
        UTF-8 CSV with a header row and one line per method.

    Raises
    ------
    ValueError
        If ``focus`` is unknown.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> report = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, 1 / 3)
    >>> header, row = summary_csv(Comparison(0, False, (
    ...     MethodResult(design, report, 0.5),))).decode().splitlines()
    >>> header.split(",")[:4]
    ['method', 'repeats', 'centered_discrepancy_mean', 'centered_discrepancy_sd']
    >>> header.split(",")[-4:]
    ['time_s_mean', 'mean_rank', 'pareto', 'focus']
    >>> row.split(",")[:4], row.split(",")[-4:]
    (['sobol', '1', '0.1', ''], ['0.5', '1.0', 'true', 'All metrics'])
    """
    assessment = assess(comparison, focus)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    metrics = metric_names()
    writer.writerow(
        (
            "method",
            "repeats",
            *(f"{metric}_{kind}" for metric in metrics for kind in ("mean", "sd")),
            f"{METRICS_CSV_TIME_COLUMN}_mean",
            "mean_rank",
            "pareto",
            "focus",
        )
    )
    for index, summary in enumerate(summarize(comparison)):
        if assessment.assessed:
            rank = _raw_number(assessment.mean_ranks[index])
            pareto = "true" if assessment.pareto[index] else "false"
        else:
            rank = pareto = ""
        writer.writerow(
            (
                summary.method,
                comparison.n_repeats,
                *(
                    _raw_number(values[metric])
                    for metric in metrics
                    for values in (summary.means, summary.sds)
                ),
                _raw_number(summary.mean_seconds),
                rank,
                pareto,
                assessment.focus,
            )
        )
    return buffer.getvalue().encode("utf-8")


def fixed_files(comparison: Comparison) -> dict[str, bytes]:
    """Return the downloadable files of a comparison that do not depend on
    the focus.

    The files are ``metrics.csv`` (:func:`metrics_csv`) and, for every method
    in order, ``design-<method>.json`` and ``points-<method>.csv`` of repeat
    1, with the same bytes as :func:`optiseed.gui.state.design_json` and
    :func:`optiseed.gui.state.points_csv`.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.

    Returns
    -------
    dict of str to bytes
        File name to content, in archive order.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> result = Comparison(0, False, (
    ...     MethodResult(design, api.evaluate(design), 0.5),))
    >>> list(fixed_files(result))
    ['metrics.csv', 'design-sobol.json', 'points-sobol.csv']
    """
    files = {"metrics.csv": metrics_csv(comparison)}
    for result in comparison.results:
        files[f"design-{result.method}.json"] = state.design_json(result.design)
        files[f"points-{result.method}.csv"] = state.points_csv(result.design)
    return files


def comparison_files(
    comparison: Comparison,
    focus: str = DEFAULT_FOCUS,
    *,
    fixed: Mapping[str, bytes] | None = None,
) -> dict[str, bytes]:
    """Return every downloadable file of a comparison, by file name.

    The files are those of :func:`fixed_files`, with ``summary.csv``
    (:func:`summary_csv` with ``focus``) after ``metrics.csv``. The
    per-method download buttons and :func:`zip_archive` share them, so each
    file is serialized once; pass ``fixed`` to reuse the focus-independent
    files when only the focus changed.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.
    focus : str, default DEFAULT_FOCUS
        A key of :data:`FOCUS_METRICS`, for ``summary.csv``.
    fixed : Mapping of str to bytes or None, default None
        :func:`fixed_files` of ``comparison``, or ``None`` to serialize them.

    Returns
    -------
    dict of str to bytes
        File name to content, in archive order.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> result = Comparison(0, False, (
    ...     MethodResult(design, api.evaluate(design), 0.5),))
    >>> list(comparison_files(result))
    ['metrics.csv', 'summary.csv', 'design-sobol.json', 'points-sobol.csv']
    """
    if fixed is None:
        fixed = fixed_files(comparison)
    files = {
        "metrics.csv": fixed["metrics.csv"],
        "summary.csv": summary_csv(comparison, focus),
    }
    files.update((name, data) for name, data in fixed.items() if name not in files)
    return files


def zip_archive(files: Mapping[str, bytes]) -> bytes:
    """Bundle files into one ZIP archive with fixed metadata.

    Members are deflated, in the order of ``files``, with the fixed time
    :data:`ZIP_TIMESTAMP`, Unix permissions ``0o644`` and a Unix "made by"
    system, so the same files give the same archive bytes on every platform
    (with the same zlib).

    Parameters
    ----------
    files : Mapping of str to bytes
        Member name to content, for example from :func:`comparison_files`.

    Returns
    -------
    bytes
        The ZIP archive, for a download button.

    Examples
    --------
    >>> data = zip_archive({"a.txt": b"a"})
    >>> zipfile.ZipFile(io.BytesIO(data)).read("a.txt")
    b'a'
    >>> data == zip_archive({"a.txt": b"a"})
    True
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = ZIP_CREATE_SYSTEM_UNIX
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return buffer.getvalue()


def comparison_zip(comparison: Comparison, focus: str = DEFAULT_FOCUS) -> bytes:
    """Bundle every file of a comparison into one ZIP archive.

    Shorthand for ``zip_archive(comparison_files(comparison, focus))``; see
    :func:`comparison_files` for the members and :func:`zip_archive` for the
    fixed metadata that makes the bytes reproducible.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.
    focus : str, default DEFAULT_FOCUS
        A key of :data:`FOCUS_METRICS`, for ``summary.csv``.

    Returns
    -------
    bytes
        The ZIP archive, for a download button.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> result = Comparison(0, False, (
    ...     MethodResult(design, api.evaluate(design), 0.5),))
    >>> data = comparison_zip(result)
    >>> zipfile.ZipFile(io.BytesIO(data)).namelist()
    ['metrics.csv', 'summary.csv', 'design-sobol.json', 'points-sobol.csv']
    >>> data == comparison_zip(result)
    True
    """
    return zip_archive(comparison_files(comparison, focus))


def _raw_number(value: float | None) -> str:
    if value is None or math.isnan(value):
        return ""
    return repr(float(value))
