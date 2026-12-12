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
import time
import zipfile
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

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
}
"""Better direction of every :class:`~optiseed.api.QualityReport` metric.

The keys are the report's fields except ``n_samples`` and ``n_dim``, in
report order.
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

MAX_CACHE_ENTRIES: Final[int] = 20
"""Number of method results kept by :func:`run_comparison`'s cache."""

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

    Examples
    --------
    >>> request = ComparisonRequest(2, api.Space([[0.0, 1.0]]),
    ...                             (("sobol", api.SobolConfig()),), 0)
    >>> request.methods
    ('sobol',)
    """

    n_samples: int
    space: api.Space
    configs: tuple[tuple[api.Method, api.Config], ...]
    seed: int | None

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
        Effective seed used by every method.
    seed_drawn : bool
        Whether ``seed`` was drawn because the seed input was blank.
    results : tuple of MethodResult
        One result per method, in the order of the request.

    Examples
    --------
    >>> request = build_comparison(n_samples=2, space=api.Space([[0.0, 1.0]]),
    ...                            methods=["sobol"], config_values={},
    ...                            seed_text="")
    >>> comparison = run_comparison(request, {})
    >>> comparison.seed_drawn, comparison.seed == comparison.results[0].design.seed
    (True, True)
    """

    seed: int
    seed_drawn: bool
    results: tuple[MethodResult, ...]


def metric_names() -> tuple[str, ...]:
    """Return the metric fields of :class:`~optiseed.api.QualityReport`.

    Returns
    -------
    tuple of str
        Every report field except ``n_samples`` and ``n_dim``, in report
        order.

    Examples
    --------
    >>> metric_names()[:2]
    ('centered_discrepancy', 'min_distance')
    """
    return tuple(
        field.name
        for field in dataclasses.fields(api.QualityReport)
        if field.name not in ("n_samples", "n_dim")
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

    Returns
    -------
    ComparisonRequest
        The validated inputs.

    Raises
    ------
    ValueError
        If no method is selected, a method repeats, or any value is invalid.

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
        n_samples=n_samples, space=space, configs=tuple(configs), seed=seed
    )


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
        Search space (bounds and names).
    method : Method
        Sampling method.
    config : Config
        Config of ``method`` (a frozen, hashable dataclass).
    seed : int
        Effective seed.

    Returns
    -------
    tuple
        A hashable key; equal keys give equal designs.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> key = cache_key(4, space, "sobol", api.SobolConfig(), 1)
    >>> key == cache_key(4, api.Space([[0.0, 1.0]]), "sobol", api.SobolConfig(), 1)
    True
    >>> key == cache_key(4, space, "sobol", api.SobolConfig(), 2)
    False
    """
    bounds = tuple(tuple(float(value) for value in row) for row in space.bounds)
    return (n_samples, bounds, space.names, method, config, seed)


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
    entering that seed.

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
        Called as ``on_method(position, method)`` before each method is
        looked up or sampled, for example to update a progress bar.
    clock : callable, default time.perf_counter
        Returns the current time in seconds.

    Returns
    -------
    Comparison
        The effective seed and one result per method.

    Raises
    ------
    ValueError
        If the request has no method, or :func:`optiseed.api.sample` rejects
        the inputs.

    Examples
    --------
    >>> request = build_comparison(n_samples=4, space=api.Space([[0.0, 1.0]]),
    ...                            methods=["sobol", "lhs"], config_values={},
    ...                            seed_text="3")
    >>> cache = {}
    >>> first = run_comparison(request, cache)
    >>> len(cache), run_comparison(request, cache) == first
    (2, True)
    """
    if not request.configs:
        raise ValueError("expected at least one method to compare, got none")
    seed = request.seed
    results: list[MethodResult] = []
    for position, (method, config) in enumerate(request.configs):
        if on_method is not None:
            on_method(position, method)
        result = None
        if seed is not None:
            result = cache.pop(
                cache_key(request.n_samples, request.space, method, config, seed),
                None,
            )
        if result is None:
            start = clock()
            design = api.sample(
                request.n_samples, request.space, method, config=config, seed=seed
            )
            seconds = clock() - start
            result = MethodResult(design, api.evaluate(design), seconds)
        seed = result.design.seed
        key = cache_key(request.n_samples, request.space, method, config, seed)
        cache[key] = result
        # Trim after every insertion so that a comparison failing part-way
        # cannot leave the cache above its limit.
        while len(cache) > MAX_CACHE_ENTRIES:
            del cache[next(iter(cache))]
        results.append(result)
    return Comparison(
        seed=results[0].design.seed,
        seed_drawn=request.seed is None,
        results=tuple(results),
    )


def metrics_table(comparison: Comparison) -> dict[str, list[str]]:
    """Return one row per method with every metric and the time, for display.

    Metric columns are headed by :func:`metric_header`. Values are formatted
    with six significant digits; undefined metrics are shown as ``None``; the
    best value of each metric (:func:`best_indices`) is followed by
    :data:`BEST_MARK`. The time column is not marked.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.

    Returns
    -------
    dict of str to list of str
        Columns ``"method"``, one per metric, and :data:`TIME_COLUMN`.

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
    """
    table: dict[str, list[str]] = {
        "method": [result.method for result in comparison.results]
    }
    for metric in metric_names():
        values: list[float | None] = [
            getattr(result.report, metric) for result in comparison.results
        ]
        best = best_indices(values, METRIC_DIRECTIONS[metric])
        table[metric_header(metric)] = [
            _format_metric(value, index in best) for index, value in enumerate(values)
        ]
    table[TIME_COLUMN] = [f"{result.seconds:.3g}" for result in comparison.results]
    return table


def _format_metric(value: float | None, best: bool) -> str:
    if value is None:
        return "None"
    text = f"{value:.6g}"
    return f"{text} {BEST_MARK}" if best else text


def metrics_csv(comparison: Comparison) -> bytes:
    """Serialize the comparison's metrics as a CSV table with raw numbers.

    There is one row per method, in the order of the comparison, with the
    columns ``method``, ``n_samples``, ``seed``, every metric of
    :func:`metric_names` under its plain name, and
    :data:`METRICS_CSV_TIME_COLUMN`. Floats are written with :func:`repr`, so
    they read back exactly; an undefined metric is an empty cell. Unlike
    :func:`metrics_table`, there are no arrows, best marks or rounding.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.

    Returns
    -------
    bytes
        UTF-8 CSV with a header row and one line per method, for a download button.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> report = api.QualityReport(2, 1, 0.1, 0.5, 0.25, None, 1 / 3)
    >>> header, row = metrics_csv(Comparison(0, False, (
    ...     MethodResult(design, report, 0.0125),))).decode().splitlines()
    >>> header.split(",")[:4]
    ['method', 'n_samples', 'seed', 'centered_discrepancy']
    >>> header.split(",")[-2:]
    ['maxpro_criterion', 'time_s']
    >>> row
    'sobol,2,0,0.1,0.5,0.25,,0.3333333333333333,0.0125'
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    metrics = metric_names()
    writer.writerow(("method", "n_samples", "seed", *metrics, METRICS_CSV_TIME_COLUMN))
    for result in comparison.results:
        values: list[float | None] = [
            getattr(result.report, metric) for metric in metrics
        ]
        writer.writerow(
            (
                result.method,
                result.design.n_samples,
                result.design.seed,
                *(_raw_number(value) for value in values),
                _raw_number(result.seconds),
            )
        )
    return buffer.getvalue().encode("utf-8")


def comparison_files(comparison: Comparison) -> dict[str, bytes]:
    """Return every downloadable file of a comparison, by file name.

    The files are ``metrics.csv`` (:func:`metrics_csv`) and, for every
    method in order, ``design-<method>.json`` and ``points-<method>.csv``,
    with the same bytes as :func:`optiseed.gui.state.design_json` and
    :func:`optiseed.gui.state.points_csv`. The per-method download buttons
    and :func:`zip_archive` share them, so each file is serialized once.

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
    >>> list(comparison_files(result))
    ['metrics.csv', 'design-sobol.json', 'points-sobol.csv']
    """
    files = {"metrics.csv": metrics_csv(comparison)}
    for result in comparison.results:
        files[f"design-{result.method}.json"] = state.design_json(result.design)
        files[f"points-{result.method}.csv"] = state.points_csv(result.design)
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


def comparison_zip(comparison: Comparison) -> bytes:
    """Bundle every file of a comparison into one ZIP archive.

    Shorthand for ``zip_archive(comparison_files(comparison))``; see
    :func:`comparison_files` for the members and :func:`zip_archive` for the
    fixed metadata that makes the bytes reproducible.

    Parameters
    ----------
    comparison : Comparison
        Result of :func:`run_comparison`.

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
    ['metrics.csv', 'design-sobol.json', 'points-sobol.csv']
    >>> data == comparison_zip(result)
    True
    """
    return zip_archive(comparison_files(comparison))


def _raw_number(value: float | None) -> str:
    return "" if value is None else repr(float(value))
