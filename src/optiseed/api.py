"""Public API of optiseed.

This module re-exports the public data types defined in :mod:`optiseed.core`
and defines the public functions. The functions validate and normalize their
input, then delegate to the strategies, metrics and I/O layers. The command
line interface and the GUI use the library only through this module.

Examples
--------
>>> from optiseed.api import Space, evaluate, sample
>>> design = sample(8, Space([[0.0, 1.0], [-5.0, 5.0]]), "sobol", seed=0)
>>> design.points.shape
(8, 2)
>>> evaluate(design).n_samples
8
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from importlib import metadata
from os import PathLike

import numpy as np
import numpy.typing as npt
import scipy

from optiseed.core._mixed import Points, check_capacity
from optiseed.core.config import (
    BestCandidateConfig,
    Config,
    GFPConfig,
    LHSConfig,
    MaxProConfig,
    Method,
    SelectConfig,
    SelectCriterion,
    SobolConfig,
    config_from_dict,
    config_to_dict,
)
from optiseed.core.constraint import (
    ConstraintExpression,
    _constraint_mask,
    _resolve_constraint,
    parse_constraint,
)
from optiseed.core.design import Design, QualityReport
from optiseed.core.feasible import FeasibleCandidates, FeasibleConfig
from optiseed.core.rng import make_generator, resolve_seed
from optiseed.core.selection import Selection
from optiseed.core.space import (
    Boolean,
    Categorical,
    Continuous,
    Discrete,
    Integer,
    Space,
)
from optiseed.core.validation import validate_positive_int
from optiseed.io import csv_io, json_io
from optiseed.metrics import _mixed, covering
from optiseed.metrics.discrepancy import _centered_discrepancy
from optiseed.metrics.distance import _min_distance
from optiseed.metrics.maxpro import _maxpro_criterion
from optiseed.metrics.projection import _projection_2d_min_distance
from optiseed.strategies import registry
from optiseed.strategies.feasible import feasible_candidates
from optiseed.strategies.select import select_indices

__all__ = [
    "BestCandidateConfig",
    "Boolean",
    "Categorical",
    "Config",
    "ConstraintExpression",
    "Continuous",
    "Design",
    "Discrete",
    "FeasibleCandidates",
    "FeasibleConfig",
    "GFPConfig",
    "Integer",
    "LHSConfig",
    "MaxProConfig",
    "Method",
    "QualityReport",
    "SelectConfig",
    "SelectCriterion",
    "Selection",
    "SobolConfig",
    "Space",
    "augment",
    "evaluate",
    "evaluate_points",
    "feasible_candidates",
    "list_augment_methods",
    "list_methods",
    "load_design",
    "load_points",
    "load_space",
    "make_config",
    "parse_constraint",
    "sample",
    "save_design",
    "save_points",
    "save_space",
    "select",
]


def sample(
    n_samples: int,
    space: Space,
    method: Method,
    *,
    config: Config | None = None,
    seed: int | None = None,
) -> Design:
    """Generate a space-filling design.

    Mixed spaces return distinct rows. A finite product must have at least
    ``n_samples`` combinations. Discrete levels use equal-width bins or balanced
    LHS ranks. For up to ``2**20`` levels, grid counts per bin differ by at
    most one (relative bias at most ``2**-10`` on the Sobol' grid). Larger
    ranges use extra PCG64 digits for equal probabilities on a uniform grid.
    A short Sobol' prefix need not have uniform level counts.

    Parameters
    ----------
    n_samples : int
        Positive number of points (``bool`` is rejected).
    space : Space
        Search space to fill.
    method : {"sobol", "lhs", "gfp", "best-candidate", "maxpro"}
        Sampling method; see :func:`list_methods`.
    config : Config, optional
        Config dataclass of ``method``. ``None`` (the default) uses the
        method's default config, which is recorded in the returned design.
    seed : int, optional
        Seed with ``0 <= seed < 2**63``. ``None`` draws an effective seed from
        OS entropy. All randomness of the call is derived from one PCG64
        generator seeded with the effective seed.

    Returns
    -------
    Design
        The points together with the method, config, effective seed and the
        optiseed, NumPy and SciPy versions. Calling :func:`sample` again with
        the recorded method, config, seed and ``n_samples`` reproduces the
        points with the same package versions and environment.

    Raises
    ------
    ValueError
        If the method is unknown, the config does not belong to the method,
        or ``n_samples``, ``space`` or ``seed`` is invalid.
    RuntimeError
        If the installed optiseed version cannot be determined.

    Examples
    --------
    >>> space = Space([[0.0, 1.0], [-5.0, 5.0]])
    >>> design = sample(4, space, "lhs", config=LHSConfig(optimization=None), seed=7)
    >>> design.points.shape, design.seed
    ((4, 2), 7)
    >>> again = sample(4, space, design.method, config=design.config, seed=design.seed)
    >>> again == design
    True
    """
    spec = registry.get_method(method)
    count = validate_positive_int(n_samples, "n_samples")
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    if space._mixed:
        check_capacity(space, count)
    resolved = registry.resolve_config(
        spec.name, config, n_free=count, n_dim=space.n_dim
    )
    versions = _versions()
    effective_seed = resolve_seed(seed)
    points = registry.generate_points(
        spec.name, count, space, resolved, make_generator(effective_seed)
    )
    return Design(
        points=points,
        space=space,
        method=spec.name,
        config=resolved,
        seed=effective_seed,
        versions=versions,
    )


def augment(
    existing: npt.ArrayLike,
    n_new: int,
    space: Space,
    method: Method,
    *,
    config: Config | None = None,
    seed: int | None = None,
) -> Design:
    """Add space-filling points to an existing point set.

    The existing points can come from anywhere: earlier experiments, points
    chosen by hand, another tool, or a previous design. They are kept as
    they are, and ``n_new`` points are placed to fill the space around them.
    Mixed spaces require that many unused rows. Scoring uses normalized
    numeric gaps and nominal mismatches. MaxPro excludes fixed-fixed pairs
    and forbids new ties in continuous coordinates only.

    Parameters
    ----------
    existing : array_like
        Existing points of shape ``(n_existing, space.n_dim)`` with
        ``n_existing >= 1``, finite and within the bounds of ``space``, for
        example from :func:`load_points`. Duplicate points are allowed.
    n_new : int
        Positive number of points to add (``bool`` is rejected).
    space : Space
        Search space of the points.
    method : {"gfp", "best-candidate", "maxpro"}
        Method that places the new points; see
        :func:`list_augment_methods`. ``"sobol"`` and ``"lhs"`` are
        rejected, because their structure cannot be kept around an
        arbitrary point set. A Sobol' design generated by :func:`sample` can
        instead be extended by calling :func:`sample` with
        ``n_existing + n_new`` points and the same space, config and seed:
        the first ``n_existing`` points do not change.
    config : Config, optional
        Config dataclass of ``method``, with the same meaning and defaults as
        for :func:`sample`. ``None`` uses the default config.
    seed : int, optional
        Seed with ``0 <= seed < 2**63``; ``None`` draws an effective seed
        from OS entropy. All randomness comes from one PCG64 generator.

    Returns
    -------
    Design
        Design whose ``points`` are the existing points (first, unchanged
        as ``float64``) followed by the new ones, with
        ``n_existing = len(existing)``. Calling
        ``augment(design.points[:design.n_existing], design.n_samples -
        design.n_existing, design.space, design.method,
        config=design.config, seed=design.seed)`` reproduces the design with
        the same package versions and environment.

    Raises
    ------
    ValueError
        If the method is unknown or cannot augment, the config does not
        belong to the method, ``existing``, ``n_new``, ``space``, or ``seed``
        is invalid, or enough distinct points cannot be found (for example,
        when the bounds are extremely narrow).
    RuntimeError
        If the installed optiseed version cannot be determined.

    Examples
    --------
    >>> space = Space([[0.0, 10.0], [-1.0, 1.0]])
    >>> design = augment([[2.0, 0.5], [8.0, -0.5]], 4, space, "gfp", seed=3)
    >>> design.points.shape, design.n_existing
    ((6, 2), 2)
    >>> design.points[:2].tolist()
    [[2.0, 0.5], [8.0, -0.5]]
    >>> again = augment(design.points[:design.n_existing], 4, space, "gfp",
    ...                 config=design.config, seed=design.seed)
    >>> again == design
    True
    """
    spec = registry.get_method(method)
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    count = validate_positive_int(n_new, "n_new")
    if space._mixed:
        existing = space._validate_points(existing)
        check_capacity(space, count, existing)
    resolved = registry.resolve_config(
        spec.name, config, n_free=count, n_dim=space.n_dim
    )
    versions = _versions()
    effective_seed = resolve_seed(seed)
    old, new = registry.augment_points(
        spec.name, existing, count, space, resolved, make_generator(effective_seed)
    )
    return Design(
        points=np.concatenate((old, new)),
        space=space,
        method=spec.name,
        config=resolved,
        seed=effective_seed,
        versions=versions,
        n_existing=int(old.shape[0]),
    )


def select(
    candidates: npt.ArrayLike,
    n_samples: int,
    *,
    space: Space,
    existing: npt.ArrayLike | None = None,
    config: SelectConfig | None = None,
) -> Selection:
    """Select space-filling points from a finite candidate set.

    Use it when only some points are allowed or available: the feasible
    points of a constrained domain, the nodes of a discrete grid, or a pool
    of experiments that can be run. Points already chosen (``existing``) are
    taken into account but not returned.

    Parameters
    ----------
    candidates : array_like
        Candidates of shape ``(n_candidates, space.n_dim)``, finite and within
        the bounds of ``space``, for example from :func:`load_points`.
        Duplicate rows are allowed; only the first of equal rows can be
        selected.
    n_samples : int
        Number of points to select (``bool`` is rejected), at least 1 and at
        most the number of distinct candidates that differ from every
        existing point.
    space : Space
        Search space of the candidates; distances are measured in its unit
        cube.
    existing : array_like, optional
        Already chosen points of shape ``(n_existing, space.n_dim)`` with
        ``n_existing >= 1``, finite and within the bounds. They need not be
        candidates. Candidates equal to an existing point are never selected.
    config : SelectConfig, optional
        Selection config; ``None`` uses ``SelectConfig()`` (``"maxpro"``).

    Returns
    -------
    Selection
        The selected candidate indices in selection order, the selected
        points, the space, the config and ``n_existing``.

    Raises
    ------
    ValueError
        If ``candidates``, ``n_samples``, ``space``, ``existing`` or
        ``config`` is invalid, or fewer than ``n_samples`` selectable
        candidates exist.

    Notes
    -----
    Selection is deterministic and uses no seed. With ``"maximin"``, each
    step picks the candidate farthest (by Euclidean distance in the unit
    cube) from its nearest existing or already selected point. With
    ``"maxpro"``, each step picks the candidate that adds the least to the
    MaxPro criterion of the existing and selected points. When no existing
    points are given, the first point is the candidate nearest to the center
    of the unit cube.

    In mixed spaces the center uses numeric columns only (first candidate
    if none). Nominal mismatches contribute one to squared distance. When
    the space has both numeric and nominal columns, ``"maximin"`` scores
    each candidate by the smaller of its squared mixed distance and
    ``kappa**2`` times its squared distance over numeric columns, where
    ``kappa = 1.5 * min(T, n) ** (1/p)`` for ``T`` nominal-level
    combinations, ``p`` numeric columns, and ``n`` existing plus selected
    points. Ties in this score go to the larger squared mixed distance.
    MaxPro uses declared level counts in equation (9) of Joseph, Gul and Ba
    (2020). A step with only infinite scores falls back to maximin.

    In continuous spaces, for ``"maxpro"``, a dimension repeated among distinct rows
    of the candidates and existing points (such as a discrete grid)
    automatically uses the discrete numeric factor term of Joseph, Gul, and Ba
    (2020), so sharing a level is penalized without causing division by zero.
    Dimensions without repeated values use the continuous MaxPro term.

    Ties (including scores that differ only by floating-point rounding) are
    broken by candidate order, favoring the smaller candidate index.

    Examples
    --------
    >>> import numpy as np
    >>> space = Space([[0.0, 2.0], [0.0, 2.0]])
    >>> grid = [[x, y] for x in (0.0, 1.0, 2.0) for y in (0.0, 1.0, 2.0)]
    >>> selection = select(grid, 3, space=space)
    >>> selection.indices.tolist()
    [4, 0, 8]
    >>> selection.points[:2].tolist()
    [[1.0, 1.0], [0.0, 0.0]]
    >>> existing = np.array([[0.0, 0.0]])
    >>> after = select(grid, 2, space=space, existing=existing)
    >>> after.n_existing, after.points.tolist()
    (1, [[2.0, 2.0], [1.0, 1.0]])
    >>> spaced = select(grid, 5, space=space,
    ...                 config=SelectConfig(criterion="maximin"))
    >>> spaced.indices.tolist()
    [4, 0, 2, 6, 8]
    >>> report = evaluate_points(np.vstack([existing, after.points]), space=space)
    >>> report.n_samples
    3
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    resolved = SelectConfig() if config is None else config
    if not isinstance(resolved, SelectConfig):
        raise ValueError(
            f"expected config to be a SelectConfig, got {type(resolved).__name__}"
        )
    points, indices, n_existing = select_indices(
        candidates, n_samples, space, existing, resolved
    )
    return Selection(
        indices=indices,
        points=points[indices],
        space=space,
        config=resolved,
        n_existing=n_existing,
    )


def list_augment_methods() -> list[Method]:
    """Return the names of the methods that :func:`augment` accepts.

    Returns
    -------
    list of str
        Method names in canonical order.

    Examples
    --------
    >>> list_augment_methods()
    ['gfp', 'best-candidate', 'maxpro']
    """
    return registry.list_augment_methods()


def make_config(method: Method, /, **values: object) -> Config:
    """Build the config of ``method``, overriding selected default fields.

    Parameters
    ----------
    method : {"sobol", "lhs", "gfp", "best-candidate", "maxpro"}
        Sampling method.
    **values
        Field values of the method's config dataclass. Omitted fields keep
        their defaults.

    Returns
    -------
    Config
        The validated config dataclass of ``method``.

    Raises
    ------
    ValueError
        If the method is unknown, a field name does not belong to the method's
        config, or a value is invalid.

    Examples
    --------
    >>> make_config("gfp", candidate_ratio=20)
    GFPConfig(candidate_ratio=20)
    >>> make_config("maxpro", continuous=False)
    MaxProConfig(swap_iterations=None, continuous=False, max_iterations=200)
    """
    spec = registry.get_method(method)
    return config_from_dict(
        spec.name, {**config_to_dict(spec.default_config), **values}
    )


def evaluate(
    design: Design,
    *,
    constraint: str
    | ConstraintExpression
    | Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]]
    | None = None,
    reference_points: npt.ArrayLike | None = None,
) -> QualityReport:
    """Compute the quality metrics of a design.

    Passes the design points, space and region options to :func:`evaluate_points`.

    Parameters
    ----------
    design : Design
        Design to evaluate.
    constraint : str, ConstraintExpression or callable, optional
        For continuous equalities supply ``reference_points`` instead.
        Feasible region as in :func:`feasible_candidates`. All design rows
        contribute to distances, including those outside the region.
    reference_points : array_like, optional
        Finite region of possible points, mutually exclusive with ``constraint``.

    Returns
    -------
    QualityReport
        Metrics using normalized numeric gaps and nominal mismatches.
        Centered discrepancy requires all-continuous columns and neither
        region option.

    Raises
    ------
    ValueError
        If the design or region is invalid or no feasible probe is found.

    Examples
    --------
    >>> design = sample(8, Space([[0.0, 2.0]]), "lhs", seed=0)
    >>> evaluate(design, constraint="x0 <= 1").region_fraction
    0.5
    >>> evaluate(design) == evaluate_points(design.points, space=design.space)
    True
    """
    if not isinstance(design, Design):
        raise ValueError(f"expected a Design, got {type(design).__name__}")
    return evaluate_points(
        design.points,
        space=design.space,
        constraint=constraint,
        reference_points=reference_points,
    )


def evaluate_points(
    points: npt.ArrayLike,
    *,
    space: Space,
    constraint: str
    | ConstraintExpression
    | Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]]
    | None = None,
    reference_points: npt.ArrayLike | None = None,
) -> QualityReport:
    """Compute the quality metrics of a point set.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, space.n_dim)`` within the bounds of
        ``space``, for example from :func:`load_points`.
    space : Space
        Space defining numeric ranges and the full set of declared levels.
    constraint : str, ConstraintExpression or callable, optional
        For continuous equalities supply ``reference_points`` instead.
        Restrict covering probes as in :func:`feasible_candidates`. A callable
        receives read-only original values and codes of shape ``(m, space.n_dim)``
        and must return a boolean ndarray of shape ``(m,)``. Use a deterministic
        row-wise function. Infeasible design rows are counted and retained.
    reference_points : array_like, optional
        Nonempty finite region of shape ``(m, space.n_dim)`` in the same space.
        The radius is the exact maximum nearest-design distance over these
        rows. Mutually exclusive with ``constraint``.

    Returns
    -------
    QualityReport
        Metrics using normalized numeric gaps and nominal mismatches.
        Centered discrepancy requires all-continuous columns and neither
        region option.

    Raises
    ------
    ValueError
        If the space, points or region are invalid or no feasible probe is found.

    Notes
    -----
    Constrained coverage uses the first 16,384 feasible stream probes or
    as many as pass among 2**20 trials. Fewer probes can give a coarser
    lower bound. Feasible corners are added for continuous boxes of at most
    ten dimensions. Finite spaces of at most 16,384 rows are enumerated.

    Examples
    --------
    >>> report = evaluate_points([[0.0, 10.0], [5.0, 20.0]], space=Space(
    ...     [[0.0, 10.0], [10.0, 30.0]]))
    >>> report.min_distance
    0.7071067811865476
    >>> report.projection_2d_min_distance
    0.7071067811865476
    >>> evaluate_points([[0]], space=Space([[0, 10]]),
    ...                 reference_points=[[2], [5]]).covering_radius
    0.5
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    if constraint is not None and reference_points is not None:
        raise ValueError("expected constraint or reference_points, got both")
    values = space._validate_points(points)
    if constraint is not None:
        predicate = _resolve_constraint(constraint, space)
        if (
            isinstance(predicate, ConstraintExpression)
            and predicate._continuous_equality
        ):
            raise ValueError(
                "expected a constraint with positive volume, got an equality of "
                "continuous columns; pass reference_points instead"
            )
        infeasible = sum(
            len(batch) - int(np.count_nonzero(_constraint_mask(predicate, batch)))
            for batch in covering._batches(values)
        )
        stream = (
            _mixed.probes(space, constrained=True)
            if space._mixed
            else covering._stream(space.n_dim, covering.MAX_TESTED_PROBES)
        )
        probes = covering._ProbeFilter(space, predicate)
        result = _report(space, values, probes.filter(stream), full_box=False)
        return replace(
            result,
            n_infeasible=infeasible,
            region_fraction=probes.accepted / probes.tested,
        )
    if reference_points is not None:
        references = space._validate_points(reference_points)
        batches = covering._batches(references)
        if not space._mixed:
            batches = (space._to_unit_cube(batch) for batch in batches)
        return _report(space, values, batches, full_box=False)
    batches = (
        _mixed.probes(space) if space._mixed else covering._probe_batches(space.n_dim)
    )
    return _report(space, values, batches, full_box=True)


def _report(
    space: Space, values: Points, batches: Iterator[Points], *, full_box: bool
) -> QualityReport:
    """Consume probes in mixed original coordinates or continuous unit coordinates."""
    if space._mixed:
        return _mixed.report(space, values, batches)
    unit = space._to_unit_cube(values)
    distance = _min_distance(unit)
    return QualityReport(
        n_samples=int(unit.shape[0]),
        n_dim=int(unit.shape[1]),
        centered_discrepancy=_centered_discrepancy(unit) if full_box else None,
        min_distance=distance,
        covering_radius=covering._covering_radius(unit, batches),
        projection_2d_min_distance=(
            distance if unit.shape[1] == 2 else _projection_2d_min_distance(unit)
        ),
        maxpro_criterion=_maxpro_criterion(unit),
    )


def list_methods() -> list[Method]:
    """Return the names of all sampling methods.

    Returns
    -------
    list of str
        Method names in canonical order.

    Examples
    --------
    >>> list_methods()
    ['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']
    """
    return registry.list_methods()


def save_design(design: Design, path: str | PathLike[str]) -> None:
    """Save a design as JSON.

    The file uses schema version 2, with typed parameter definitions and typed
    point values.

    Parameters
    ----------
    design : Design
        Design to save.
    path : str or os.PathLike
        Destination file; it is overwritten if it exists.

    Raises
    ------
    ValueError
        If ``design`` is not a :class:`Design`.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> design = sample(4, Space([[0.0, 1.0]]), "sobol", seed=1)
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "design.json"
    ...     save_design(design, path)
    ...     load_design(path) == design
    True
    """
    json_io.write_design(design, path)


def load_design(path: str | PathLike[str]) -> Design:
    """Load a design saved by :func:`save_design`.

    Parameters
    ----------
    path : str or os.PathLike
        JSON file in the design schema version 2 layout, or in the version 1
        layout written for continuous spaces by optiseed 0.4.1 and earlier.

    Returns
    -------
    Design
        The design; its points equal the saved ones bit for bit.

    Raises
    ------
    ValueError
        If the file is not UTF-8 text, is not valid JSON, or does not describe
        a valid design.
    OSError
        If the file cannot be read.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> design = sample(4, Space([[0.0, 1.0], [-5.0, 5.0]]), "lhs", seed=5)
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "design.json"
    ...     save_design(design, path)
    ...     loaded = load_design(path)
    >>> loaded.method, loaded.seed, loaded == design
    ('lhs', 5, True)
    """
    return json_io.read_design(path)


def save_points(
    points: npt.ArrayLike, path: str | PathLike[str], *, space: Space
) -> None:
    """Save points as CSV with a header row of ``space.names``.

    Integer columns use decimal integers, categories use their labels and
    booleans use lowercase ``true`` and ``false``.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    path : str or os.PathLike
        Destination file; it is overwritten if it exists.
    space : Space
        Space of the points.

    Raises
    ------
    ValueError
        If ``space`` is not a :class:`Space` or the points are invalid for it.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> space = Space([[0.0, 1.0], [-5.0, 5.0]])
    >>> design = sample(4, space, "lhs", seed=3)
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "points.csv"
    ...     save_points(design.points, path, space=space)
    ...     bool((load_points(path, space=space) == design.points).all())
    True
    """
    csv_io.write_points(points, path, space)


def load_points(path: str | PathLike[str], *, space: Space) -> npt.NDArray[np.float64]:
    """Load points from a CSV file, for example to evaluate an external design.

    Parameters
    ----------
    path : str or os.PathLike
        CSV file whose header row equals ``space.names``.
    space : Space
        Space the points must belong to.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, space.n_dim)``.

    Raises
    ------
    ValueError
        If the header does not match, rows have inconsistent column counts, or
        a value is invalid for its parameter. The message names the offending line.
    OSError
        If the file cannot be read.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> space = Space([[0.0, 10.0], [100.0, 200.0]], ("width", "height"))
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "points.csv"
    ...     _ = path.write_text("width,height\\n2.5,150.0\\n7.5,125.0\\n")
    ...     points = load_points(path, space=space)
    >>> points.tolist()
    [[2.5, 150.0], [7.5, 125.0]]
    >>> evaluate_points(points, space=space).min_distance
    0.5590169943749475
    """
    return csv_io.read_points(path, space)


def save_space(space: Space, path: str | PathLike[str]) -> None:
    """Save a space as JSON, in the format read by :func:`load_space`.

    Parameters
    ----------
    space : Space
        Space to save.
    path : str or os.PathLike
        Destination file; it is overwritten if it exists.

    Raises
    ------
    ValueError
        If ``space`` is not a :class:`Space`.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> import json, pathlib, tempfile
    >>> space = Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "space.json"
    ...     save_space(space, path)
    ...     data = json.loads(path.read_text(encoding="utf-8"))
    ...     loaded = load_space(path)
    >>> data["schema_version"], data["parameters"][0]
    (2, {'kind': 'continuous', 'name': 'width', 'lower': 0.0, 'upper': 10.0})
    >>> loaded == space
    True
    """
    json_io.write_space(space, path)


def load_space(path: str | PathLike[str]) -> Space:
    """Load a space from a JSON file, such as one written by :func:`save_space`.

    Parameters
    ----------
    path : str or os.PathLike
        A version 2 file with ``parameters``, or an object with the key ``"bounds"``
        (a list of ``[lower, upper]`` pairs, one per dimension) and optionally
        ``"names"`` (a list of strings), for example
        ``{"bounds": [[0, 1], [-5, 5]], "names": ["width", "angle"]}``.

    Returns
    -------
    Space
        The space; without ``"names"``, the names ``x0, x1, ...`` are used.

    Raises
    ------
    ValueError
        If the file is not UTF-8 text, is not valid JSON, has invalid keys,
        or does not describe a valid space.
    OSError
        If the file cannot be read.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "space.json"
    ...     _ = path.write_text('{"bounds": [[0, 1], [-5, 5]], "names": ["a", "b"]}')
    ...     space = load_space(path)
    >>> space.names, space.bounds.tolist()
    (('a', 'b'), [[0.0, 1.0], [-5.0, 5.0]])
    """
    return json_io.read_space(path)


def _versions() -> Mapping[str, str]:
    try:
        optiseed_version = metadata.version("optiseed")
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "cannot determine the optiseed version: the package metadata is "
            "missing; install the optiseed package (see the README) or run "
            "`uv sync` in a checkout"
        ) from error
    return {
        "optiseed": optiseed_version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
