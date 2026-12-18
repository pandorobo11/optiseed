"""Candidate sources and constraints of the GUI's **Select** tab.

The Select tab takes its candidates either from a pool generated in the
sidebar space with :func:`optiseed.api.feasible_candidates` or from an
uploaded file, and an optional constraint text restricts both. This module
holds the Streamlit-free part of that: parsing the constraint text with
:func:`optiseed.api.parse_constraint`, the generated pool's request and its
one-entry cache, filtering uploaded candidates while remembering their row
numbers, and the pool download. The library is used only through
:mod:`optiseed.api`.

Examples
--------
>>> space = api.Space([[20.0, 80.0], [1.0, 5.0]], ("temperature", "pressure"))
>>> request = build_pool_request(space=space,
...                              constraint_text="temperature + 10*pressure <= 100",
...                              n_select=4, ratio=10, seed_text="0")
>>> request.n_feasible, request.constraint_text
(40, 'temperature + 10*pressure <= 100')
>>> pool = request.run()
>>> pool.points.shape, pool.seed
((40, 2), 0)
>>> bool((pool.points[:, 0] + 10 * pool.points[:, 1] <= 100).all())
True
"""

from __future__ import annotations

import hashlib
import json
import keyword
import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from optiseed import api
from optiseed.gui import state

GENERATE: Final[str] = "generate"
"""Source option id: generate a candidate pool in the sidebar space.

Option ids are language independent; the page shows a translated label.
"""

UPLOAD: Final[str] = "upload"
"""Source option id: read the candidates from an uploaded file."""

SOURCES: Final[tuple[str, ...]] = (GENERATE, UPLOAD)
"""Candidate source option ids of the Select tab, default first."""

DEFAULT_CANDIDATE_RATIO: Final[int] = 10
"""Default number of generated candidates per point to select."""

DEFAULT_MAX_CANDIDATES: Final[int] = api.FeasibleConfig().max_candidates
"""Default evaluation budget, that of :class:`optiseed.api.FeasibleConfig`."""

MAX_MAX_CANDIDATES: Final[int] = 2**30
"""Largest evaluation budget accepted by :class:`optiseed.api.FeasibleConfig`."""

type Sampler = Literal["auto", "rejection", "hit-and-run"]
"""Sampling method of :class:`optiseed.api.FeasibleConfig`."""

SAMPLERS: Final[tuple[Sampler, ...]] = ("auto", "rejection", "hit-and-run")
"""Sampling method option ids of the Select tab, default first.

They are the ``sampler`` values of :class:`optiseed.api.FeasibleConfig`; the
page shows a translated label.
"""

DEFAULT_SAMPLER: Final[Sampler] = api.FeasibleConfig().sampler
"""Default sampling method, that of :class:`optiseed.api.FeasibleConfig`."""

SYNTAX_HELP: Final[str] = (
    "One condition per line (all must hold). Use sidebar names (backticks "
    "for spaces or symbols, e.g. `` `temperature [K]` ``) or `x[0]`, "
    "`x[1]`, ... . Operators: `+`, `-`, `*`, `/`, `**`, `<`, `<=`, `>`, "
    "`>=` (chains like `0 <= a - b <= 3`), `and`, `or`, `not`, `()`. "
    "Functions: `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `min`, "
    "`max`; constants `pi`, `e`; `#` for comments. A whole line may be a "
    "linear equality between numeric parameters, such as `a + b + c == 1`."
)
"""Short description of the constraint syntax, shown as the text area's help."""

PLACEHOLDER_COMMENT: Final[str] = (
    "one condition per line; every line must hold; == for numeric linear equalities"
)
"""Comment line of :func:`constraint_placeholder` (English)."""

_RESERVED: Final[frozenset[str]] = frozenset(
    {"abs", "sqrt", "exp", "log", "sin", "cos", "tan", "min", "max", "pi", "e"}
)


def _always_feasible(points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    return np.ones(points.shape[0], dtype=np.bool_)


def quote_name(name: str, column: int) -> str:
    """Return how a constraint refers to a dimension.

    Parameters
    ----------
    name : str
        Dimension name.
    column : int
        0-based position of the dimension, used when the name contains a
        line break and so cannot be quoted.

    Returns
    -------
    str
        The bare name if it is a plain identifier, the name in backticks
        (embedded backticks doubled) otherwise, or ``x[column]``.

    Examples
    --------
    >>> quote_name("pressure", 1), quote_name("temperature [K]", 0)
    ('pressure', '`temperature [K]`')
    >>> quote_name("pi", 0), quote_name("a\\nb", 2)
    ('`pi`', 'x[2]')
    """
    if "\n" in name or "\r" in name:
        return f"x[{column}]"
    if name.isidentifier() and not keyword.iskeyword(name) and name not in _RESERVED:
        return name
    return "`" + name.replace("`", "``") + "`"


def constraint_placeholder(
    space: api.Space, *, comment: str = PLACEHOLDER_COMMENT
) -> str:
    """Return an example constraint in the names of a space.

    Parameters
    ----------
    space : Space
        Search space of the sidebar.
    comment : str, default PLACEHOLDER_COMMENT
        Text of the comment line, in the page's language.

    Returns
    -------
    str
        A condition on the first one or two numeric (continuous, integer or
        discrete) dimensions that cuts their range roughly in half (at the
        geometric mean of the bounds on a log scale), and a
        comment line. Without a numeric dimension, the condition tests the
        first categorical dimension for its first label, or is the first
        boolean dimension itself; codes of categories and booleans never
        enter arithmetic.

    Examples
    --------
    >>> space = api.Space([[20.0, 80.0], [1.0, 5.0]], ("temperature", "pressure"))
    >>> print(constraint_placeholder(space))
    temperature + pressure <= 53
    # one condition per line; every line must hold; == for numeric linear equalities
    >>> print(constraint_placeholder(api.Space([[0.0, 1.0]], ("a b",))))
    `a b` <= 0.5
    # one condition per line; every line must hold; == for numeric linear equalities
    >>> print(constraint_placeholder(api.Space.from_parameters(
    ...     (api.Continuous("Re", 1e4, 1e8, scale="log"),)), comment="..."))
    Re <= 1e+06
    # ...
    >>> mixed = api.Space.from_parameters(
    ...     (api.Categorical("solver", ("lbfgs", "adam")), api.Integer("depth", 1, 8)))
    >>> print(constraint_placeholder(mixed, comment="..."))
    depth <= 4.5
    # ...
    >>> print(constraint_placeholder(api.Space.from_parameters(
    ...     (api.Categorical("solver", ("lbfgs", "adam")),)), comment="..."))
    solver == "lbfgs"
    # ...
    """
    numeric = [
        column
        for column, parameter in enumerate(space.parameters)
        if not state.is_nominal(parameter)
    ]
    centers = space.bounds.mean(axis=1)
    for column, parameter in enumerate(space.parameters):
        if isinstance(parameter, api.Continuous) and parameter.scale == "log":
            # The middle of a log scale is the geometric mean of its bounds.
            centers[column] = math.exp(
                (math.log(parameter.lower) + math.log(parameter.upper)) / 2
            )
    if len(numeric) == 1:
        (column,) = numeric
        condition = (
            f"{quote_name(space.names[column], column)} <= {_rounded(centers[column])}"
        )
    elif numeric:
        first, second = numeric[:2]
        condition = (
            f"{quote_name(space.names[first], first)} + "
            f"{quote_name(space.names[second], second)} <= "
            f"{_rounded(centers[first] + centers[second])}"
        )
    else:
        parameter = space.parameters[0]
        name = quote_name(parameter.name, 0)
        if isinstance(parameter, api.Categorical):
            label = json.dumps(parameter.levels[0], ensure_ascii=False)
            condition = f"{name} == {label}"
        else:
            condition = name
    return f"{condition}\n# {comment}"


def _rounded(value: float) -> str:
    return f"{float(f'{value:.3g}'):g}" if math.isfinite(value) else "0"


def is_blank(text: str) -> bool:
    """Return whether a constraint text has no condition.

    Parameters
    ----------
    text : str
        Content of the constraints text area.

    Returns
    -------
    bool
        ``True`` if every line is blank or a ``#`` comment.

    Examples
    --------
    >>> is_blank("  \\n# only a comment"), is_blank("x0 <= 1  # comment")
    (True, False)
    """
    return all(
        not line.strip() or line.lstrip().startswith("#")
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    )


def parse_constraint(text: str, space: api.Space) -> api.ConstraintExpression | None:
    """Parse the constraints text area with :func:`optiseed.api.parse_constraint`.

    Parameters
    ----------
    text : str
        Content of the constraints text area.
    space : Space
        Search space of the sidebar.

    Returns
    -------
    ConstraintExpression or None
        The parsed conditions, or ``None`` if the text has none (see
        :func:`is_blank`).

    Raises
    ------
    ValueError
        If the text is not a valid constraint; the message gives the line
        and column.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0], [0.0, 1.0]], ("a", "b"))
    >>> parse_constraint("# none yet", space) is None
    True
    >>> parse_constraint("a + b <= 1", space).text
    'a + b <= 1'
    >>> parse_constraint("a + c <= 1", space)
    Traceback (most recent call last):
    ...
    ValueError: line 1, column 5: unknown name 'c', expected one of ('a', 'b')
    """
    if is_blank(text):
        return None
    return api.parse_constraint(text, space)


def n_feasible(ratio: int, n_select: int) -> int:
    """Return the size of the generated pool.

    Parameters
    ----------
    ratio : int
        Candidates per selected point, at least 1.
    n_select : int
        Number of points to select, at least 1.

    Returns
    -------
    int
        ``ratio * n_select``.

    Raises
    ------
    ValueError
        If either value is not a positive int.

    Examples
    --------
    >>> n_feasible(10, 15)
    150
    """
    for value, label in (
        (ratio, "the number of candidates per selected point"),
        (n_select, "the number of points to select"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"expected {label} to be an int, got {value!r}")
        if value < 1:
            raise ValueError(f"expected {label} to be >= 1, got {value}")
    return ratio * n_select


@dataclass(frozen=True)
class PoolRequest:
    """Validated arguments of one :func:`optiseed.api.feasible_candidates` call.

    Parameters
    ----------
    space : Space
        Search space.
    constraint : ConstraintExpression or None
        Parsed conditions, or ``None`` to sample the whole space.
    n_feasible : int
        Number of candidates to generate.
    seed : int or None
        Seed, or ``None`` to let the library draw one.
    max_candidates : int
        Evaluation budget per sampling method of
        :class:`optiseed.api.FeasibleConfig`.
    sampler : {"auto", "rejection", "hit-and-run"}, default "auto"
        Sampling method of :class:`optiseed.api.FeasibleConfig`. Without a
        constraint the whole space is sampled by the library's default
        method, and :func:`build_pool_request` stores ``"auto"``.

    Examples
    --------
    >>> request = PoolRequest(api.Space([[0.0, 1.0]]), None, 3, 0, 1024)
    >>> pool = request.run()
    >>> pool.points.shape, pool.constraint_text, pool.n_evaluated, pool.sampler
    ((3, 1), None, 1024, 'rejection')
    """

    space: api.Space
    constraint: api.ConstraintExpression | None
    n_feasible: int
    seed: int | None
    max_candidates: int
    sampler: Sampler = DEFAULT_SAMPLER

    @property
    def constraint_text(self) -> str | None:
        """Return the constraint text.

        Returns
        -------
        str or None
            The text of the parsed conditions, or ``None`` without any.
        """
        return None if self.constraint is None else self.constraint.text

    def run(self) -> api.FeasibleCandidates:
        """Generate the pool with :func:`optiseed.api.feasible_candidates`.

        Without a constraint every evaluated row is accepted, so the pool is
        the first ``n_feasible`` rows of one scrambled Sobol sequence, and
        its ``constraint_text`` is ``None``; the library's default sampling
        method is used then, whatever :attr:`sampler` says.

        Returns
        -------
        FeasibleCandidates
            The pool, its effective seed, its statistics and the sampling
            methods used.

        Raises
        ------
        ValueError
            If too few rows pass the constraint within the budget, or the
            sampling method does not support the space or the constraint.
        """
        if self.constraint is None:
            return api.feasible_candidates(
                self.space,
                _always_feasible,
                self.n_feasible,
                seed=self.seed,
                config=api.FeasibleConfig(max_candidates=self.max_candidates),
            )
        return api.feasible_candidates(
            self.space,
            self.constraint,
            self.n_feasible,
            seed=self.seed,
            config=api.FeasibleConfig(
                max_candidates=self.max_candidates, sampler=self.sampler
            ),
        )


def build_pool_request(
    *,
    space: api.Space,
    constraint_text: str,
    n_select: int,
    ratio: int,
    seed_text: str,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    sampler: str = DEFAULT_SAMPLER,
) -> PoolRequest:
    """Convert the Select tab's generation inputs into a :class:`PoolRequest`.

    Parameters
    ----------
    space : Space
        Search space of the sidebar.
    constraint_text : str
        Content of the constraints text area; blank means the whole space.
    n_select : int
        Number of points to select.
    ratio : int
        Candidates per selected point.
    seed_text : str
        Seed text of the sidebar; blank lets the library draw a seed.
    max_candidates : int, default DEFAULT_MAX_CANDIDATES
        Evaluation budget per sampling method.
    sampler : str, default DEFAULT_SAMPLER
        Sampling method, one of :data:`SAMPLERS`. It only matters with a
        constraint; without one the request stores ``"auto"``, so that
        changing the method does not discard an unconstrained pool.

    Returns
    -------
    PoolRequest
        The validated arguments.

    Raises
    ------
    ValueError
        If the constraint, the seed, a number or the sampling method is
        invalid, or the pool would be larger than the budget.

    Examples
    --------
    >>> build_pool_request(space=api.Space([[0.0, 1.0]]), constraint_text="",
    ...                    n_select=20, ratio=10, seed_text="", max_candidates=100)
    Traceback (most recent call last):
    ...
    ValueError: expected at most max_candidates (100) candidates, got 200; \
raise the budget or lower the number of candidates per selected point
    >>> space = api.Space([[0.0, 1.0], [0.0, 1.0]], ("a", "b"))
    >>> build_pool_request(space=space, constraint_text="a + b == 1", n_select=2,
    ...                    ratio=10, seed_text="0", sampler="hit-and-run").sampler
    'hit-and-run'
    >>> build_pool_request(space=space, constraint_text="", n_select=2,
    ...                    ratio=10, seed_text="0", sampler="hit-and-run").sampler
    'auto'
    """
    constraint = parse_constraint(constraint_text, space)
    size = n_feasible(ratio, n_select)
    seed = state.parse_seed(seed_text)
    method = _sampler(sampler)
    budget = api.FeasibleConfig(max_candidates=max_candidates).max_candidates
    if size > budget:
        raise ValueError(
            f"expected at most max_candidates ({budget}) candidates, got {size}; "
            "raise the budget or lower the number of candidates per selected point"
        )
    return PoolRequest(
        space,
        constraint,
        size,
        seed,
        budget,
        DEFAULT_SAMPLER if constraint is None else method,
    )


def _sampler(value: str) -> Sampler:
    for option in SAMPLERS:
        if value == option:
            return option
    raise ValueError(
        f"expected sampler 'auto', 'rejection' or 'hit-and-run', got {value!r}"
    )


def reuse_pool(request: PoolRequest, cached: object) -> api.FeasibleCandidates | None:
    """Return a cached pool if it was generated from the same request.

    A request without a seed draws a fresh pool every time, so it never
    reuses one.

    Parameters
    ----------
    request : PoolRequest
        Request of the pool to generate.
    cached : object
        The cache entry: a ``(PoolRequest, FeasibleCandidates)`` tuple, or
        anything else for none.

    Returns
    -------
    FeasibleCandidates or None
        The cached pool, or ``None`` if it must be generated.

    Examples
    --------
    >>> request = PoolRequest(api.Space([[0.0, 1.0]]), None, 3, 0, 1024)
    >>> pool = request.run()
    >>> reuse_pool(request, (request, pool)) is pool
    True
    >>> reuse_pool(request, None) is None
    True
    """
    if (
        request.seed is not None
        and isinstance(cached, tuple)
        and len(cached) == 2
        and isinstance(cached[0], PoolRequest)
        and isinstance(cached[1], api.FeasibleCandidates)
        and cached[0] == request
    ):
        return cached[1]
    return None


@dataclass(frozen=True, eq=False)
class FilteredCandidates:
    """Uploaded candidates that satisfy a constraint, with their row numbers.

    Parameters
    ----------
    points : numpy.ndarray
        Passing candidates in file order, shape ``(n_passed, n_dim)``.
    rows : numpy.ndarray
        0-based row number in the file of each passing candidate.
    n_uploaded : int
        Number of uploaded candidates.
    digest : str, default ""
        Fingerprint of all uploaded candidates (see :func:`points_digest`),
        so that a change of a filtered-out row is noticed too.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]], ("a",))
    >>> filtered = filter_candidates([[0.2], [0.9], [0.4]],
    ...                              api.parse_constraint("a < 0.5", space))
    >>> filtered.points.tolist(), filtered.rows.tolist(), filtered.n_uploaded
    ([[0.2], [0.4]], [0, 2], 3)
    """

    points: npt.NDArray[np.float64]
    rows: npt.NDArray[np.intp]
    n_uploaded: int
    digest: str = ""


def points_digest(points: npt.ArrayLike) -> str:
    """Return a fingerprint of a point array.

    Parameters
    ----------
    points : array_like
        Points; converted to ``float64``.

    Returns
    -------
    str
        SHA-256 hex digest of the shape and the bytes of the values in C
        order, so that equal digests mean bitwise equal arrays (for all
        practical purposes).

    Examples
    --------
    >>> points_digest([[0.0]]) == points_digest(np.zeros((1, 1)))
    True
    >>> points_digest([[0.0]]) == points_digest([[-0.0]])
    False
    """
    array = np.ascontiguousarray(points, dtype=np.float64)
    digest = hashlib.sha256(repr(array.shape).encode("ascii"))
    # The contiguous array exposes its buffer directly: no copy of the values.
    digest.update(array)
    return digest.hexdigest()


def filter_candidates(
    candidates: npt.ArrayLike, constraint: api.ConstraintExpression
) -> FilteredCandidates:
    """Keep the candidates that satisfy a constraint.

    Parameters
    ----------
    candidates : array_like
        Uploaded candidates of shape ``(n_candidates, constraint.space.n_dim)``.
    constraint : ConstraintExpression
        Parsed conditions.

    Returns
    -------
    FilteredCandidates
        The passing candidates (read-only) and their row numbers.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]], ("a",))
    >>> filter_candidates([[0.9]], api.parse_constraint("a < 0.5", space)).rows.tolist()
    []
    """
    points = np.asarray(candidates, dtype=np.float64)
    mask = constraint(points)
    passed = np.array(points[mask], dtype=np.float64)
    passed.setflags(write=False)
    rows = np.flatnonzero(mask).astype(np.intp)
    rows.setflags(write=False)
    return FilteredCandidates(passed, rows, int(points.shape[0]), points_digest(points))


def pool_csv(pool: api.FeasibleCandidates) -> bytes:
    """Serialize a generated pool as a points CSV.

    Parameters
    ----------
    pool : FeasibleCandidates
        Result of :func:`optiseed.api.feasible_candidates`.

    Returns
    -------
    bytes
        The CSV written by :func:`optiseed.api.save_points`; its rows are
        numbered as the selected indices.

    Examples
    --------
    >>> pool = PoolRequest(api.Space([[0.0, 1.0]], ("a",)), None, 2, 0, 1024).run()
    >>> pool_csv(pool).splitlines()[0]
    b'a'
    """
    return state.array_csv(pool.points, pool.space)
