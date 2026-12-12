"""Selecting points from a candidate set, for the GUI's **Select** tab.

The tab generates a candidate pool in the space of the sidebar (optionally
inside a constrained region, see :mod:`optiseed.gui.candidates`) or reads
candidates from an uploaded points CSV or design JSON (optionally filtered by
the constraint), takes optional existing points (the input of the
**Augment** tab), and calls :func:`optiseed.api.select`. Everything that
can be decided without Streamlit lives here as plain functions: building
the validated request, running it with its quality report, the tables and
downloads of the result, and deciding whether a stored result still belongs
to the inputs. The library is used only through :mod:`optiseed.api`, and
Streamlit is not imported.

Examples
--------
>>> space = api.Space([[0.0, 2.0], [0.0, 2.0]], ("a", "b"))
>>> grid = [[x, y] for x in (0.0, 1.0, 2.0) for y in (0.0, 1.0, 2.0)]
>>> request = build_select_request(candidates=grid, n_samples=3, space=space,
...                                criterion="maximin")
>>> result = run_select(request)
>>> result.selection.indices.tolist()
[4, 0, 2]
>>> result.selection == api.select(grid, 3, space=space)
True
>>> indices_csv(result.selection)
b'index\\n4\\n0\\n2\\n'
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from optiseed import api
from optiseed.gui import candidates as candidate_sources
from optiseed.gui import charts, state

CRITERIA: Final[tuple[api.SelectCriterion, ...]] = typing.get_args(api.SelectCriterion)
"""Selection criteria of :class:`optiseed.api.SelectConfig`, default first."""

CRITERION_HELP: Final[dict[str, str]] = {
    "maximin": (
        "Farthest-first: each point is the candidate farthest from its nearest "
        "existing or already selected point."
    ),
    "maxpro": (
        "Each point is the candidate that adds the least to the MaxPro "
        "criterion, spreading the points in every projection."
    ),
}
"""One-line description of each selection criterion."""

CANDIDATES_HINT: Final[str] = (
    "The candidates must belong to the space in the sidebar; load the design's "
    "space into the sidebar or edit the bounds there."
)
"""Last sentence of the space-mismatch message of uploaded candidates."""


def _same_filter(
    first: candidate_sources.FilteredCandidates | None,
    second: candidate_sources.FilteredCandidates | None,
) -> bool:
    if first is None or second is None:
        return first is second
    return (
        first.n_uploaded == second.n_uploaded
        and first.digest == second.digest
        and np.array_equal(first.rows, second.rows)
    )


def _frozen(points: npt.ArrayLike) -> npt.NDArray[np.float64]:
    array = np.array(points, dtype=np.float64)
    array.setflags(write=False)
    return array


def _bitwise_equal(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]
) -> bool:
    # Bitwise, so that -0.0 and 0.0 (written differently) differ.
    return first.shape == second.shape and np.array_equal(
        first.view(np.uint64), second.view(np.uint64)
    )


@dataclass(frozen=True, eq=False)
class SelectRequest:
    """Validated arguments of one :func:`optiseed.api.select` call.

    Requests compare equal when all their fields are equal, the candidate
    and existing points bitwise.

    Parameters
    ----------
    candidates : numpy.ndarray or None
        Selectable candidates of shape ``(n_candidates, space.n_dim)`` (a
        read-only copy is kept), or ``None`` when ``pool`` generates them.
    n_samples : int
        Number of points to select.
    space : Space
        Search space.
    config : SelectConfig
        Selection config.
    existing : numpy.ndarray or None, default None
        Existing points of shape ``(n_existing, space.n_dim)`` with
        ``n_existing >= 1`` (a read-only copy is kept), or ``None``.
    pool : PoolRequest or None, default None
        Request of the generated candidate pool, or ``None`` for uploaded
        candidates.
    constraint : ConstraintExpression or None, default None
        Constraint that filtered the uploaded candidates, or ``None``.
    filtered : FilteredCandidates or None, default None
        Outcome of that filter: ``candidates`` are its points, and the
        selected indices are mapped back to its file row numbers.
    constraint_text : str, default ""
        Constraints text as entered (comments included), so that any edit
        of it makes a stored result stale.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> request = SelectRequest(np.array([[0.0], [0.5], [1.0]]), 2, space,
    ...                         api.SelectConfig())
    >>> request == SelectRequest(np.array([[0.0], [0.5], [1.0]]), 2, space,
    ...                          api.SelectConfig())
    True
    >>> request.run().indices.tolist()
    [1, 0]
    """

    candidates: npt.NDArray[np.float64] | None
    n_samples: int
    space: api.Space
    config: api.SelectConfig
    existing: npt.NDArray[np.float64] | None = None
    pool: candidate_sources.PoolRequest | None = None
    constraint: api.ConstraintExpression | None = None
    filtered: candidate_sources.FilteredCandidates | None = None
    constraint_text: str = ""

    def __post_init__(self) -> None:
        if (self.candidates is None) == (self.pool is None):
            raise ValueError("expected either candidates or a pool request, not both")
        if self.candidates is not None:
            object.__setattr__(self, "candidates", _frozen(self.candidates))
        if self.existing is not None:
            object.__setattr__(self, "existing", _frozen(self.existing))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SelectRequest):
            return NotImplemented
        if (self.existing is None) != (other.existing is None) or (
            self.candidates is None
        ) != (other.candidates is None):
            return False
        return (
            self.n_samples == other.n_samples
            and self.space == other.space
            and self.config == other.config
            and self.pool == other.pool
            and self.constraint == other.constraint
            and self.constraint_text == other.constraint_text
            and _same_filter(self.filtered, other.filtered)
            and (
                self.candidates is None
                or other.candidates is None
                or _bitwise_equal(self.candidates, other.candidates)
            )
            and (
                self.existing is None
                or other.existing is None
                or _bitwise_equal(self.existing, other.existing)
            )
        )

    __hash__ = None  # type: ignore[assignment]

    def run(self) -> api.Selection:
        """Select the points with :func:`optiseed.api.select`.

        A generated pool is generated afresh; :func:`run_select` can reuse a
        cached one.

        Returns
        -------
        Selection
            The selected candidate indices (rows of the uploaded file or of
            the generated pool) and points.

        Raises
        ------
        ValueError
            If :func:`optiseed.api.select` rejects the arguments, for example
            fewer selectable candidates than ``n_samples``, or too few
            generated candidates satisfy the constraint.
        """
        return _file_rows(self, _select(self, None)[0])


@dataclass(frozen=True, eq=False)
class SelectedPoints:
    """The existing and selected points of a selection, as a chart point set.

    Parameters
    ----------
    points : numpy.ndarray
        Existing points followed by the selected points, shape
        ``(n_samples, space.n_dim)``; a read-only copy is kept.
    space : Space
        Search space of the points.
    n_existing : int
        Number of leading existing points.

    Examples
    --------
    >>> points = SelectedPoints(np.array([[0.0], [1.0]]), api.Space([[0.0, 1.0]]), 1)
    >>> points.n_samples, points.roles()
    (2, ['existing', 'selected'])
    """

    points: npt.NDArray[np.float64]
    space: api.Space
    n_existing: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", _frozen(self.points))

    @property
    def n_samples(self) -> int:
        """Return the number of points.

        Returns
        -------
        int
            Existing plus selected points.
        """
        return int(self.points.shape[0])

    def roles(self) -> list[str]:
        """Return the chart role of every point.

        Returns
        -------
        list of str
            :data:`optiseed.gui.charts.EXISTING_ROLE` for the existing points,
            :data:`optiseed.gui.charts.SELECTED_ROLE` for the others.
        """
        n_selected = self.n_samples - self.n_existing
        return [charts.EXISTING_ROLE] * self.n_existing + [
            charts.SELECTED_ROLE
        ] * n_selected


@dataclass(frozen=True, eq=False)
class SelectResult:
    """The selection of one Select press, with what the tab shows of it.

    Parameters
    ----------
    selection : Selection
        Result of :func:`optiseed.api.select`.
    combined : SelectedPoints
        Existing and selected points.
    unselected : numpy.ndarray
        Candidates that were not selected, in candidate order.
    n_candidates : int
        Number of selectable candidates (generated, or uploaded and passing
        the constraint).
    report : QualityReport
        Report of :func:`optiseed.api.evaluate_points` for ``combined``.
    pool : FeasibleCandidates or None, default None
        The generated candidate pool, or ``None`` for uploaded candidates.
    n_uploaded : int or None, default None
        Number of uploaded candidates before the constraint filtered them,
        or ``None`` without a filter.

    Examples
    --------
    >>> request = SelectRequest(np.array([[0.0], [0.5], [1.0]]), 2,
    ...                         api.Space([[0.0, 1.0]]), api.SelectConfig())
    >>> result = run_select(request)
    >>> result.unselected.tolist(), result.report.n_samples
    ([[1.0]], 2)
    """

    selection: api.Selection
    combined: SelectedPoints
    unselected: npt.NDArray[np.float64]
    n_candidates: int
    report: api.QualityReport
    pool: api.FeasibleCandidates | None = None
    n_uploaded: int | None = None


def build_select_request(
    *,
    candidates: npt.ArrayLike | None,
    n_samples: int,
    space: api.Space,
    criterion: str,
    existing: npt.ArrayLike | None = None,
    pool: candidate_sources.PoolRequest | None = None,
    constraint: api.ConstraintExpression | None = None,
    constraint_text: str = "",
) -> SelectRequest:
    """Convert the Select tab's inputs into a :class:`SelectRequest`.

    Parameters
    ----------
    candidates : array_like or None
        Candidates read from the uploaded file, or ``None`` when ``pool``
        generates them.
    n_samples : int
        Value of the number-to-select widget.
    space : Space
        Search space of the sidebar.
    criterion : str
        Selected criterion; one of :data:`CRITERIA`.
    existing : array_like or None, default None
        Existing points; ``None`` or no rows means none.
    pool : PoolRequest or None, default None
        Request of the generated pool (see
        :func:`optiseed.gui.candidates.build_pool_request`), or ``None``.
    constraint : ConstraintExpression or None, default None
        Constraint the uploaded candidates must satisfy, or ``None``. It is
        applied here, so that the request knows the passing candidates.
    constraint_text : str, default ""
        Constraints text as entered; only compared, so that editing it (even
        a comment) makes a stored result stale.

    Returns
    -------
    SelectRequest
        The validated arguments.

    Raises
    ------
    ValueError
        If there are no candidates (or none passes the constraint), the
        candidates or existing points do not have one column per dimension,
        ``n_samples`` is not a positive int, the criterion is unknown, or
        the pool or constraint belongs to another space.

    Examples
    --------
    >>> build_select_request(candidates=np.empty((0, 1)), n_samples=1,
    ...                      space=api.Space([[0.0, 1.0]]), criterion="maximin")
    Traceback (most recent call last):
    ...
    ValueError: expected at least one candidate (upload a points CSV or design JSON), got none

    Uploaded candidates filtered by a constraint keep their file rows:

    >>> space = api.Space([[0.0, 1.0]], ("a",))
    >>> request = build_select_request(
    ...     candidates=[[0.9], [0.1], [0.3]], n_samples=1, space=space,
    ...     criterion="maximin", constraint=api.parse_constraint("a < 0.5", space))
    >>> request.candidates.tolist(), request.run().indices.tolist()
    ([[0.1], [0.3]], [2])
    """  # noqa: E501
    if not isinstance(space, api.Space):
        raise ValueError(f"expected a Space, got {type(space).__name__}")
    points: npt.NDArray[np.float64] | None = None
    filtered: candidate_sources.FilteredCandidates | None = None
    if pool is not None:
        if candidates is not None or constraint is not None:
            raise ValueError(
                "expected either uploaded candidates or a pool request, got both"
            )
        if pool.space != space:
            raise ValueError(
                "expected a pool request for the space of the sidebar, got another"
            )
    else:
        if candidates is None:
            raise ValueError(
                "expected candidates (upload a points CSV or design JSON), got none"
            )
        points = np.asarray(candidates, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != space.n_dim:
            raise ValueError(
                f"expected candidates of shape (n_candidates, {space.n_dim}), "
                f"got {points.shape}"
            )
        if points.shape[0] == 0:
            raise ValueError(
                "expected at least one candidate (upload a points CSV or design "
                "JSON), got none"
            )
        if constraint is not None:
            if constraint.space != space:
                raise ValueError(
                    "expected a constraint for the space of the sidebar, got another"
                )
            filtered = candidate_sources.filter_candidates(points, constraint)
            if filtered.points.shape[0] == 0:
                raise ValueError(
                    "expected at least one candidate satisfying the constraints, "
                    f"got none of {filtered.n_uploaded}"
                )
            points = filtered.points
    previous: npt.NDArray[np.float64] | None = None
    if existing is not None:
        previous = np.asarray(existing, dtype=np.float64)
        if previous.ndim != 2 or previous.shape[1] != space.n_dim:
            raise ValueError(
                f"expected existing points of shape (n_existing, {space.n_dim}), "
                f"got {previous.shape}"
            )
        if previous.shape[0] == 0:
            previous = None
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise ValueError(
            f"expected the number of points to select to be an int, got {n_samples!r}"
        )
    if n_samples < 1:
        raise ValueError(
            f"expected the number of points to select to be >= 1, got {n_samples}"
        )
    return SelectRequest(
        candidates=points,
        n_samples=n_samples,
        space=space,
        config=api.SelectConfig(criterion=criterion),  # type: ignore[arg-type]
        existing=previous,
        pool=pool,
        constraint=constraint,
        filtered=filtered,
        constraint_text=constraint_text,
    )


def _select(
    request: SelectRequest, cached_pool: object
) -> tuple[api.Selection, npt.NDArray[np.float64], api.FeasibleCandidates | None]:
    """Select, returning the selection, the selectable points and the pool."""
    pool: api.FeasibleCandidates | None = None
    if request.pool is not None:
        pool = candidate_sources.reuse_pool(request.pool, cached_pool)
        if pool is None:
            pool = request.pool.run()
        points = pool.points
    else:
        # Set whenever there is no pool (checked on init).
        points = typing.cast(npt.NDArray[np.float64], request.candidates)
    selection = api.select(
        points,
        request.n_samples,
        space=request.space,
        existing=request.existing,
        config=request.config,
    )
    return selection, points, pool


def _file_rows(request: SelectRequest, selection: api.Selection) -> api.Selection:
    """Map the indices of a selection from filtered candidates to file rows."""
    if request.filtered is None:
        return selection
    return dataclasses.replace(
        selection, indices=request.filtered.rows[selection.indices]
    )


def run_select(request: SelectRequest, *, cached_pool: object = None) -> SelectResult:
    """Run a request and evaluate the existing and selected points together.

    Parameters
    ----------
    request : SelectRequest
        Validated request.
    cached_pool : object, default None
        The pool cache entry, a ``(PoolRequest, FeasibleCandidates)`` tuple;
        its pool is used instead of generating one when
        :func:`optiseed.gui.candidates.reuse_pool` allows it.

    Returns
    -------
    SelectResult
        The selection (indices into the uploaded file or the generated pool),
        the combined points, the unselected candidates, the quality report
        and the generated pool.

    Raises
    ------
    ValueError
        If :func:`optiseed.api.select` rejects the arguments, or too few
        generated candidates satisfy the constraint.

    Examples
    --------
    >>> request = SelectRequest(np.array([[0.0], [1.0]]), 1,
    ...                         api.Space([[0.0, 1.0]]), api.SelectConfig(),
    ...                         existing=np.array([[0.0]]))
    >>> result = run_select(request)
    >>> result.selection.points.tolist(), result.combined.roles()
    ([[1.0]], ['existing', 'selected'])
    """
    selection, points, pool = _select(request, cached_pool)
    unselected = np.ones(points.shape[0], dtype=bool)
    unselected[selection.indices] = False
    selection = _file_rows(request, selection)
    existing = (
        np.empty((0, request.space.n_dim))
        if request.existing is None
        else request.existing
    )
    combined = SelectedPoints(
        np.vstack([existing, selection.points]),
        request.space,
        selection.n_existing,
    )
    return SelectResult(
        selection=selection,
        combined=combined,
        unselected=_frozen(points[unselected]),
        n_candidates=int(points.shape[0]),
        report=api.evaluate_points(combined.points, space=request.space),
        pool=pool,
        n_uploaded=None if request.filtered is None else request.filtered.n_uploaded,
    )


def selected_points_table(selection: api.Selection) -> dict[str, list[int | float]]:
    """Return the selected points as columns, led by their candidate index.

    Parameters
    ----------
    selection : Selection
        Result of :func:`optiseed.api.select`.

    Returns
    -------
    dict
        An ``"index"`` column (0-based candidate row numbers, in selection
        order), then one column per dimension name. When a dimension is
        itself named ``"index"``, the index column gets trailing underscores
        until its name is unique.

    Examples
    --------
    >>> selection = api.select([[0.0], [0.5], [1.0]], 2,
    ...                        space=api.Space([[0.0, 1.0]], ("index",)))
    >>> selected_points_table(selection)
    {'index_': [1, 0], 'index': [0.5, 0.0]}
    """
    index_column = "index"
    while index_column in selection.space.names:
        index_column += "_"
    table: dict[str, list[int | float]] = {
        index_column: [int(index) for index in selection.indices.tolist()]
    }
    for column, name in enumerate(selection.space.names):
        table[name] = [float(value) for value in selection.points[:, column]]
    return table


def indices_csv(selection: api.Selection) -> bytes:
    """Serialize the selected indices as the command line's ``--indices-out``.

    Parameters
    ----------
    selection : Selection
        Result of :func:`optiseed.api.select`.

    Returns
    -------
    bytes
        A CSV file with the single column ``index``: the 0-based candidate row
        numbers in selection order, one per line.

    Examples
    --------
    >>> selection = api.select([[0.0], [1.0]], 2, space=api.Space([[0.0, 1.0]]))
    >>> indices_csv(selection)
    b'index\\n0\\n1\\n'
    """
    lines = ["index", *(str(index) for index in selection.indices.tolist())]
    return "".join(f"{line}\n" for line in lines).encode("utf-8")


def selected_csv(selection: api.Selection) -> bytes:
    """Serialize the selected points as the command line's ``--out``.

    Parameters
    ----------
    selection : Selection
        Result of :func:`optiseed.api.select`.

    Returns
    -------
    bytes
        The CSV written by :func:`optiseed.api.save_points` for the selected
        points, in selection order.

    Examples
    --------
    >>> selection = api.select([[0.0], [1.0]], 1, space=api.Space([[0.0, 1.0]], ("a",)))
    >>> selected_csv(selection)
    b'a\\n0.0\\n'
    """
    return state.array_csv(selection.points, selection.space)


def combined_csv(result: SelectResult) -> bytes:
    """Serialize the existing points followed by the selected points.

    Parameters
    ----------
    result : SelectResult
        Result of :func:`run_select`.

    Returns
    -------
    bytes
        The CSV written by :func:`optiseed.api.save_points` for
        ``result.combined.points``.

    Examples
    --------
    >>> request = SelectRequest(np.array([[1.0]]), 1, api.Space([[0.0, 1.0]], ("a",)),
    ...                         api.SelectConfig(), existing=np.array([[0.0]]))
    >>> combined_csv(run_select(request))
    b'a\\n0.0\\n1.0\\n'
    """
    return state.array_csv(result.combined.points, result.combined.space)


def is_current(stored: SelectRequest | None, current: SelectRequest | None) -> bool:
    """Return whether a stored result still belongs to the current inputs.

    A result is shown only for the inputs it was computed from: the
    candidates (or the generated pool's inputs: constraint, size, seed and
    budget), the constraint, the existing points, the number of points, the
    space and the criterion.

    Parameters
    ----------
    stored : SelectRequest or None
        Request of the stored result, or ``None`` if there is none.
    current : SelectRequest or None
        Request built from the current inputs, or ``None`` if they are
        invalid.

    Returns
    -------
    bool
        ``True`` if both are set and equal.

    Examples
    --------
    >>> space = api.Space([[0.0, 1.0]])
    >>> request = SelectRequest(np.array([[0.0], [1.0]]), 1, space,
    ...                         api.SelectConfig())
    >>> is_current(request, SelectRequest(np.array([[0.0], [1.0]]), 2, space,
    ...                                   api.SelectConfig()))
    False
    >>> is_current(request, request), is_current(request, None)
    (True, False)
    """
    return stored is not None and current is not None and stored == current
