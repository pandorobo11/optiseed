"""Selecting points from a candidate set, for the GUI's **Select** tab.

The tab reads candidates from an uploaded points CSV or design JSON, takes
optional existing points (the input of the **Augment** tab), and calls
:func:`optiseed.api.select`. Everything that can be decided without
Streamlit lives here as plain functions: building the validated request,
running it with its quality report, the tables and downloads of the result,
and deciding whether a stored result still belongs to the inputs. The
library is used only through :mod:`optiseed.api`, and Streamlit is not
imported.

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

import typing
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from optiseed import api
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
    candidates : numpy.ndarray
        Candidates of shape ``(n_candidates, space.n_dim)``; a read-only copy
        is kept.
    n_samples : int
        Number of points to select.
    space : Space
        Search space.
    config : SelectConfig
        Selection config.
    existing : numpy.ndarray or None, default None
        Existing points of shape ``(n_existing, space.n_dim)`` with
        ``n_existing >= 1`` (a read-only copy is kept), or ``None``.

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

    candidates: npt.NDArray[np.float64]
    n_samples: int
    space: api.Space
    config: api.SelectConfig
    existing: npt.NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", _frozen(self.candidates))
        if self.existing is not None:
            object.__setattr__(self, "existing", _frozen(self.existing))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SelectRequest):
            return NotImplemented
        if (self.existing is None) != (other.existing is None):
            return False
        return (
            self.n_samples == other.n_samples
            and self.space == other.space
            and self.config == other.config
            and _bitwise_equal(self.candidates, other.candidates)
            and (
                self.existing is None
                or other.existing is None
                or _bitwise_equal(self.existing, other.existing)
            )
        )

    __hash__ = None  # type: ignore[assignment]

    def run(self) -> api.Selection:
        """Select the points with :func:`optiseed.api.select`.

        Returns
        -------
        Selection
            The selected candidate indices and points.

        Raises
        ------
        ValueError
            If :func:`optiseed.api.select` rejects the arguments, for example
            fewer selectable candidates than ``n_samples``.
        """
        return api.select(
            self.candidates,
            self.n_samples,
            space=self.space,
            existing=self.existing,
            config=self.config,
        )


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
        Number of candidates.
    report : QualityReport
        Report of :func:`optiseed.api.evaluate_points` for ``combined``.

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


def build_select_request(
    *,
    candidates: npt.ArrayLike,
    n_samples: int,
    space: api.Space,
    criterion: str,
    existing: npt.ArrayLike | None = None,
) -> SelectRequest:
    """Convert the Select tab's inputs into a :class:`SelectRequest`.

    Parameters
    ----------
    candidates : array_like
        Candidates read from the uploaded file.
    n_samples : int
        Value of the number-to-select widget.
    space : Space
        Search space of the sidebar.
    criterion : str
        Selected criterion; one of :data:`CRITERIA`.
    existing : array_like or None, default None
        Existing points; ``None`` or no rows means none.

    Returns
    -------
    SelectRequest
        The validated arguments.

    Raises
    ------
    ValueError
        If there are no candidates, the candidates or existing points do not
        have one column per dimension, ``n_samples`` is not a positive int, or
        the criterion is unknown.

    Examples
    --------
    >>> build_select_request(candidates=np.empty((0, 1)), n_samples=1,
    ...                      space=api.Space([[0.0, 1.0]]), criterion="maximin")
    Traceback (most recent call last):
    ...
    ValueError: expected at least one candidate (upload a points CSV or design JSON), got none
    """  # noqa: E501
    if not isinstance(space, api.Space):
        raise ValueError(f"expected a Space, got {type(space).__name__}")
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
    )


def run_select(request: SelectRequest) -> SelectResult:
    """Run a request and evaluate the existing and selected points together.

    Parameters
    ----------
    request : SelectRequest
        Validated request.

    Returns
    -------
    SelectResult
        The selection, the combined points, the unselected candidates and
        the quality report.

    Raises
    ------
    ValueError
        If :func:`optiseed.api.select` rejects the arguments.

    Examples
    --------
    >>> request = SelectRequest(np.array([[0.0], [1.0]]), 1,
    ...                         api.Space([[0.0, 1.0]]), api.SelectConfig(),
    ...                         existing=np.array([[0.0]]))
    >>> result = run_select(request)
    >>> result.selection.points.tolist(), result.combined.roles()
    ([[1.0]], ['existing', 'selected'])
    """
    selection = request.run()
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
    unselected = np.ones(request.candidates.shape[0], dtype=bool)
    unselected[selection.indices] = False
    return SelectResult(
        selection=selection,
        combined=combined,
        unselected=_frozen(request.candidates[unselected]),
        n_candidates=int(request.candidates.shape[0]),
        report=api.evaluate_points(combined.points, space=request.space),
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
    candidates, the existing points, the number of points, the space and the
    criterion.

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
