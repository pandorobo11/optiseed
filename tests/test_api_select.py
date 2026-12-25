"""Tests of :func:`optiseed.api.select` and :class:`optiseed.api.Selection`."""

import itertools
import tracemalloc
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pytest

from optiseed import api
from optiseed.strategies._greedy import _tolerant_argmin
from optiseed.strategies.select import (
    discrete_offsets,
    select_indices,
    selectable_rows,
)

UNIT_2D = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
MAXIMIN = api.SelectConfig(criterion="maximin")
MAXPRO = api.SelectConfig(criterion="maxpro")


def _grid(levels: int, n_dim: int) -> npt.NDArray[np.float64]:
    values = np.linspace(0.0, 1.0, levels)
    return np.array(list(itertools.product(values, repeat=n_dim)))


# --- naive reference implementations ---------------------------------------------


def _naive_maximin(
    candidates: npt.NDArray[np.float64],
    n: int,
    existing: npt.NDArray[np.float64] | None,
) -> list[int]:
    chosen = [] if existing is None else [tuple(row) for row in existing]
    order: list[int] = []
    for _ in range(n):
        best, best_value = -1, -np.inf
        for index, row in enumerate(candidates):
            if index in order:
                continue
            if chosen:
                value = min(float(np.sum((row - np.array(c)) ** 2)) for c in chosen)
            else:
                value = -float(np.sum((row - 0.5) ** 2))
            if value > best_value:
                best, best_value = index, value
        order.append(best)
        chosen.append(tuple(candidates[best]))
    return order


def _naive_maxpro(
    candidates: npt.NDArray[np.float64],
    n: int,
    existing: npt.NDArray[np.float64] | None,
    offsets: npt.NDArray[np.float64],
) -> list[int]:
    chosen = [] if existing is None else list(existing)
    order: list[int] = []
    for _ in range(n):
        best, best_value = -1, np.inf
        for index, row in enumerate(candidates):
            if index in order:
                continue
            if chosen:
                value = sum(
                    1.0 / float(np.prod((np.abs(row - c) + offsets) ** 2))
                    for c in chosen
                )
            else:
                value = float(np.sum((row - 0.5) ** 2))
            if value < best_value:
                best, best_value = index, value
        order.append(best)
        chosen.append(candidates[best])
    return order


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("with_existing", [False, True])
def test_maximin_matches_naive_reference(seed: int, with_existing: bool) -> None:
    rng = np.random.default_rng(seed)
    candidates = rng.random((40, 3))
    existing = rng.random((3, 3)) if with_existing else None
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    selection = api.select(
        candidates, 10, space=space, existing=existing, config=MAXIMIN
    )
    assert selection.indices.tolist() == _naive_maximin(candidates, 10, existing)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("with_existing", [False, True])
def test_maxpro_matches_naive_reference(seed: int, with_existing: bool) -> None:
    rng = np.random.default_rng(seed)
    candidates = rng.random((40, 3))
    existing = rng.random((3, 3)) if with_existing else None
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    selection = api.select(
        candidates, 10, space=space, existing=existing, config=MAXPRO
    )
    expected = _naive_maxpro(candidates, 10, existing, np.zeros(3))
    assert selection.indices.tolist() == expected


def _exact_maxpro_on_grid(
    levels: int, n_dim: int, n: int, existing: list[tuple[Fraction, ...]]
) -> list[int]:
    """Greedy MaxPro of Joseph, Gul & Ba (2020), eq. (9), in exact arithmetic."""
    values = [Fraction(k, levels - 1) for k in range(levels)]
    candidates = list(itertools.product(values, repeat=n_dim))
    # Every dimension repeats its values, so each is discrete with offset 1/m.
    distinct = {len({row[k] for row in candidates + existing}) for k in range(n_dim)}
    (m,) = distinct
    chosen = list(existing)
    order: list[int] = []
    centre = Fraction(1, 2)
    for _ in range(n):
        best, best_value = -1, None
        for index, row in enumerate(candidates):
            if index in order:
                continue
            if chosen:
                value = sum(
                    Fraction(1)
                    / np.prod(
                        [
                            (abs(a - b) + Fraction(1, m)) ** 2
                            for a, b in zip(row, c, strict=True)
                        ]
                    )
                    for c in chosen
                )
            else:
                value = sum((a - centre) ** 2 for a in row)
            if best_value is None or value < best_value:
                best, best_value = index, value
        order.append(best)
        chosen.append(candidates[best])
    return order


@pytest.mark.parametrize("with_existing", [False, True])
def test_maxpro_on_grid_matches_exact_discrete_reference(with_existing: bool) -> None:
    existing: list[tuple[Fraction, ...]] = (
        [(Fraction(0), Fraction(1, 3), Fraction(1))] if with_existing else []
    )
    expected = _exact_maxpro_on_grid(4, 3, 12, existing)
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    selection = api.select(
        _grid(4, 3),
        12,
        space=space,
        existing=np.array(existing, dtype=float) if existing else None,
        config=MAXPRO,
    )
    assert selection.indices.tolist() == expected


def test_default_criterion_is_maxpro() -> None:
    candidates = np.random.default_rng(0).random((40, 3))
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    selection = api.select(candidates, 10, space=space)
    assert api.SelectConfig() == MAXPRO
    assert selection.config == MAXPRO
    assert selection == api.select(candidates, 10, space=space, config=MAXPRO)
    maximin = api.select(candidates, 10, space=space, config=MAXIMIN)
    assert not np.array_equal(selection.indices, maximin.indices)


# --- known small cases -------------------------------------------------------------


def test_maximin_1d_grid_order() -> None:
    space = api.Space(np.array([[0.0, 8.0]]))
    candidates = np.arange(9.0)[:, np.newaxis]
    selection = api.select(candidates, 5, space=space, config=MAXIMIN)
    # Centre first, then the ends, then the quarter points.
    assert selection.indices.tolist() == [4, 0, 8, 2, 6]
    np.testing.assert_array_equal(selection.points[:, 0], [4.0, 0.0, 8.0, 2.0, 6.0])


def test_maximin_2d_grid_picks_centre_then_corners() -> None:
    candidates = _grid(5, 2)
    selection = api.select(candidates, 5, space=UNIT_2D, config=MAXIMIN)
    assert selection.points.tolist() == [
        [0.5, 0.5],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]


def test_maximin_ties_go_to_smallest_index() -> None:
    # Two candidates equally near the centre: the first one wins.
    candidates = [[0.25], [0.75], [0.0]]
    selection = api.select(
        candidates, 1, space=api.Space(np.array([[0.0, 1.0]])), config=MAXIMIN
    )
    assert selection.indices.tolist() == [0]


@pytest.mark.parametrize(("delta", "third"), [(1e-10, 2), (2e-10, 3)])
def test_maximin_relative_tolerance_after_update(delta: float, third: int) -> None:
    # After selecting 0.5 and 0, the relative gap in squared distances is
    # about 8 * delta, just below or above the 1e-9 tie tolerance.
    candidates = np.repeat([[0.5], [0.0], [0.25 - delta], [0.75]], 8, axis=1)
    space = api.Space(np.array([[0.0, 1.0]] * 8))
    assert api.select(candidates, 3, space=space, config=MAXIMIN).indices.tolist() == [
        0,
        1,
        third,
    ]


def test_rounding_does_not_break_ties() -> None:
    # On the 4-level grid 0, 1/3, 2/3, 1 the eight points (1/3 or 2/3)^3 are
    # equally near the centre, but rounding makes 2/3 - 0.5 differ from
    # 0.5 - 1/3. The smallest index (1/3, 1/3, 1/3) must still win.
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    selection = api.select(_grid(4, 3), 1, space=space, config=MAXIMIN)
    assert selection.indices.tolist() == [21]
    # Decimal grid: the corners are equally far from (0.5, 0.5).
    decimal = np.array([[x / 10, y / 10] for x in range(11) for y in range(11)])
    order = api.select(decimal, 5, space=UNIT_2D, config=MAXIMIN).points.tolist()
    assert order == [[0.5, 0.5], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]


def test_existing_points_are_respected() -> None:
    candidates = _grid(5, 2)
    existing = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    for config in (MAXIMIN, MAXPRO):
        selection = api.select(
            candidates, 10, space=UNIT_2D, existing=existing, config=config
        )
        assert selection.n_existing == 3
        for point in selection.points:
            assert not np.any(np.all(existing == point, axis=1))
        assert np.unique(selection.indices).size == 10


def test_maximin_with_existing_beats_naive_choice() -> None:
    rng = np.random.default_rng(3)
    candidates = rng.random((500, 2))
    existing = rng.random((5, 2))
    selection = api.select(
        candidates, 10, space=UNIT_2D, existing=existing, config=MAXIMIN
    )
    combined = np.vstack([existing, selection.points])
    naive = np.vstack([existing, candidates[:10]])
    chosen = api.evaluate_points(combined, space=UNIT_2D).min_distance
    baseline = api.evaluate_points(naive, space=UNIT_2D).min_distance
    assert chosen is not None and baseline is not None
    assert chosen > baseline
    # The first point is the candidate farthest from the existing points.
    distances = np.min(
        np.linalg.norm(candidates[:, np.newaxis] - existing, axis=2), axis=1
    )
    assert selection.indices[0] == int(np.argmax(distances))


def test_maxpro_on_5x5_grid_happens_to_use_every_level() -> None:
    # An observed result on this grid, not a guarantee (see the next test).
    candidates = _grid(5, 2)
    selection = api.select(candidates, 5, space=UNIT_2D, config=MAXPRO)
    for column in range(2):
        assert np.unique(selection.points[:, column]).size == 5
    # Selecting all candidates works too (repeated levels are unavoidable).
    everything = api.select(candidates, 25, space=UNIT_2D, config=MAXPRO)
    assert sorted(everything.indices.tolist()) == list(range(25))


@pytest.mark.parametrize(
    ("levels", "n_dim", "n_select", "expected"),
    [
        # Level 0 and 6 are used twice in both dimensions while 4 is unused.
        (7, 2, 7, [[3, 3], [0, 0], [6, 6], [1, 5], [5, 1], [2, 2], [0, 6]]),
        # The third point repeats level 3 of the last dimension.
        (4, 3, 4, [[1, 1, 1], [3, 3, 3], [0, 0, 3], [0, 3, 0]]),
    ],
)
def test_maxpro_on_grid_does_not_guarantee_distinct_levels(
    levels: int, n_dim: int, n_select: int, expected: list[list[int]]
) -> None:
    # The discrete-factor term penalizes shared levels but does not forbid
    # them, even when enough unused levels are left.
    space = api.Space(np.array([[0.0, 1.0]] * n_dim))
    selection = api.select(_grid(levels, n_dim), n_select, space=space, config=MAXPRO)
    assert np.rint(selection.points * (levels - 1)).astype(int).tolist() == expected


def test_maxpro_on_grid_with_existing_avoids_their_levels() -> None:
    candidates = _grid(5, 2)
    existing = np.array([[0.0, 0.25], [0.5, 1.0]])
    selection = api.select(
        candidates, 3, space=UNIT_2D, existing=existing, config=MAXPRO
    )
    combined = np.vstack([existing, selection.points])
    for column in range(2):
        assert np.unique(combined[:, column]).size == 5


def test_duplicates_are_never_selected_twice() -> None:
    candidates = [[0.0], [0.0], [1.0], [-0.0], [0.5]]
    space = api.Space(np.array([[-1.0, 1.0]]))
    for config in (MAXIMIN, MAXPRO):
        selection = api.select(candidates, 3, space=space, config=config)
        assert sorted(selection.indices.tolist()) == [0, 2, 4]
        with pytest.raises(ValueError, match=r"expected n_samples <= 3, the number"):
            api.select(candidates, 4, space=space, config=config)


def test_candidates_equal_to_existing_are_excluded() -> None:
    candidates = [[0.0], [0.5], [1.0]]
    space = api.Space(np.array([[0.0, 1.0]]))
    selection = api.select(candidates, 2, space=space, existing=[[0.5], [0.7]])
    assert sorted(selection.indices.tolist()) == [0, 2]
    with pytest.raises(ValueError, match=r"expected n_samples <= 2"):
        api.select(candidates, 3, space=space, existing=[[0.5]])


def test_selectable_rows_and_offsets() -> None:
    rows = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]])
    assert selectable_rows(rows, None).tolist() == [0, 2]
    assert selectable_rows(rows, np.array([[3.0, 4.0]])).tolist() == [0]
    offsets = discrete_offsets(_grid(3, 2), np.array([[0.1, 0.5]]))
    np.testing.assert_allclose(offsets, [1 / 4, 1 / 3])
    np.testing.assert_array_equal(discrete_offsets(np.array([[0.2], [0.4]]), None), [0])


def test_offsets_switch_on_a_single_repeated_value() -> None:
    # The inference is a heuristic: one repeated value makes the whole
    # dimension discrete, with as many levels as it has distinct values.
    distinct = np.array([[0.1, 0.0], [0.4, 0.5], [0.8, 1.0]])
    np.testing.assert_array_equal(discrete_offsets(distinct, None), [0.0, 0.0])
    repeated = np.vstack([distinct, [[0.8, 0.3]]])
    np.testing.assert_allclose(discrete_offsets(repeated, None), [1 / 3, 0.0])
    # An existing point counts too, both for the repeat and for the levels.
    np.testing.assert_allclose(
        discrete_offsets(distinct, np.array([[0.4, 0.7]])), [1 / 3, 0.0]
    )


def test_selection_is_deterministic_and_independent_of_layout() -> None:
    rng = np.random.default_rng(0)
    candidates = rng.random((200, 3))
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    for config in (MAXIMIN, MAXPRO):
        first = api.select(candidates, 20, space=space, config=config)
        again = api.select(
            np.asfortranarray(candidates), 20, space=space, config=config
        )
        assert first == again
        assert first.config == config


def test_points_are_read_only_copies_in_space_coordinates() -> None:
    space = api.Space(np.array([[10.0, 20.0], [-1.0, 1.0]]))
    candidates = np.array([[10.0, -1.0], [15.0, 0.0], [20.0, 1.0]])
    selection = api.select(candidates, 2, space=space)
    np.testing.assert_array_equal(selection.points, candidates[selection.indices])
    assert selection.points.dtype == np.float64
    assert not selection.points.flags.writeable
    assert not selection.indices.flags.writeable
    candidates[:] = 0.0
    assert selection.points[0].tolist() == [15.0, 0.0]
    assert selection.space == space
    assert selection.n_existing == 0
    assert selection.config == api.SelectConfig()


# --- validation ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"candidates": [[0.5]]}, r"invalid candidates: expected points of shape"),
        ({"candidates": [[0.5, 2.0]]}, r"invalid candidates: expected points within"),
        ({"candidates": [[0.5, np.nan]]}, r"invalid candidates: expected finite"),
        ({"n_samples": 0}, r"expected n_samples to be a positive"),
        ({"n_samples": True}, r"n_samples"),
        ({"n_samples": 10}, r"expected n_samples <= 4"),
        ({"existing": [[0.5]]}, r"invalid existing points: expected points of shape"),
        ({"existing": np.empty((0, 2))}, r"invalid existing points"),
        ({"space": [[0.0, 1.0]]}, r"expected space to be a Space, got list"),
        ({"config": api.GFPConfig()}, r"expected config to be a SelectConfig"),
    ],
)
def test_select_rejects_invalid_input(kwargs: dict[str, object], message: str) -> None:
    arguments: dict[str, object] = {
        "candidates": [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5], [0.0, 1.0]],
        "n_samples": 2,
        "space": UNIT_2D,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        api.select(**arguments)  # type: ignore[arg-type]


def test_select_config_validates_criterion() -> None:
    with pytest.raises(ValueError, match=r"expected criterion to be one of"):
        api.SelectConfig(criterion="gfp")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"got 1"):
        api.SelectConfig(criterion=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"space": None}, r"expected space to be a Space"),
        ({"config": None}, r"expected config to be a SelectConfig"),
        ({"indices": [0.5]}, r"expected integer indices"),
        ({"indices": [[0]]}, r"expected indices of shape"),
        ({"indices": [-1]}, r"expected non-negative indices, got -1"),
        (
            {"indices": np.array([2**64 - 1], dtype=np.uint64)},
            rf"expected indices <= {np.iinfo(np.intp).max}, got {2**64 - 1}",
        ),
        ({"indices": [0, 0], "points": [[0.1], [0.2]]}, r"expected distinct"),
        ({"points": [[0.1], [0.2]]}, r"expected one point per index \(1\)"),
        ({"points": [[2.0]]}, r"expected points within bounds"),
        ({"n_existing": -1}, r"n_existing"),
    ],
)
def test_selection_validates_fields(kwargs: dict[str, object], message: str) -> None:
    fields: dict[str, object] = {
        "indices": [0],
        "points": [[0.1]],
        "space": api.Space(np.array([[0.0, 1.0]])),
        "config": api.SelectConfig(),
        "n_existing": 0,
    }
    fields.update(kwargs)
    with pytest.raises(ValueError, match=message):
        api.Selection(**fields)  # type: ignore[arg-type]


def test_selection_equality_and_hashing() -> None:
    space = api.Space(np.array([[0.0, 1.0]]))
    indices = np.array([1, 0])
    points = np.array([[0.5], [0.0]])
    first = api.Selection(indices, points, space, api.SelectConfig())
    same = api.Selection(indices.copy(), points.copy(), space, api.SelectConfig())
    assert first == same
    assert first != api.Selection(indices, points, space, MAXIMIN)
    assert first != api.Selection(np.array([1, 2]), points, space, api.SelectConfig())
    assert first.__eq__("selection") is NotImplemented
    with pytest.raises(TypeError):
        hash(first)


# --- memory ------------------------------------------------------------------------


def _peak_allocation(
    function: Callable[[], api.Selection],
) -> tuple[api.Selection, int]:
    """Return the result of ``function`` and the peak memory it allocated.

    Tracing that is already active (``python -X tracemalloc``) is kept: the
    peak is reset and the increment over the current allocation is measured.
    """
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        result = function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    return result, peak - before


@pytest.mark.parametrize("config", [MAXIMIN, MAXPRO])
def test_large_candidate_set_memory_is_linear(config: api.SelectConfig) -> None:
    # 100,000 x 10 candidates are 8 MB; a pairwise distance matrix would be
    # 80 GB. The selection keeps a few arrays of the candidate set's size (~47 MiB).
    space = api.Space(np.array([[0.0, 1.0]] * 10))
    candidates = np.random.default_rng(2).random((100_000, 10))
    existing = np.random.default_rng(3).random((20, 10))
    selection, peak = _peak_allocation(
        lambda: api.select(
            candidates, 10, space=space, existing=existing, config=config
        )
    )
    assert selection.n_samples == 10
    assert peak < 80 * 2**20


@pytest.mark.parametrize("config", [MAXIMIN, MAXPRO])
def test_many_existing_points_memory_is_bounded(config: api.SelectConfig) -> None:
    # Without chunking over the existing points, the nearest distances of
    # 4096 candidates to 10,000 existing points would need ~310 MiB at once.
    space = UNIT_2D
    candidates = np.random.default_rng(4).random((5_000, 2))
    existing = np.random.default_rng(5).random((10_000, 2))
    selection, peak = _peak_allocation(
        lambda: api.select(candidates, 5, space=space, existing=existing, config=config)
    )
    assert selection.n_samples == 5
    assert peak < 64 * 2**20


def test_select_indices_validates_space_and_config() -> None:
    with pytest.raises(ValueError, match=r"expected space to be a Space, got NoneType"):
        select_indices([[0.5]], 1, None, None, api.SelectConfig())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"expected config to be a SelectConfig"):
        select_indices([[0.5]], 1, api.Space(np.array([[0.0, 1.0]])), None, None)  # type: ignore[arg-type]


def test_tolerant_argmin_skips_selected_and_handles_all_infinite() -> None:
    assert _tolerant_argmin(np.array([np.nan, np.inf, np.inf])) == 1
    assert _tolerant_argmin(np.array([np.nan, 2.0, 1.0, 1.0 + 1e-12])) == 2
    assert _tolerant_argmin(np.array([1.0 + 1e-12, np.nan, 1.0])) == 0
