"""Mixed strategy acceptance cases and independent grid and pair references."""

import math
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import qmc

from optiseed import api
from optiseed.core._mixed import Points, draw_ids, grid_index
from optiseed.metrics import covering
from optiseed.metrics._mixed import Geometry, probes
from optiseed.strategies import _mixed

SMALL = api.Space.from_parameters(
    (api.Boolean("flag"), api.Discrete("step", (0.0, 1.0, 9.0)))
)
MIX = api.Space.from_parameters(
    (
        api.Continuous("x", 0, 1),
        api.Integer("i", -1, 1),
        api.Categorical("solver", ("a", "b", "c")),
        api.Boolean("flag"),
    )
)
NARROW = api.Space.from_parameters(
    (api.Continuous("x", 1, float(np.nextafter(1.0, 2.0))), api.Boolean("flag"))
)


@pytest.mark.parametrize("scramble", [False, True])
def test_mixed_sobol_prefix_across_fallback(scramble: bool) -> None:
    sizes = (2, 2, 2, 3, 3, 3, 8)
    space = api.Space.from_parameters(
        tuple(api.Integer(f"x{i}", 0, m - 1) for i, m in enumerate(sizes))
    )
    config = api.SobolConfig(scramble=scramble)
    with patch.object(_mixed, "draw_ids", wraps=draw_ids) as fallback:
        short = api.sample(1715, space, "sobol", seed=1, config=config).points
        long = api.sample(1716, space, "sobol", seed=1, config=config).points
    np.testing.assert_array_equal(short, long[:1715])
    assert len(set(map(tuple, long))) == 1716
    if not scramble:
        raw = np.floor(qmc.Sobol(7, scramble=False).random_base2(15)[:17160] * sizes)
        seen = set(map(tuple, raw[:17150]))
        assert len(seen) == 1714 and tuple(short[-1]) not in seen
        assert all(tuple(row) in seen for row in raw[17150:-1])
        assert tuple(raw[-1]) not in seen
        # The sorted list is mutated by draw_ids, hence its final length.
        assert sum(len(call.args[1]) == 1715 for call in fallback.call_args_list) == 2


@pytest.mark.parametrize("scramble", [False, True])
def test_mixed_sobol_large_integer_parity(scramble: bool) -> None:
    space = api.Space.from_parameters(
        (api.Integer("i", 0, 2**40 - 1), api.Continuous("x", 0, 1))
    )
    points = api.sample(
        256, space, "sobol", config=api.SobolConfig(scramble=scramble), seed=1
    ).points
    assert set(points[:, 0] % 2) == {0, 1}
    pool = api.feasible_candidates(
        space, lambda x: x[:, 0] % 2 == 1, 16, seed=1, config=api.FeasibleConfig(256)
    )
    assert pool.n_evaluated <= 256 and len(set(map(tuple, pool.points))) == 16
    assert np.all(pool.points[:, 0] % 2 == 1)
    assert np.any(next(probes(space))[:, 0] % 2 == 1)


@pytest.mark.parametrize("m", [3, 5, 6, 7, 2**9 + 3, 3 * 2**9])
def test_large_level_mapping_is_exactly_uniform(m: int) -> None:
    size = 2**8
    counts = np.bincount(
        [grid_index(b, m, 8, t) for b in range(size) for t in range(m)], minlength=m
    )
    assert np.all(counts == size)
    assert (
        np.ptp(np.bincount([grid_index(b, m, 8) for b in range(size)], minlength=m))
        <= 1
    )


def test_large_level_mapping_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    levels = (3 * 2**28, 3 * 2**49)
    space = api.Space.from_parameters(
        (
            api.Integer("a", 0, levels[0] - 1),
            api.Integer("b", 0, levels[1] - 1),
            api.Continuous("x", 0, 1),
        )
    )

    def reference(unit: Points, g: int, rng: np.random.Generator) -> Points:
        result = unit.copy()
        for row in result:
            for i, m in enumerate(levels):
                row[i] = (int(row[i] * 2**g) * m + int(rng.integers(m))) // 2**g
        return result

    for scramble in (False, True):
        rng = np.random.default_rng(1)
        unit = qmc.Sobol(3, rng=rng, scramble=scramble).random_base2(5)
        expected = reference(unit, 30, rng)
        for _ in range(2):
            np.testing.assert_array_equal(
                api.sample(
                    32, space, "sobol", seed=1, config=api.SobolConfig(scramble)
                ).points,
                expected,
            )
    method: api.Method
    for method, counts in (
        ("gfp", [30]),
        ("best-candidate", [1, 10, 20]),
        ("maxpro", [100]),
    ):
        rng = np.random.default_rng(1)
        batches = [reference(rng.random((n, 3)), 53, rng) for n in counts]
        for _ in range(2):
            with patch.object(_mixed, "greedy", wraps=_mixed.greedy) as greedy:
                if method == "maxpro":
                    api.augment([[0, 0, 0]], 1, space, "maxpro", seed=1)
                else:
                    api.sample(3, space, method, seed=1)
            for call, batch in zip(greedy.call_args_list, batches, strict=True):
                np.testing.assert_array_equal(call.args[1], batch)
    for bits in (30, 53):
        monkeypatch.setattr(covering, "SOBOL_MAX_DIM", 3 if bits == 30 else 2)
        rng = covering._probe_generator()
        engine = qmc.Sobol(3, rng=rng) if bits == 30 else None
        first, second = probes(space), probes(space)
        for _ in range(2):
            n = covering._batch_rows(3)
            unit = engine.random(n) if engine else rng.random((n, 3))
            expected = reference(unit, bits, rng)
            np.testing.assert_array_equal(next(first), expected)
            np.testing.assert_array_equal(next(second), expected)


@pytest.mark.parametrize("method", api.list_methods())
def test_capacity_and_replay(method: api.Method) -> None:
    for n in (5, 6):
        design = api.sample(n, SMALL, method, seed=7)
        assert len(set(map(tuple, design.points))) == n
        assert design == api.sample(n, SMALL, method, seed=7)
    with pytest.raises(ValueError) as error:
        api.sample(7, SMALL, method)
    assert str(error.value) == (
        "expected at most 6 points, got 7. "
        "The space has 2 \u00d7 3 = 6 distinct combinations."
    )
    with pytest.raises(ValueError, match="distinct"):
        api.sample(5, NARROW, method, seed=7)
    mixed = api.sample(7, MIX, method, seed=7)
    assert mixed == api.sample(7, MIX, method, seed=7)
    assert api.evaluate(mixed) == api.evaluate_points(mixed.points, space=MIX)


def test_capacity_counts_distinct_existing_combinations() -> None:
    old = [[1, 1], [1, 1], [0, 9]]
    detail = (
        "The space has 2 \u00d7 3 = 6 distinct combinations. "
        "Existing points use 2, leaving 4 available."
    )
    with pytest.raises(ValueError) as error:
        api.augment(old, 5, SMALL, "gfp")
    assert str(error.value) == f"expected at most 4 new points, got 5. {detail}"
    with pytest.raises(ValueError) as error:
        api.select([*old, [0, 0], [0, 0]], 2, space=SMALL, existing=old)
    assert str(error.value) == (
        f"expected n_samples <= 1, got 2. {detail} "
        "The candidate pool covers 1 of the available combinations."
    )


def test_no_feasible_combination() -> None:
    space = api.Space.from_parameters((api.Boolean("flag"),))
    with pytest.raises(ValueError) as error:
        api.feasible_candidates(space, "flag and not flag", 1, seed=2)
    assert str(error.value) == (
        "expected 1 feasible point, got 0 (evaluated 2, accepted 0, unique 0). "
        "The finite space is exhausted. The space has 2 distinct combinations. "
        "Relax the constraint."
    )


def test_capacity_beyond_integer_string_limit() -> None:
    space = api.Space.from_parameters(
        tuple(api.Integer(f"x{i}", 0, 2**51 - 1) for i in range(281))
    )
    with pytest.raises(ValueError) as error:
        api.select([[0] * 281], 2, space=space, existing=[[1] * 281])
    assert str(error.value) == (
        "expected n_samples <= 1, got 2. "
        "The space has about 1.150e+4314 distinct combinations. "
        "Existing points use 1, leaving about 1.150e+4314 available. "
        "The candidate pool covers 1 of the available combinations."
    )


def test_capacity_omits_long_product() -> None:
    space = api.Space.from_parameters(tuple(api.Boolean(f"x{i}") for i in range(12)))
    with pytest.raises(ValueError) as error:
        api.sample(4097, space, "lhs")
    assert str(error.value) == (
        "expected at most 4096 points, got 4097. "
        "The space has 4096 distinct combinations."
    )


@pytest.mark.parametrize("method", api.list_augment_methods())
def test_saturated_augmentation(method: api.Method) -> None:
    old = [[1, 1], [1, 1]]
    result = api.augment(old, 5, SMALL, method, seed=4)
    np.testing.assert_array_equal(result.points[:2], old)
    assert len(set(map(tuple, result.points))) == 6
    assert result == api.augment(old, 5, SMALL, method, seed=4)
    with pytest.raises(
        ValueError,
        match=r"expected at most 0 new points, got 1.*use 6, leaving 0 available",
    ):
        api.augment(result.points, 1, SMALL, method)
    fixed = np.array([[0.2, 0, 0, 0]] * 2)
    design = api.augment(fixed, 4, MIX, method, seed=9)
    assert design == api.augment(fixed, 4, MIX, method, seed=9)
    assert len(set(map(tuple, design.points))) == 5
    if method == "maxpro":
        assert len(set(design.points[:, 0])) == 5
        assert api.evaluate(design).maxpro_criterion == math.inf
        with pytest.raises(ValueError, match="distinct"):
            api.augment([[1, 0]], 2, NARROW, "maxpro", seed=1)


@pytest.mark.parametrize("n", [2, 6, 7])
def test_balanced_lhs(n: int) -> None:
    points = api.sample(n, MIX, "lhs", seed=1, config=api.LHSConfig(None, False)).points
    assert sorted((points[:, 0] * n).astype(int)) == list(range(n))
    for i, m in enumerate((3, 3, 2), 1):
        assert (
            np.ptp(
                np.bincount((points[:, i] - MIX.bounds[i, 0]).astype(int), minlength=m)
            )
            <= 1
        )
    huge = api.Space.from_parameters((api.Integer("big", 0, 2**50),))
    assert len(set(api.sample(n, huge, "lhs", seed=1).points[:, 0])) == n


def test_large_product_and_lhs_repair() -> None:
    space = api.Space.from_parameters(
        tuple(api.Integer(f"i{i}", 0, 2**40) for i in range(3))
    )
    assert len(set(map(tuple, api.sample(8, space, "gfp", seed=3).points))) == 8
    for n in range(1, 7):
        rows = _mixed._balanced(
            SMALL, np.zeros((n, 2)), np.random.default_rng(1), repair=True
        )
        assert len(set(map(tuple, rows))) == n
        for i, levels in enumerate(((0, 1), (0, 1, 9))):
            assert np.ptp([(rows[:, i] == x).sum() for x in levels]) <= 1


def test_equation_nine_and_exact_covering() -> None:
    space = api.Space.from_parameters(
        (api.Discrete("step", (0.1, 0.2, 1.0)), api.Categorical("c", ("x", "y", "z")))
    )
    for code, factor in ((0, 9.0), (2, 9 / 16)):
        report = api.evaluate_points([[0.1, 0], [0.2, code]], space=space)
        assert report.centered_discrepancy is None
        assert report.min_distance == pytest.approx(math.hypot(1 / 9, bool(code)))
        assert report.projection_2d_min_distance == report.min_distance
        assert report.maxpro_criterion == pytest.approx(
            math.sqrt(factor) / (1 / 9 + 1 / 3)
        )
    single = api.evaluate_points([[0.1, 0]], space=space)
    assert single.covering_radius == pytest.approx(math.sqrt(2))
    assert single.min_distance is single.maxpro_criterion is None
    full = api.evaluate(api.sample(9, space, "sobol", seed=1))
    assert full.covering_radius == 0 and full.maxpro_criterion is not None
    assert math.isfinite(full.maxpro_criterion)
    repeated = api.evaluate_points([[0, 0], [0, 0]], space=SMALL)
    assert repeated.min_distance == 0 and repeated.maxpro_criterion == pytest.approx(6)


@pytest.mark.parametrize("start", [0, 2])
def test_blocks_and_gradient(start: int) -> None:
    space = api.Space.from_parameters((*MIX.parameters, api.Continuous("y", -2, 2)))
    geometry = Geometry(space)
    geometry.block = 4
    values = geometry.encode(api.sample(9, space, "lhs", seed=2).points)

    def gaps(left: Points, right: Points) -> Points:
        delta = np.abs(left - right)
        delta[..., 2:4] = delta[..., 2:4] != 0
        return delta

    offsets = np.array([0, 1 / 3, 1 / 3, 1 / 2, 0])

    def reference(points: Points) -> float:
        terms = [
            np.prod((gaps(points[i], points[j]) + offsets) ** -2)
            for i in range(start, len(points))
            for j in range(i)
        ]
        return math.log(float(np.mean(terms))) / 5

    value, grad = geometry.objective(values, start, gradient=True)
    assert value == pytest.approx(reference(values))
    for i, j in np.ndindex(grad.shape):
        h = np.zeros_like(values)
        h[start + i, (0, 4)[j]] = 1e-7
        expected = (reference(values + h) - reference(values - h)) / 2e-7
        assert grad[i, j] == pytest.approx(expected, abs=1e-7)
    nearest, _, logs = geometry.scores(values[3:], values[:3], True)
    delta = gaps(values[3:, None], values[None, :3])
    np.testing.assert_allclose(nearest, (delta**2).sum(axis=2).min(axis=1))
    np.testing.assert_allclose(
        np.exp(logs), np.prod((delta + offsets) ** -2, axis=2).sum(axis=1)
    )


@pytest.mark.parametrize("criterion", ["maximin", "maxpro"])
def test_nominal_permutation_and_select(criterion: api.SelectCriterion) -> None:
    config = api.SelectConfig(criterion)
    pool = np.array(
        [[0, 0, 2, 1], [0.5, 0, 0, 0], [0.5, 0, 0, 0], [0.2, 1, 1, 0], [1, -1, 2, 0]]
    )
    permuted = pool.copy()
    permuted[:, 2] = np.array([2, 0, 1])[pool[:, 2].astype(int)]
    first = api.select(pool, 4, space=MIX, config=config)
    assert first.indices[0] == 1 and 2 not in first.indices
    assert first == api.select(pool, 4, space=MIX, config=config)
    np.testing.assert_array_equal(
        first.indices, api.select(permuted, 4, space=MIX, config=config).indices
    )
    # Scoring is invariant under recoding. For an exact coverage comparison
    # use the full product (a fixed finite Sobol' probe set need not permute).
    original = api.evaluate_points(pool[first.indices], space=MIX)
    recoded = api.evaluate_points(permuted[first.indices], space=MIX)
    assert original.min_distance == recoded.min_distance
    assert original.maxpro_criterion == recoded.maxpro_criterion
    assert original.projection_2d_min_distance == recoded.projection_2d_min_distance
    finite = api.Space.from_parameters(MIX.parameters[1:])
    assert api.evaluate_points(pool[:, 1:], space=finite) == api.evaluate_points(
        permuted[:, 1:], space=finite
    )
    with pytest.raises(ValueError, match="distinct"):
        api.select(pool, 4, space=MIX, existing=pool[:1], config=config)
    nominal = api.Space.from_parameters(MIX.parameters[2:])
    assert api.select(
        [[2, 0], [0, 0], [1, 1]], 2, space=nominal, config=config
    ).indices.tolist() == [0, 2]
    with pytest.raises(ValueError, match="candidates"):
        api.select([[1, 0.5]], 1, space=SMALL)


def test_maximin_spread_factor() -> None:
    # Two numeric columns and 3 x 2 nominal slices, capped by the design size.
    assert Geometry(MIX).spread(4) == pytest.approx((1.5 * 4**0.5) ** 2)
    assert Geometry(MIX).spread(100) == pytest.approx((1.5 * 6**0.5) ** 2)
    assert Geometry(SMALL).spread(10) == pytest.approx((1.5 * 2) ** 2)
    numeric = api.Space.from_parameters(MIX.parameters[:2])
    nominal = api.Space.from_parameters(MIX.parameters[2:])
    assert math.isinf(Geometry(numeric).spread(10))
    assert math.isinf(Geometry(nominal).spread(10))


def test_maximin_avoids_numeric_coincidence_across_levels() -> None:
    space = api.Space.from_parameters((api.Continuous("x", 0, 1), api.Boolean("b")))
    existing = [[0.0, 0], [1.0, 0]]
    # The other level at x = 0 is farther in the full distance (1 vs 0.25),
    # but it repeats an existing numeric coordinate.
    pool = [[0.0, 1], [0.5, 0]]
    config = api.SelectConfig("maximin")
    chosen = api.select(pool, 1, space=space, existing=existing, config=config)
    assert chosen.indices.tolist() == [1]


def test_maximin_breaks_numeric_ties_by_full_distance() -> None:
    space = api.Space.from_parameters(
        (api.Integer("i", 0, 1), api.Boolean("a"), api.Boolean("b"))
    )
    existing = [[0, 0, 0], [1, 0, 0]]
    # Both candidates repeat a numeric value; the second differs in more
    # nominal columns from its nearest existing point.
    pool = [[0, 1, 0], [1, 1, 1]]
    config = api.SelectConfig("maximin")
    chosen = api.select(pool, 1, space=space, existing=existing, config=config)
    assert chosen.indices.tolist() == [1]
    # Numeric ties are unavoidable once both integers are used.
    for method in ("gfp", "best-candidate"):
        full = api.augment(existing, 6, space, method, seed=0)
        assert len({tuple(row) for row in full.points}) == 8


def test_maxpro_select_fallback_uses_mixed_maximin() -> None:
    space = api.Space.from_parameters(
        (api.Continuous("x", 0, 1), api.Continuous("y", 0, 1), api.Boolean("b"))
    )
    existing = [[0.0, 0.0, 0], [0.0, 1.0, 0]]
    # Both candidates share x with the existing rows, so every MaxPro score is
    # infinite. The first is farther in D but repeats an existing (x, y).
    pool = [[0.0, 0.0, 1], [0.0, 0.5, 0]]
    config = api.SelectConfig("maxpro")
    chosen = api.select(pool, 1, space=space, existing=existing, config=config)
    assert chosen.indices.tolist() == [1]


@pytest.mark.parametrize("method", ["gfp", "best-candidate"])
def test_maximin_numeric_projection_is_space_filling(method: api.Method) -> None:
    space = api.Space.from_parameters(
        (api.Continuous("x", 0, 1), api.Continuous("y", 0, 1), api.Boolean("b"))
    )
    gaps = []
    for seed in range(5):
        points = api.sample(20, space, method, seed=seed).points
        delta = points[:, None, :2] - points[None, :, :2]
        distances = np.sqrt((delta**2).sum(axis=2))
        gaps.append(distances[np.triu_indices(20, 1)].min())
    # Plain mixed maximin averaged about 0.045 here (research note).
    assert np.mean(gaps) > 0.09


def test_maxpro_infinite_step_and_refinement() -> None:
    # Every candidate shares its continuous coordinate with the fixed row.
    pool = [[0.5, 0, 1, 0], [0.5, 1, 2, 1]]
    selected = api.select(
        pool, 1, space=MIX, existing=[[0.5, 0, 0, 0]], config=api.SelectConfig("maxpro")
    )
    assert selected.indices.tolist() == [1]
    assert api.evaluate_points(pool, space=MIX).maxpro_criterion == math.inf
    raw = api.sample(10, MIX, "lhs", config=api.LHSConfig(None), seed=3)
    swapped = api.sample(10, MIX, "maxpro", config=api.MaxProConfig(100, False), seed=3)
    refined = api.sample(10, MIX, "maxpro", config=api.MaxProConfig(100), seed=3)
    np.testing.assert_array_equal(
        np.sort(raw.points, axis=0), np.sort(swapped.points, axis=0)
    )
    np.testing.assert_array_equal(swapped.points[:, 1:], refined.points[:, 1:])
    scores = [api.evaluate(d).maxpro_criterion for d in (raw, swapped, refined)]
    a, b, c = scores
    assert a is not None and b is not None and c is not None and a >= b >= c
    assert api.sample(1, MIX, "maxpro", seed=1).n_samples == 1


@pytest.mark.parametrize(
    "source",
    [
        'solver == "missing"',
        'solver < "b"',
        "flag+1 < 1",
        "flag == 1",
        "x[2] == 1",
        "flag == flag",
        "solver != solver",
        "solver == flag",
        "abs(`flag`) < 1",
        'solver == "a" != solver',
        "x[3] < 1",
        '"a" == "a"',
        "solver",
        "i == True",
        'solver == f"a"',
        "x[2] * 1 > 0",
    ],
)
def test_nominal_ast_rejected(source: str) -> None:
    with pytest.raises(ValueError, match="line 1"):
        api.parse_constraint(source, MIX)


def test_constraint_labels_and_boolean_logic() -> None:
    space = api.Space.from_parameters(
        (
            api.Categorical("solver name", ("a", 'x[0] # `flag` "and"')),
            api.Boolean("flag"),
            api.Discrete("d", (1.0, 2.0)),
        )
    )
    predicate = api.parse_constraint(
        """(`solver name` == 'x[0] # `flag` "and"' and flag != False) """
        'or ("a" == x[0] and not x[1])\nd + 1 > 1',
        space,
    )
    assert predicate([[1, 1, 2], [1, 0, 1], [0, 0, 1], [0, 1, 2]]).tolist() == [
        True,
        False,
        True,
        False,
    ]
    assert not api.parse_constraint("flag or sqrt(-d) > 0", space)([[1, 1, 1]])[0]
    result = api.feasible_candidates(space, predicate, 3, seed=2)
    assert result.n_evaluated == 8 and result.n_accepted == 4
    assert result.feasible_fraction == 0.5 and len(set(map(tuple, result.points))) == 3
    replay = api.feasible_candidates(space, predicate.text, 3, seed=2)
    np.testing.assert_array_equal(result.points, replay.points)
    with pytest.raises(ValueError) as error:
        api.feasible_candidates(space, predicate, 5, seed=2)
    assert str(error.value) == (
        "expected 5 feasible points, got 4 (evaluated 8, accepted 4, unique 4). "
        "The finite space is exhausted. "
        "The space has 2 \u00d7 2 \u00d7 2 = 8 distinct combinations. "
        "Request at most 4 candidates or relax the constraint."
    )
    with pytest.raises(ValueError, match=r"from 3 candidates.*Raise `max_candidates`"):
        api.feasible_candidates(space, "d < 0", 1, seed=2, config=api.FeasibleConfig(3))


@pytest.mark.parametrize(
    ("constraint", "n_feasible", "hint"),
    [
        ("", 3, "Request at most 2 candidates."),
        ("flag", 2, "Request at most 1 candidate or relax the constraint."),
        (
            "flag",
            3,
            "Request at most 1 candidate, or relax the constraint and request "
            "at most 2 candidates.",
        ),
        ("flag and not flag", 1, "Relax the constraint."),
        (
            "flag and not flag",
            3,
            "Relax the constraint and request at most 2 candidates.",
        ),
    ],
)
def test_exhaustion_hint_names_possible_remedies(
    constraint: str, n_feasible: int, hint: str
) -> None:
    space = api.Space.from_parameters((api.Boolean("flag"),))
    condition: Any = constraint or (lambda rows: np.ones(len(rows), dtype=np.bool_))
    with pytest.raises(ValueError) as error:
        api.feasible_candidates(space, condition, n_feasible, seed=0)
    assert str(error.value).endswith("The space has 2 distinct combinations. " + hint)


def test_unique_stopping_and_final_batch() -> None:
    def accept(rows: Points) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        assert not rows.flags.writeable
        return np.ones(len(rows), dtype=np.bool_)

    result = api.feasible_candidates(NARROW, accept, 4, seed=3)
    assert result.n_evaluated == result.n_accepted == 1024
    assert len(set(map(tuple, result.points))) == 4
    with pytest.raises(ValueError, match=r"got 4 from 1027 candidates \(1027 passed"):
        api.feasible_candidates(
            NARROW, accept, 5, seed=3, config=api.FeasibleConfig(1027)
        )
