"""Expression grammar and feasibility filtering in real coordinates."""

import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import ks_2samp, kstest

from optiseed import api

SPACE = api.Space(np.array([[-4, 4], [0, 8]]), ("a", "b"))


def test_boolean_arithmetic_and_comments() -> None:
    text = """# header
    0 <= b - a <= 3 # ignore `, quotes ' and parentheses (
    (a > 0 and not b >= 4) or a < -1

    +a ** 2 + 2*b / 4 <= 5.0e0
    """
    predicate = api.parse_constraint(text, SPACE)
    assert predicate.text == text
    assert predicate([[1, 1], [-2, 1], [1, 4], [2, 3], [1, 0], [-2, 2]]).tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_functions_and_broadcasting() -> None:
    test = api.parse_constraint(
        "min(abs(a), b, 3) < max(sqrt(b), -a, 1)\n"
        "abs(sin(pi) + cos(0) + tan(0) - log(e)) < 1e-12\n"
        "exp(0) <= 1",
        SPACE,
    )
    assert test([[2, 4], [-3, 2], [0, 0]]).tolist() == [False, True, True]
    assert test(np.empty((0, 2))).shape == (0,)
    with pytest.raises(ValueError, match="shape"):
        test([1, 2])


def test_quoted_names_positions_and_reserved_words() -> None:
    names = ("temperature [K]", "x", "pi", "sin", "a#`b", "e", "___", "a", "class")
    space = api.Space(np.tile([0, 10], (len(names), 1)), names)
    test = api.parse_constraint(
        "`temperature [K]` < x < `pi` < pi < `sin` < `a#``b` < `e`\n"
        "e < x[2] and x[0] < x[1] and sin(0) < ___ < `a` < `class`",
        space,
    )
    assert test([np.arange(1, 10), np.arange(9, 0, -1)]).tolist() == [True, False]


def test_unicode_diagnostic_after_quoted_name() -> None:
    space = api.Space(SPACE.bounds, ("圧力", "温 度"))
    with pytest.raises(ValueError, match="line 2, column 16: unknown name 'presure'"):
        api.parse_constraint("\n  圧力 + `温 度` < presure", space)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "# ignored",
        "a + b",
        "-a",
        "not a",
        "a and b",
        "a < b or 2",
        "(a<b)+1 < 2",
        "a == b == 1",
        "a != b",
        "a is b",
        "a in b",
        "a % b < 1",
        "a // b < 1",
        "a & b < 1",
        "a ^ b < 1",
        "x[-1]<0",
        "x[2]<0",
        "x[1.0]<0",
        "x[True]<0",
        "x[0:1]<1",
        "x[a]<0",
        "a[0]<0",
        "x[1+0]<0",
        "`x`[0]<1",
        "a <",
        "a`b` < 1",
        "`bad < 1",
        "`a`b < 1",
        "`unknown` < 1",
        "1j < b",
        "True < b",
        "__import__('os')",
        "__import__(a)<1",
        "x.__class__",
        "().__class__",
        "a.real < 1",
        "a.method() < 1",
        "(lambda: 1)() < 2",
        "(lambda x: x)<a",
        "[i for i in a]<1",
        "min(i for i in a)<1",
        "(a:=1)<2",
        "'a' < b",
        'f"{a}" < b',
        "min(*a, b)<1",
        "max(a, **b)<1",
        "abs(x=a)<1",
        "min(a)<1",
        "sqrt(a,b)<1",
        "abs<1",
        "1 if a else b",
        "a<1; b>2",
        "(" * 60 + "a<b" + ")" * 60,
        "-" * 80 + "a<b",
        "9" * 400 + "<1",
        " " * 4097,
        "\ud800 < 1",
    ],
)
def test_invalid_syntax(source: str) -> None:
    with pytest.raises(ValueError, match=r"line 1, column \d+:"):
        api.parse_constraint(source, SPACE)


@pytest.mark.parametrize(
    ("source", "column", "message"),
    [
        # Syntax hints depend only on the symbol at the reported position.
        ("a = 1", 3, "write `==` for equality"),
        ("a =< 1", 3, "write `==` for equality"),
        ("a < 1 && b < 1", 8, "use `and` or `or`"),
        ("a < 1 || b < 1", 8, "use `and` or `or`"),
        ("a \u2264 1", 3, "unexpected character '\u2264'"),
        ("\uff11 < a", 1, "unexpected character '\uff11'"),
        ("a\u3000< 1", 2, r"unexpected character '\u3000'"),
        ("2a < 1", 1, "such as `2*a`"),
        # Everything else gets the general message, without a guess.
        ("(a = 1) and b < 1", 2, "could not read this condition"),
        ("a b < 1", 3, "could not read this condition"),
        ("a <", 1, "could not read this condition"),
        ("(a < 1", 1, "could not read this condition"),
        ("a < 1;", 6, "could not read this condition"),
        # Parsed expressions that the grammar does not allow.
        ("a^2 < 1", 1, "unsupported operator `^`"),
        ("a % 2 < 1", 1, "unsupported operator `%`"),
        ("a < 1 & b < 1", 5, "use `and` or `or`"),
        ("a + b", 1, "with a comparison"),
        ("a < 1 and b", 11, "with a comparison"),
        ("a < 1, b < 1", 1, "unexpected comma"),
        ("a < 1,000", 1, "unexpected comma"),
        ("log10(a) < 1", 1, "unknown function `log10`, expected one of `abs`, `sqrt`"),
        ("abs(x=a) < 1", 1, "named arguments are not supported"),
        ("a < ()", 5, "expected a numeric expression"),
        ("`a`(2) < 1", 1, "expected a numeric expression"),
        ("a < True", 5, "expected a numeric expression"),
        ("a != 1", 1, "`!=` works only with categorical and boolean"),
        ("a in b", 1, "unsupported comparison"),
        ("a == 'A'", 1, "compare a categorical parameter with a quoted label"),
        ("missing == 'A'", 1, "unknown name 'missing'"),
        ("mat == A", 1, "categorical parameter 'mat', such as 'A'"),
        ("'C' != mat", 1, "unknown label 'C' for 'mat'; expected one of 'A', 'B'"),
        ("mat == 1", 1, "such as 'A', got 1"),
        ("on == 1", 1, "`True` or `False` for boolean parameter 'on', got 1"),
        ("mat < 'B'", 1, "got categorical parameter 'mat'"),
        ("on + 1 < 2", 1, "got boolean parameter 'on'"),
    ],
)
def test_mistakes_are_explained(source: str, column: int, message: str) -> None:
    space = api.Space.from_parameters(
        (
            api.Continuous("a", 0, 1),
            api.Continuous("b", 0, 1),
            api.Categorical("mat", ("A", "B")),
            api.Boolean("on"),
        )
    )
    with pytest.raises(ValueError, match=re.escape(message)) as info:
        api.parse_constraint(source, space)
    assert str(info.value).startswith(f"line 1, column {column}: ")


def test_nan_cannot_be_hidden() -> None:
    with np.errstate(all="raise"):
        for source in ("not sqrt(a) > 2", "b > 0 or log(a) > 0", "sqrt(a)**0 > 0"):
            test = api.parse_constraint(source, SPACE)
            assert test(np.array([[-1, 1], [1, 1], [np.nan, 1]])).tolist() == [
                False,
                True,
                False,
            ]
        assert not api.parse_constraint("not 0/0 < 1", SPACE)([[1, 1]]).any()


def test_filtered_prefix_and_statistics() -> None:
    test = api.parse_constraint("a**3 < 0", SPACE)
    pool = api.feasible_candidates(SPACE, test, 600, seed=7)
    assert pool.n_evaluated == 2048
    assert pool.seed == 7 and pool.constraint_text == test.text
    assert pool.feasible_fraction == 0.5
    assert not pool.points.flags.writeable
    raw = api.sample(2048, SPACE, "sobol", seed=7).points
    np.testing.assert_array_equal(pool.points, raw[raw[:, 0] < 0][:600])
    replay = api.feasible_candidates(SPACE, test.text, 600, seed=7)
    np.testing.assert_array_equal(pool.points, replay.points)


def test_seed_and_selection() -> None:
    def feasible(points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        return points[:, 0] + points[:, 1] <= 4

    pool = api.feasible_candidates(SPACE, feasible, 100)
    assert pool.constraint_text is None and 0 <= pool.seed < 2**63
    replay = api.feasible_candidates(SPACE, "a+b<=4", 100, seed=pool.seed)
    np.testing.assert_array_equal(pool.points, replay.points)
    first = api.select(pool.points, 10, space=SPACE)
    extra = api.select(pool.points, 10, space=SPACE, existing=first.points)
    assert feasible(first.points).all() and feasible(extra.points).all()
    assert not set(first.indices).intersection(extra.indices)


def test_exact_budget() -> None:
    sizes = []

    def accept(points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        sizes.append(len(points))
        return np.equal(np.arange(len(points)), 0)

    with pytest.raises(
        ValueError, match=r"got 3 from 13 .*fraction 0.230769.*Raise `max_candidates`"
    ):
        api.feasible_candidates(SPACE, accept, 5, config=api.FeasibleConfig(13))
    assert sizes == [8, 4, 1]
    with pytest.raises(ValueError, match="got 0 from 7"):
        api.feasible_candidates(SPACE, "a**3 > 125", 1, config=api.FeasibleConfig(7))


@pytest.mark.parametrize(
    "bad",
    [
        True,
        [True],
        np.ones(1024),
        np.ones((1024, 1), bool),
        # Masked entries are not decisions, even with a boolean dtype.
        np.ma.array(np.ones(1024, bool), mask=np.arange(1024) % 2 == 0),
    ],
)
def test_callable_output(bad: Any) -> None:
    with pytest.raises(ValueError, match="boolean array"):
        api.feasible_candidates(SPACE, lambda _: bad, 2)


def test_invalid_parameters() -> None:
    bad: Any = object()
    other = api.Space(SPACE.bounds)
    with pytest.raises(ValueError, match="same space"):
        api.feasible_candidates(other, api.parse_constraint("a<b", SPACE), 2)
    with pytest.raises(ValueError, match="Space"):
        api.parse_constraint("a<b", bad)
    with pytest.raises(ValueError, match="Space"):
        api.feasible_candidates(bad, "a<b", 2)
    with pytest.raises(ValueError, match="callable"):
        api.feasible_candidates(SPACE, bad, 2)
    with pytest.raises(ValueError, match="FeasibleConfig"):
        api.feasible_candidates(SPACE, "a<b", 2, config=bad)
    with pytest.raises(ValueError, match="n_feasible"):
        api.feasible_candidates(SPACE, "a<b", 0)
    for limit in (0, 2**30 + 1):
        with pytest.raises(ValueError, match="max_candidates"):
            api.FeasibleConfig(limit)
    pool = api.feasible_candidates(SPACE, "1<2", 2, seed=0)
    assert pool.feasible_fraction == 1
    with pytest.raises(ValueError, match="n_accepted"):
        replace(pool, n_accepted=1)
    with pytest.raises(ValueError, match="constraint_text"):
        replace(pool, constraint_text=bad)
    with pytest.raises(ValueError, match="Space"):
        replace(pool, space=bad)


def test_unreachable_request_fails_before_sampling() -> None:
    calls = []

    def accept(points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        calls.append(len(points))
        return np.ones(len(points), bool)

    with pytest.raises(ValueError, match=r"n_feasible <= max_candidates \(8\), got 9"):
        api.feasible_candidates(SPACE, accept, 9, config=api.FeasibleConfig(8))
    assert calls == []


def test_name_with_line_break_needs_positional_index() -> None:
    space = api.Space(np.array([[-1.0, 1.0]]), ("a\nb",))
    with pytest.raises(ValueError, match=r"line break cannot be quoted, use x\[i\]"):
        api.parse_constraint("`a\nb` < 0", space)
    assert api.parse_constraint("x[0] < 0", space)([[-0.5], [0.5]]).tolist() == [
        True,
        False,
    ]


def test_affine_rows_in_original_coordinates() -> None:
    space = api.Space(SPACE.bounds, ("a b", "pi"))
    expr = api.parse_constraint(
        "-e < +(`a b` - 2) * 3 / (1 + 1) <= pi + 2 * x[1]\n"
        "`pi` >= -x[0] and x[0] > 1\n1 < 2",
        space,
    )
    a, b = expr._linear_rows()
    np.testing.assert_array_equal(a, [[-1.5, 0], [1.5, -2], [-1, -1], [-1, 0], [0, 0]])
    np.testing.assert_allclose(b, [np.e - 3, np.pi + 3, 0, -1, 1], rtol=1e-15)


@pytest.mark.parametrize(
    "line",
    [
        "a < 1 or b < 2",
        "not a < 1",
        "a < 1 and abs(b) < 2",
        "0 < a < b**2",
        "a*b < 2",
        "a/b < 1",
        "a/0 < 1",
        "a < 1e999",
        "1e-200 * (1e-120 * a) * 1e300 <= 0",
        "1e-200 * (1e-200 * a) <= 0",
        "1e-200 * a <= 1e200 * b",
        "a + sin(b) < 1",
        "a * (b - b) < 2",
    ],
)
def test_skip_whole_unusable_line(line: str) -> None:
    a, b = api.parse_constraint(f"{line}\nb > 1", SPACE)._linear_rows()
    np.testing.assert_array_equal(a, [[0, -1]])
    np.testing.assert_array_equal(b, [-1])


UNIT = api.Space(np.array([[0, 1], [0, 1]]))


def test_unchanged_sobol_prefix() -> None:
    # First three passing rows on 0.4.1, seed 42.
    expected = [
        [0.20519809238612652, 0.6625079745426774],
        [0.6663575898855925, 0.06745565216988325],
        [0.2548920400440693, 0.35129675455391407],
    ]

    def triangle(x: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        return x[:, 0] + x[:, 1] <= 1

    for predicate in (triangle, "x0+x1<=1", "x0**2+x1**2<=1", "x0+x1<=1-1e-10"):
        pool = api.feasible_candidates(UNIT, predicate, 3, seed=42)
        np.testing.assert_array_equal(pool.points, expected)


def test_triangle_uniformity() -> None:
    def triangle(x: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        return x[:, 0] + x[:, 1] <= 0.25

    tight = api.feasible_candidates(UNIT, "x0+x1<=0.25", 4096, seed=42)
    full = api.feasible_candidates(UNIT, triangle, 4096, seed=42)
    assert tight.n_evaluated * 10 < full.n_evaluated
    assert 0.48 < tight.feasible_fraction < 0.52
    assert triangle(tight.points).all()

    # Each barycentric coordinate has CDF 2u-u². Compare KS distances,
    # avoiding independent-sample p-values for low-discrepancy sequences.
    def barycentric(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.column_stack((4 * x, 1 - 4 * x.sum(axis=1)))

    for u, v in zip(
        barycentric(tight.points).T, barycentric(full.points).T, strict=True
    ):
        assert kstest(u, lambda z: 2 * z - z * z).statistic < 0.01
        assert ks_2samp(u, v, method="asymp").statistic < 0.01


def test_tiny_triangle_and_replay() -> None:
    text = "x0+x1 <= 0.00141421356237"
    config = api.FeasibleConfig(1024)
    with pytest.raises(ValueError, match="got 0 from 1024"):
        api.feasible_candidates(
            UNIT,
            lambda x: x.sum(axis=1) <= 0.00141421356237,
            128,
            seed=42,
            config=config,
        )
    expr = api.parse_constraint(text, UNIT)
    pool = api.feasible_candidates(UNIT, expr, 128, seed=42, config=config)
    assert expr(pool.points).all() and pool.n_evaluated == 1024
    assert pool.n_accepted == 511
    replay = api.feasible_candidates(UNIT, text, 128, seed=42)
    np.testing.assert_array_equal(pool.points, replay.points)


def test_mixed_relaxation() -> None:
    space = api.Space.from_parameters(
        (
            api.Categorical("color", ("red", "blue")),
            api.Integer("n", 1, 2),
            api.Continuous("length", -10, 10),
            api.Discrete("d", (2.0, 3.0)),
        )
    )
    expr = api.parse_constraint('n + d - 2 <= length <= 1.01\ncolor == "red"', space)
    a, _ = expr._linear_rows()
    np.testing.assert_array_equal(a, [[0, 1, -1, 1], [0, 0, 1, 0]])
    pool = api.feasible_candidates(
        space, expr, 80, seed=42, config=api.FeasibleConfig(1024)
    )
    assert expr(pool.points).all()
    assert 0.1 < pool.feasible_fraction < 0.15
    assert np.ptp(pool.points[:, 2]) > 0.009


@pytest.mark.parametrize("text", ["a > 5", "a+b<=2\na+b>=3", "2 < 1"])
def test_linear_infeasible(text: str) -> None:
    with pytest.raises(
        ValueError,
        match=r"appear to have no solution inside the bounds \(0 of 32 tested",
    ):
        api.feasible_candidates(SPACE, text, 1, seed=0, config=api.FeasibleConfig(32))


def test_infeasibility_found_only_by_hit_and_run() -> None:
    # The violation is below the sampling box's relative tolerance.
    space = api.Space(np.array([[0, 2e9]]), ("a",))
    with pytest.raises(
        ValueError, match=r"^the linear constraint lines appear"
    ) as info:
        api.feasible_candidates(
            space, "a <= -1", 1, seed=42, config=api.FeasibleConfig(32)
        )
    assert "max_candidates" not in str(info.value)


def test_presolve_infeasibility_does_not_reject_feasible_pool() -> None:
    space = api.Space.from_parameters(
        (
            api.Integer("x0", 0, 2),
            api.Integer("x1", 0, 2),
            api.Continuous("z", 0, 1),
        )
    )
    expr = api.parse_constraint("x1 <= 1 + 2e-9*(x0-1)\nx0 <= x1\nx0+x1 >= 2", space)
    assert expr([[1, 1, 0.5]])[0]
    pool = api.feasible_candidates(space, expr, 10, seed=42)
    full = api.feasible_candidates(space, lambda x: expr(x), 10, seed=42)
    np.testing.assert_array_equal(pool.points, full.points)
    assert pool.n_evaluated == full.n_evaluated
    assert pool.n_accepted == full.n_accepted


def test_no_infeasibility_hint_once_a_candidate_passes() -> None:
    space = api.Space.from_parameters(
        (
            api.Integer("x0", 0, 2),
            api.Integer("x1", 0, 2),
            api.Continuous("z", 0, 1),
        )
    )
    expr = api.parse_constraint("x1 <= 1 + 2e-9*(x0-1)\nx0 <= x1\nx0+x1 >= 2", space)
    with pytest.raises(ValueError, match="Raise `max_candidates`") as info:
        api.feasible_candidates(space, expr, 10, seed=42, config=api.FeasibleConfig(64))
    assert "(0 passed" not in str(info.value)
    assert "no solution" not in str(info.value)


def test_mixed_infeasible_hint_after_budget_exhaustion() -> None:
    space = api.Space.from_parameters(
        (api.Integer("n", 0, 2), api.Continuous("z", 0, 1))
    )
    with pytest.raises(ValueError, match=r"appear to have no solution.*0 of 32 tested"):
        api.feasible_candidates(
            space, "n > 3", 1, seed=42, config=api.FeasibleConfig(32)
        )


def test_subnormal_coefficient_preserves_full_box() -> None:
    space = api.Space(np.array([[0.0, 1.0]]))
    expr = api.parse_constraint("1e-323*x0 <= 0", space)
    assert expr([[0.1]])[0]
    pool = api.feasible_candidates(space, expr, 10, seed=42)
    full = api.feasible_candidates(space, lambda x: expr(x), 10, seed=42)
    np.testing.assert_array_equal(pool.points, full.points)


def test_cancellation_does_not_cut_off_feasible_points() -> None:
    pool = api.feasible_candidates(UNIT, "x0 + 1e16 <= 1e16", 64, seed=7)
    np.testing.assert_array_equal(
        pool.points, api.sample(64, UNIT, "sobol", seed=7).points
    )


def test_solver_numerical_failure_uses_full_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "optiseed.strategies.feasible.linprog",
        lambda *args, **kwargs: SimpleNamespace(status=4, success=False),
    )
    pool = api.feasible_candidates(UNIT, "x0 < 0.5", 16, seed=42)
    raw = api.sample(64, UNIT, "sobol", seed=42).points
    np.testing.assert_array_equal(pool.points, raw[raw[:, 0] < 0.5][:16])


def test_overflow_in_row_scaling_uses_full_box() -> None:
    pool = api.feasible_candidates(SPACE, "1e308 * a < 0", 16, seed=42)
    raw = api.sample(64, SPACE, "sobol", seed=42).points
    np.testing.assert_array_equal(pool.points, raw[raw[:, 0] < 0][:16])


def test_log_sampling_box() -> None:
    space = api.Space.from_parameters([api.Continuous("Re", 1e4, 1e8, scale="log")])
    pool = api.feasible_candidates(space, "Re <= 1e6", 4096, seed=42)
    assert pool.n_evaluated == 4096
    re = pool.points[:, 0]
    u = np.log10(re / 1e4) / 2
    assert 0 <= u.min() < 0.001 and 0.999 < u.max() <= 1
    assert abs(np.count_nonzero(re < 1e5) - 2048) <= 2
    assert kstest(u, "uniform").statistic < 0.001


def test_log_and_linear_sampling_box() -> None:
    space = api.Space.from_parameters(
        [api.Continuous("Re", 1e4, 1e8, scale="log"), api.Continuous("y", 0, 1)]
    )
    text = "1e5 <= Re\nRe + 9e5*y <= 1e7"
    pool = api.feasible_candidates(space, text, 8192, seed=42)
    assert pool.n_evaluated <= 9216
    re, y = pool.points.T
    assert api.parse_constraint(text, space)(pool.points).all()
    assert re.min() < 1.01e5 and re.max() > 9.8e6
    assert y.min() < 0.001 and y.max() > 0.999
    # At fixed y the log interval ends at log10(1e7 - 9e5*y).
    length = np.log10(100 - 9 * y)
    u = np.log10(re / 1e5) / length
    assert kstest(u, "uniform").statistic < 0.005
    assert abs(np.mean(re < 1e6) - np.mean(1 / length)) < 0.005


def test_linear_sampling_box_replay() -> None:
    # Fixed-seed reference from main (48082cb), including LP padding.
    pool = api.feasible_candidates(
        api.Space(np.array([[0.0, 1.0]])), "x0 <= 0.5", 3, seed=42
    )
    np.testing.assert_array_equal(
        pool.points[:, 0], [0.10259904824505732, 0.491325581028316, 0.2527820308958063]
    )
