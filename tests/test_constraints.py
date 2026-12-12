"""Expression grammar and feasibility filtering in real coordinates."""

from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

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
        "a == b",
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
    test = api.parse_constraint("a < 0", SPACE)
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
        ValueError, match=r"got 3 from 13 .*fraction 0.230769.*Increase max_candidates"
    ):
        api.feasible_candidates(SPACE, accept, 5, config=api.FeasibleConfig(13))
    assert sizes == [8, 4, 1]
    with pytest.raises(ValueError, match="got 0 from 7"):
        api.feasible_candidates(SPACE, "a > 5", 1, config=api.FeasibleConfig(7))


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
