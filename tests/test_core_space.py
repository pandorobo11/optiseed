"""Tests for optiseed.core.space."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from optiseed.core.space import Space


def _space(bounds: list[list[float]], names: tuple[str, ...] = ()) -> Space:
    return Space(np.array(bounds), names)


@pytest.mark.parametrize(
    ("bounds", "shape"),
    [
        (np.zeros(3), "(3,)"),
        (np.zeros((2, 3)), "(2, 3)"),
        (np.zeros((0, 2)), "(0, 2)"),
        (np.zeros((1, 2, 2)), "(1, 2, 2)"),
    ],
)
def test_bounds_shape_is_validated(bounds: np.ndarray, shape: str) -> None:
    with pytest.raises(ValueError, match=f"got \\{shape[:-1]}\\)"):
        Space(bounds)


@pytest.mark.parametrize(
    "bounds", [[[0.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0], [2.0, 2.0]]]
)
def test_lower_must_be_below_upper(bounds: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="lower < upper"):
        _space(bounds)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_bounds_must_be_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="finite bounds"):
        _space([[0.0, bad]])


def test_bound_width_must_be_finite() -> None:
    with pytest.raises(ValueError, match="upper - lower to be finite"):
        _space([[-1e308, 1e308]])


def test_bounds_must_be_numeric() -> None:
    with pytest.raises(ValueError, match="bounds"):
        Space(np.array([["a", "b"]]))


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (("a",), "expected 2 names"),
        (("a", "b", "c"), "expected 2 names"),
        (("a", "a"), "duplicates \\['a'\\]"),
        (("a", ""), "non-empty str"),
        (("a", 1), "non-empty str"),
        (("a", "\ud800"), r"encodable as UTF-8, got '\\ud800'"),
        ("ab", "tuple of str"),
        (None, "tuple of str"),
    ],
)
def test_names_are_validated(names: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Space(np.array([[0.0, 1.0], [0.0, 1.0]]), names)  # type: ignore[arg-type]


@pytest.mark.parametrize("character", ["=", "+", "-", "@", "\t", "\r"])
def test_csv_formula_characters_are_only_forbidden_at_the_start(character: str) -> None:
    bounds = np.array([[0.0, 1.0]])
    name = f"{character}x"
    with pytest.raises(ValueError, match="expected names not starting") as error:
        Space(bounds, (name,))
    assert str(error.value).endswith(f"got {name!r}")

    embedded = f"a{character}b"
    assert Space(bounds, (embedded,)).names == (embedded,)


@pytest.mark.parametrize(
    "name",
    [
        " =x",
        "  +x",
        "\u3000@x",
        " \t-x",
        " \rx",
        "a;=1+1",
        "a; -1",
        "b\t@x",
        "a;b;=1+1;z",
        "a;\tb",
    ],
)
def test_names_that_can_start_a_formula_in_any_csv_cell_are_rejected(
    name: str,
) -> None:
    with pytest.raises(ValueError, match="also after leading whitespace") as error:
        Space(np.array([[0.0, 1.0]]), (name,))
    assert str(error.value).endswith(f"got {name!r}")


@pytest.mark.parametrize("name", ["a;b", "a b", "a\tb", "x=1", "a;", "a;;b", "1-2"])
def test_names_with_separators_but_no_formula_are_accepted(name: str) -> None:
    assert Space(np.array([[0.0, 1.0]]), (name,)).names == (name,)


def test_names_default_and_list_input() -> None:
    assert _space([[0.0, 1.0]] * 3).names == ("x0", "x1", "x2")
    space = Space(np.array([[0.0, 1.0]]), ["speed"])  # type: ignore[arg-type]
    assert space.names == ("speed",)


def test_n_dim() -> None:
    assert _space([[0.0, 1.0]] * 4).n_dim == 4


def test_bounds_are_a_read_only_copy() -> None:
    source = np.array([[0.0, 1.0], [2.0, 3.0]])
    space = Space(source)
    source[0, 0] = -10.0
    assert space.bounds[0, 0] == 0.0
    assert space.bounds.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        space.bounds[0, 0] = 5.0
    with pytest.raises(FrozenInstanceError):
        space.names = ("a", "b")  # type: ignore[misc]


def test_list_bounds_are_accepted() -> None:
    space = Space([[0, 1]])  # type: ignore[arg-type]
    assert space.bounds.dtype == np.float64


def test_equality() -> None:
    first = _space([[0.0, 1.0], [-5.0, 5.0]])
    assert first == _space([[0.0, 1.0], [-5.0, 5.0]])
    assert first != _space([[0.0, 1.0], [-5.0, 6.0]])
    assert first != _space([[0.0, 1.0], [-5.0, 5.0]], ("a", "b"))
    assert first != _space([[0.0, 1.0]])
    assert first != "space"


def test_space_is_unhashable() -> None:
    with pytest.raises(TypeError):
        hash(_space([[0.0, 1.0]]))


def test_unit_cube_round_trip_non_unit_bounds() -> None:
    space = _space([[-5.0, 5.0], [100.0, 200.0]])
    points = np.array([[-5.0, 100.0], [0.3, 150.5], [5.0, 200.0], [-4.9, 199.9]])
    unit = space.to_unit_cube(points)
    np.testing.assert_allclose(
        unit,
        [[0.0, 0.0], [0.53, 0.505], [1.0, 1.0], [0.01, 0.999]],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(space.from_unit_cube(unit), points, rtol=0, atol=1e-12)


def test_from_unit_cube_stays_within_bounds() -> None:
    space = _space([[0.1, 0.3], [-1e-3, 7.7]])
    points = space.from_unit_cube(np.array([[1.0, 1.0], [0.0, 0.0]]))
    assert np.array_equal(points, space.bounds.T[::-1])


def test_to_unit_cube_validates_points() -> None:
    space = _space([[-5.0, 5.0], [100.0, 200.0]])
    with pytest.raises(ValueError, match="outside"):
        space.to_unit_cube([[0.0, 99.0]])
    with pytest.raises(ValueError, match="shape"):
        space.to_unit_cube([[0.0]])
    with pytest.raises(ValueError, match="finite"):
        space.to_unit_cube([[np.nan, 150.0]])


def test_from_unit_cube_validates_points() -> None:
    space = _space([[-5.0, 5.0]])
    with pytest.raises(ValueError, match="outside"):
        space.from_unit_cube([[1.5]])
    with pytest.raises(ValueError, match="shape"):
        space.from_unit_cube([[0.5, 0.5]])


def test_from_unit_cube_keeps_exact_endpoints() -> None:
    space = _space([[-1e16, 1.0]])
    assert space.from_unit_cube([[1.0]]).tolist() == [[1.0]]
    assert space.from_unit_cube([[0.0]]).tolist() == [[-1e16]]
