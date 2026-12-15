"""Named parameter conversions through the public API."""

from collections import UserString
from fractions import Fraction
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from optiseed.api import Space, augment, select


def test_records_preserve_float64_bits_and_dimension_order() -> None:
    space = Space(np.array([[-1, 1], [0, 10]]), ("幅", "offset"))
    points = np.array([[-0.0, np.nextafter(0.0, 1.0)], [np.nextafter(1.0, 0.0), 10.0]])
    records = space.to_records(points)
    assert all(tuple(record) == space.names for record in records)
    assert all(type(value) is float for record in records for value in record.values())
    restored = space.from_records(records)
    assert restored.dtype == np.float64
    assert restored.shape == points.shape
    assert restored.tobytes() == points.tobytes()
    records[0]["幅"] = 1.0
    assert restored[0, 0] == points[0, 0] == 0.0
    restored[1, 1] = 0.0
    assert records[1]["offset"] == 10.0


def test_records_accept_unordered_mappings_and_default_names() -> None:
    space = Space(np.array([[0, 1], [-2, 2]]))
    records = (MappingProxyType({"x1": np.float64(-2), "x0": 1}),)
    np.testing.assert_array_equal(space.from_records(records), [[1.0, -2.0]])


@pytest.mark.parametrize(
    "points", [np.empty((0, 1)), [0.5], [[0, 1]], [[np.nan]], [[2]]]
)
def test_to_records_validates_points(points: np.typing.ArrayLike) -> None:
    with pytest.raises(ValueError, match=r"expected .*points"):
        Space(np.array([[0, 1]])).to_records(points)


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([], "n_samples >= 1"),
        ({"x0": 1}, "sequence of records"),
        ("", "sequence of records"),
        ([None], "mapping at record 0"),
        ([{"x0": 1}, {"other": 0}], "record 1.*missing.*x0.*unexpected.*other"),
        ([{"x0": 1, "extra": 2}], "unexpected.*extra"),
        ([{"x0": 1, 3: 0}], "str keys at record 0, got int key 3"),
        ([{UserString("x0"): 1}], "str keys at record 0, got UserString key"),
        ([{"x0": True}], "real number"),
        ([{"x0": "0.5"}], "real number"),
        ([{"x0": 0j}], "real number"),
        ([{"x0": [0]}], "real number"),
        ([{"x0": np.nan}], "finite points"),
        ([{"x0": np.inf}], "finite points"),
        ([{"x0": -0.1}], "within bounds"),
    ],
)
def test_from_records_rejects_invalid_input(records: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Space(np.array([[0, 1]])).from_records(records)  # type: ignore[arg-type]


def test_existing_records_in_augmentation_and_selection() -> None:
    space = Space(np.array([[0, 10]]), ("width",))
    existing = space.from_records([{"width": 0}])
    design = augment(existing, 2, space, "gfp", seed=42)
    assert design.to_records() == space.to_records(design.points)
    assert design.to_records()[0] == {"width": 0.0}
    selection = select([[1], [10], [5]], 2, space=space, existing=existing)
    assert selection.to_records() == [{"width": 10.0}, {"width": 5.0}]


@pytest.mark.parametrize("value", [2**53 + 1, np.uint64(2**53 + 1), -(2**53) - 1])
def test_from_records_checks_large_integers_exactly(value: int) -> None:
    space = Space(np.array([[-(2.0**53), 2.0**53]]))
    with pytest.raises(ValueError, match=r"within bounds.*outside"):
        space.from_records([{"x0": value}])


def test_from_records_accepts_integers_on_the_bounds() -> None:
    space = Space(np.array([[-(2.0**53), 2.0**53]]))
    records = [{"x0": 2**53}, {"x0": np.int64(-(2**53))}]
    points = space.from_records(records)  # type: ignore[arg-type]
    assert points.tolist() == [[2.0**53], [-(2.0**53)]]


def test_from_records_reports_an_integer_key_matching_a_name_as_a_type_error() -> None:
    space = Space(np.array([[0.0, 1.0]]), ("1",))
    with pytest.raises(ValueError, match="got int key 1"):
        space.from_records([{1: 0.5}])  # type: ignore[dict-item]


def test_from_records_accepts_str_subclass_names() -> None:
    space = Space(np.array([[0.0, 1.0]]), (np.str_("x0"),))
    assert space.from_records(space.to_records([[0.5]])).tolist() == [[0.5]]


def test_from_records_rejects_timedelta_values() -> None:
    with pytest.raises(ValueError, match=r"real number.*timedelta64"):
        Space(np.array([[0.0, 1.0]])).from_records([{"x0": np.timedelta64(1, "D")}])  # type: ignore[dict-item]


def test_from_records_checks_fractions_exactly() -> None:
    space = Space(np.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match=r"within bounds.*outside"):
        space.from_records([{"x0": Fraction(10**18 + 1, 10**18)}])  # type: ignore[dict-item]
    assert space.from_records([{"x0": Fraction(1, 4)}]).tolist() == [[0.25]]  # type: ignore[dict-item]


def test_from_records_checks_fractions_of_numpy_integers_exactly() -> None:
    half: Any = Fraction(np.int32(1), np.int32(2))  # type: ignore[call-overload]
    small: Any = Fraction(np.int64(1), np.int64(3000))  # type: ignore[call-overload]
    assert Space(np.array([[0.0, 0.9]])).from_records([{"x0": half}]).tolist() == [
        [0.5]
    ]
    assert Space(np.array([[0.0, 0.1]])).from_records([{"x0": small}]).shape == (1, 1)


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52, reason="longdouble is float64 here"
)
def test_from_records_checks_wide_floats_in_their_precision() -> None:
    above = np.nextafter(np.longdouble(1), np.longdouble(2))
    with pytest.raises(ValueError, match=r"within bounds.*outside"):
        Space(np.array([[0.0, 1.0]])).from_records([{"x0": above}])
