"""Unit tests of the GUI widget-value conversion (``optiseed.gui.state``)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import state

# --- seed -------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_blank_seed_is_none(text: str) -> None:
    assert state.parse_seed(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", 0),
        (" 42 ", 42),
        ("007", 7),
        (str(2**53 + 1), 2**53 + 1),
        (str(2**63 - 1), 2**63 - 1),
    ],
)
def test_seed_is_parsed_exactly(text: str, expected: int) -> None:
    seed = state.parse_seed(text)
    assert seed == expected
    assert type(seed) is int


@pytest.mark.parametrize(
    "text", ["-1", "+1", "1.0", "1e3", "1_000", "0x10", "abc", "1 2", "١٢"]
)
def test_invalid_seed_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="decimal integer"):
        state.parse_seed(text)


def test_seed_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="below 2\\*\\*63"):
        state.parse_seed(str(2**63))


# --- space ------------------------------------------------------------------


def test_default_bounds_text_is_valid() -> None:
    space = state.parse_space(state.DEFAULT_BOUNDS_TEXT)
    assert space == api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))


def test_space_with_names_and_blank_lines() -> None:
    space = state.parse_space("\n a , -5 , 5 \n\n b, 1e2, 2e2\n")
    assert space.names == ("a", "b")
    assert space.bounds.tolist() == [[-5.0, 5.0], [100.0, 200.0]]


def test_space_without_names() -> None:
    space = state.parse_space("0, 1")
    assert space.names == ("x0",)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least one line"),
        ("  \n ", "at least one line"),
        ("0", "line 1: expected 'lower, upper'"),
        ("0, 1\n0, 1, 2, 3", "line 2: expected 'lower, upper'"),
        ("0, one", "line 1: expected a number, got 'one'"),
        ("a, 0, 1\n0, 1", "on every line or on none"),
        ("1, 0", "lower < upper"),
        ("0, inf", "finite"),
        ("a, 0, 1\na, 0, 1", "unique|duplicate"),
        (", 0, 1", "empty|non-empty"),
    ],
)
def test_invalid_space_is_rejected(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        state.parse_space(text)


# --- method and config ------------------------------------------------------


def test_parse_method_accepts_every_method() -> None:
    for method in api.list_methods():
        assert state.parse_method(method) == method


def test_parse_method_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown method 'halton'"):
        state.parse_method("halton")


@pytest.mark.parametrize("method", api.list_methods())
def test_config_field_defaults_build_default_config(method: Any) -> None:
    fields = state.config_fields(method)
    values = {field.name: field.default for field in fields}
    assert state.build_config(method, values) == api.make_config(method)
    assert state.build_config(method, {}) == api.make_config(method)


def test_config_field_kinds() -> None:
    kinds = {
        method: [(field.name, field.kind) for field in state.config_fields(method)]
        for method in api.list_methods()
    }
    assert kinds == {
        "sobol": [("scramble", "bool")],
        "lhs": [("optimization", "choice"), ("scramble", "bool")],
        "gfp": [("candidate_ratio", "int")],
        "best-candidate": [("candidates_per_point", "int")],
        "maxpro": [
            ("swap_iterations", "int"),
            ("continuous", "bool"),
            ("max_iterations", "int"),
        ],
    }


def test_choice_field_labels_round_trip() -> None:
    field = state.config_fields("lhs")[0]
    assert field.choices == ("random-cd", None)
    assert field.default_label == "random-cd"
    for choice, label in zip(field.choices, field.labels, strict=True):
        assert field.choice_from_label(label) == choice
    with pytest.raises(ValueError, match="unknown choice 'maximin'"):
        field.choice_from_label("maximin")


def test_config_fields_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        state.config_fields("halton")


@pytest.mark.parametrize(
    ("method", "values", "message"),
    [
        ("gfp", {"candidate_ratio": 0}, "candidate_ratio"),
        ("gfp", {"candidate_ratio": True}, "candidate_ratio"),
        ("maxpro", {"continuous": 1}, "continuous"),
        ("sobol", {"candidate_ratio": 3}, "candidate_ratio"),
        ("lhs", {"optimization": "maximin"}, "optimization"),
    ],
)
def test_invalid_config_values_are_rejected(
    method: str, values: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        state.build_config(method, values)


def test_literal_choices_supports_plain_literal_and_rejects_others() -> None:
    from typing import Literal

    assert state._literal_choices(Literal["a", "b"]) == ("a", "b")
    with pytest.raises(RuntimeError, match="unsupported config field type"):
        state._literal_choices(float)


# --- request ----------------------------------------------------------------


def test_build_request_matches_api_sample() -> None:
    request = state.build_request(
        n_samples=5,
        bounds_text="a, -5, 5\nb, 100, 200",
        method="best-candidate",
        config_values={"candidates_per_point": 3},
        seed_text=str(2**63 - 1),
    )
    space = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("a", "b"))
    assert request == state.SampleRequest(
        n_samples=5,
        space=space,
        method="best-candidate",
        config=api.BestCandidateConfig(candidates_per_point=3),
        seed=2**63 - 1,
    )
    expected = api.sample(
        5, space, "best-candidate", config=request.config, seed=2**63 - 1
    )
    assert np.array_equal(request.run().points, expected.points)


def test_build_request_with_blank_seed_has_none() -> None:
    request = state.build_request(
        n_samples=state.DEFAULT_N_SAMPLES,
        bounds_text=state.DEFAULT_BOUNDS_TEXT,
        method="sobol",
        config_values={},
        seed_text="",
    )
    assert request.seed is None
    design = request.run()
    assert 0 <= design.seed < 2**63
    assert design.n_samples == state.DEFAULT_N_SAMPLES


@pytest.mark.parametrize("n_samples", [0, -1, True, 2.0, "3"])
def test_build_request_rejects_invalid_n_samples(n_samples: Any) -> None:
    with pytest.raises(ValueError, match="number of points"):
        state.build_request(
            n_samples=n_samples,
            bounds_text="0, 1",
            method="sobol",
            config_values={},
            seed_text="0",
        )


def test_build_request_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        state.build_request(
            n_samples=2,
            bounds_text="0, 1",
            method="halton",
            config_values={},
            seed_text="0",
        )


# --- display and downloads --------------------------------------------------


def _design() -> api.Design:
    space = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("a", "b"))
    return api.sample(4, space, "lhs", seed=11)


def test_points_table_columns() -> None:
    design = _design()
    table = state.points_table(design)
    assert list(table) == ["a", "b"]
    assert np.array_equal(np.column_stack([table["a"], table["b"]]), design.points)


def test_report_table_lists_every_metric() -> None:
    report = api.evaluate(_design())
    table = state.report_table(report)
    assert table["metric"] == [
        "n_samples",
        "n_dim",
        "centered_discrepancy",
        "min_distance",
        "covering_radius",
        "projection_2d_min_distance",
        "maxpro_criterion",
    ]
    assert table["value"][0] == "4"
    assert table["value"][3] == repr(report.min_distance)


def test_report_table_shows_undefined_metrics_as_none() -> None:
    report = api.evaluate_points([[0.5]], space=api.Space(np.array([[0.0, 1.0]])))
    values = state.report_table(report)["value"]
    assert values[3] == "None"
    assert values[4] == repr(report.covering_radius)
    assert values[5:] == ["None", "None"]


def test_design_json_matches_save_design(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "design.json"
    api.save_design(design, path)
    data = state.design_json(design)
    assert data == path.read_bytes()
    restored = tmp_path / "restored.json"
    restored.write_bytes(data)
    assert api.load_design(restored) == design


def test_points_csv_matches_save_points(tmp_path: Path) -> None:
    design = _design()
    path = tmp_path / "points.csv"
    api.save_points(design.points, path, space=design.space)
    data = state.points_csv(design)
    assert data == path.read_bytes()
    restored = tmp_path / "restored.csv"
    restored.write_bytes(data)
    assert np.array_equal(api.load_points(restored, space=design.space), design.points)
