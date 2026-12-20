"""Typed columns, external representations and continuous compatibility."""

import copy
import json
import pickle
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import optiseed as api
from optiseed.api import (
    Boolean,
    Categorical,
    Continuous,
    Design,
    Discrete,
    Integer,
    Space,
)
from optiseed.gui import (
    augmentation,
    candidates,
    charts,
    comparison,
    selection,
    state,
)

LABELS = ('日,"本"', "true", "  普通 ", " \t普通", "a\rb", "a\nb")
SPACE = Space.from_parameters(
    (
        Continuous("rate", 0, 1),
        Integer("depth", -1, 5),
        Discrete("step", (0.1, 0.2, 1)),
        Categorical("solver", LABELS),
        Boolean("flag"),
    )
)
ROW: dict[str, Any] = dict(rate=0.25, depth=-1, step=0.2, solver=LABELS[0], flag=True)


def _design(space: Space = SPACE) -> Design:
    return Design(
        space.from_records([ROW]),
        space,
        "sobol",
        api.SobolConfig(),
        42,
        {"optiseed": "test", "numpy": "test", "scipy": "test"},
    )


REPLACERS: list[Callable[..., Space]] = [replace]
if sys.version_info >= (3, 13):
    REPLACERS.append(copy.replace)


@pytest.mark.parametrize("replace_space", REPLACERS)
def test_replace_space(replace_space: Callable[..., Space]) -> None:
    names = ("r", "d", "s", "solver2", "enabled")
    renamed = replace_space(SPACE, names=names)
    assert renamed.names == names
    assert renamed.parameters == tuple(
        replace(p, name=name) for p, name in zip(SPACE.parameters, names, strict=True)
    )
    assert api.sample(2, renamed, "sobol", seed=1).space == renamed
    with pytest.raises(ValueError, match="unique"):
        replace_space(SPACE, names=("x",) * SPACE.n_dim)
    assert replace_space(renamed, bounds=SPACE.bounds.copy()) == renamed
    changed = SPACE.bounds.copy()
    changed[0, 1] = 2
    with pytest.raises(ValueError, match=r"Space\.from_parameters"):
        replace_space(SPACE, bounds=changed)
    for space in (
        Space(np.array([[0, 1]])),
        Space.from_parameters([Continuous("x", 0, 1)]),
    ):
        assert replace_space(
            space, bounds=[[2, 3]], names=("y",)
        ) == Space.from_parameters([Continuous("y", 2, 3)])


def test_copy_mixed_space() -> None:
    for space in (
        copy.copy(SPACE),
        copy.deepcopy(SPACE),
        pickle.loads(pickle.dumps(SPACE)),
    ):
        assert space.parameters == SPACE.parameters
        assert space.to_records(_design().points) == [ROW]


@pytest.mark.parametrize("space", [Space(np.array([[0.0, 1.0]])), SPACE])
def test_copied_bounds_stay_read_only(space: Space) -> None:
    for copied in (copy.deepcopy(space), pickle.loads(pickle.dumps(space))):
        assert not copied.bounds.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            copied.bounds[0, 1] = 2.0
        assert copied == space


def test_enum_label_csv(tmp_path: Path) -> None:
    class Solver(str, Enum):  # noqa: UP042 - StrEnum hides the formatting bug.
        B = "b"

    solver = Categorical("solver", ("a", Solver.B))
    assert type(solver.levels[1]) is str
    space = Space.from_parameters([solver])
    path = tmp_path / "points.csv"
    points = space.from_records([{"solver": "b"}])
    api.save_points(points, path, space=space)
    assert path.read_bytes() == b"solver\nb\n"
    np.testing.assert_array_equal(api.load_points(path, space=space), points)


def test_parameters_are_copied_and_compared() -> None:
    labels: Any = ["a", "b"]
    levels: Any = [0, 1, 3]
    params: list[Categorical | Discrete] = [
        Categorical("a", labels),
        Discrete("b", levels),
    ]
    space = Space.from_parameters(params)
    labels.reverse()
    levels[1] = 2
    params.clear()
    assert space.parameters == (Categorical("a", ("a", "b")), Discrete("b", (0, 1, 3)))
    assert hash(space.parameters) == hash(tuple(space.parameters))
    assert space != Space.from_parameters(
        (Categorical("a", labels), space.parameters[1])
    )
    assert space != Space.from_parameters((space.parameters[0], Discrete("b", levels)))
    assert Space.from_parameters([Boolean("a")]) != Space.from_parameters(
        [Integer("a", 0, 1)]
    )
    assert not space.bounds.flags.writeable
    with pytest.raises(FrozenInstanceError):
        space.parameters[0].name = "new"  # type: ignore[misc]
    with pytest.raises(ValueError):
        Space.from_parameters([Boolean("a"), Boolean("a")])
    with pytest.raises(ValueError):
        Space.from_parameters([])


@pytest.mark.parametrize(
    "label",
    [
        "",
        "\ud800",
        "  =1",
        "\t普通",
        "\r普通",
        "a; +1",
        "a\t @x",
        "a\n=1",
        "a\r@x",
        'a; " +1',
        "-2",
        "ok",
        1,
    ],
)
def test_invalid_label(label: Any) -> None:
    with pytest.raises(ValueError, match="solver"):
        Categorical("solver", ("ok", label))


@pytest.mark.parametrize(
    "levels",
    [
        (0,),
        (1, 0),
        (0, 0, 1),
        (0, True, 2),
        (0, np.inf),
        (0, 2**53, 2**53 + 1),
        (-1e16, 0, 1),
        (-1e308, 1e308),
        ("0", 1),
        None,
    ],
)
def test_invalid_levels(levels: Any) -> None:
    with pytest.raises(ValueError, match="step"):
        Discrete("step", levels)


@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        (True, 2),
        (1, 2.0),
        (0, 0),
        (1, 0),
        (0, 2**51),
        (-(2**53), -(2**53) + 1),
        (2**53 - 1, 2**53),
    ],
)
def test_integer_limits(lo: Any, hi: Any) -> None:
    with pytest.raises(ValueError, match="depth"):
        Integer("depth", lo, hi)


def test_large_integer_centers() -> None:
    limit = 2**53 - 1
    m = 2**51
    s = Space.from_parameters(
        (Integer("lo", -limit, -limit + m - 1), Integer("hi", limit - m + 1, limit))
    )
    points = np.array(
        [[-limit + j, limit - m + 1 + j] for j in (0, 1, m // 2, m - 2, m - 1)],
        dtype=float,
    )
    np.testing.assert_array_equal(s.from_unit_cube(s.to_unit_cube(points)), points)
    np.testing.assert_array_equal(s.from_records(s.to_records(points)), points)


def test_bin_boundaries() -> None:
    s = Space.from_parameters(
        (
            Integer("i", -2, 1),
            Discrete("d", (0, 1, 8, 10)),
            Categorical("c", ("a", "b", "c", "d")),
            Boolean("b"),
        )
    )
    u = [0.0, np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0), 1.0]
    points = s.from_unit_cube(np.repeat(np.array(u)[:, None], 4, axis=1))
    assert points.tolist() == [
        [-2, 0, 0, 0],
        [-1, 1, 1, 0],
        [0, 8, 2, 1],
        [0, 8, 2, 1],
        [1, 10, 3, 1],
    ]
    centers = s.to_unit_cube(points)
    assert centers[1].tolist() == [0.375, 0.375, 0.375, 0.25]
    np.testing.assert_array_equal(s.from_unit_cube(centers), points)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("depth", True),
        ("depth", 1.0),
        ("depth", 6),
        ("flag", 1),
        ("flag", "true"),
        ("solver", "unknown"),
        ("solver", 0),
        ("step", True),
        ("step", 0.3),
        ("rate", False),
    ],
)
def test_record_types(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        SPACE.from_records([{**ROW, name: value}])


@pytest.mark.parametrize(
    ("col", "value"),
    [(1, 1.5), (2, np.nextafter(0.2, 1.0)), (3, 1.5), (4, 0.2), (3, 6), (4, -1)],
)
def test_array_validation(col: int, value: float, tmp_path: Path) -> None:
    d = _design()
    points = d.points.copy()
    points[0, col] = value
    for operation in (SPACE.to_records, SPACE.to_unit_cube):
        with pytest.raises(ValueError, match=SPACE.names[col]):
            operation(points)
    with pytest.raises(ValueError):
        replace(d, points=points)
    with pytest.raises(ValueError):
        api.save_points(points, tmp_path / "invalid", space=SPACE)


def test_mixed_round_trip(tmp_path: Path) -> None:
    rows = [
        {**ROW, "solver": label, "flag": i % 2 == 0} for i, label in enumerate(LABELS)
    ]
    design = replace(_design(), points=SPACE.from_records(rows))
    assert not design.points.flags.writeable
    assert design.points.dtype == np.float64
    assert design.points[0].tolist() == [0.25, -1, 0.2, 0, 1]
    assert design.to_records() == rows
    assert list(map(type, design.to_records()[0].values())) == [
        float,
        int,
        float,
        str,
        bool,
    ]
    path = tmp_path / "file"
    api.save_space(SPACE, path)
    data = json.loads(path.read_bytes())
    assert data == {
        "schema_version": 2,
        "parameters": [
            dict(kind="continuous", name="rate", lower=0.0, upper=1.0),
            dict(kind="integer", name="depth", lower=-1, upper=5),
            dict(kind="discrete", name="step", levels=[0.1, 0.2, 1.0]),
            dict(kind="categorical", name="solver", levels=list(LABELS)),
            dict(kind="boolean", name="flag"),
        ],
    }
    assert api.load_space(path) == SPACE
    assert state.space_from_file("space.json", path.read_bytes()) == SPACE
    assert state.parse_bounds_rows(state.space_rows(SPACE)) == SPACE
    api.save_design(design, path)
    saved = json.loads(path.read_bytes())
    assert saved["schema_version"] == 2
    assert saved["space"] == {"parameters": data["parameters"]}
    assert saved["points"] == [list(r.values()) for r in rows]
    assert list(map(type, saved["points"][0])) == [float, int, float, str, bool]
    assert api.load_design(path) == design
    assert state.space_from_file("design.json", path.read_bytes()) == SPACE
    loaded = augmentation.read_points_file("design.json", path.read_bytes(), SPACE)
    assert loaded.tobytes() == design.points.tobytes()
    with pytest.raises(augmentation.SpaceMismatchError, match="parameters"):
        augmentation.read_points_file(
            "design.json", path.read_bytes(), Space(np.array([[0, 1]]))
        )
    api.save_points(design.points, path, space=SPACE)
    assert (
        path.read_bytes()
        .decode()
        .startswith(
            'rate,depth,step,solver,flag\n0.25,-1,0.2,"日,""本""",true\n0.25,-1,0.2,true,false\n'
        )
    )
    assert api.load_points(path, space=SPACE).tobytes() == design.points.tobytes()
    assert state.points_csv(design) == path.read_bytes()
    uploaded = augmentation.read_points_file("points.csv", path.read_bytes(), SPACE)
    assert uploaded.tobytes() == design.points.tobytes()


@pytest.mark.parametrize(
    "row",
    [
        "a,1,1,true,false",
        "0,1.0,1,true,false",
        "0,1,1,true,False",
        "0,1,1,true,0",
        "0,1,1, true,false",
        "0,1,0.3,true,false",
    ],
)
def test_bad_csv(tmp_path: Path, row: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(",".join(SPACE.names) + "\n" + row, encoding="utf8")
    with pytest.raises(ValueError, match="line 2"):
        api.load_points(path, space=SPACE)


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": 2.0},
        {"schema_version": True},
        {"schema_version": 3},
        {"names": []},
        {"parameters": {}},
        {"parameters": []},
        {"parameters": [{"kind": "categorical", "name": "cat", "levels": "ab"}]},
        {
            "parameters": [
                {"kind": "continuous", "name": "rate", "lower": True, "upper": 2}
            ]
        },
        {"parameters": [None]},
        {"parameters": [{"kind": "other"}]},
        {"parameters": [{"kind": "boolean", "name": "a", "levels": []}]},
        {"parameters": [{"kind": "integer", "name": "a", "lower": 0}]},
        {"parameters": [{"kind": "boolean", "name": "a"}] * 2},
    ],
)
def test_bad_space(tmp_path: Path, update: dict[str, Any]) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"schema_version": 2, **_design().to_dict()["space"], **update})
    )
    with pytest.raises(ValueError):
        api.load_space(path)


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": 2.0},
        {"space": {"parameters": [], "schema_version": 2}},
        {"extra": 0},
        {"points": {}},
        {"points": []},
        {"points": ["abcde"]},
        {"points": [[0, 1, 1, "unknown", True]]},
        {"points": [[0, 1, 0.3, "true", True]]},
        {"points": [[0, 1.0, 1, "true", True]]},
        {"points": [[1]]},
        {"points": [[1] * 6]},
        {"points": [[0, True, 1, "true", True]]},
        {"points": [[0, 1, 1, "true", 1]]},
    ],
)
def test_bad_design(update: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Design.from_dict({**_design().to_dict(), **update})


def test_v2_continuous_files_keep_their_version(tmp_path: Path) -> None:
    payload = {
        "parameters": [{"kind": "continuous", "name": "x", "lower": 0, "upper": 1}]
    }
    path = tmp_path / "file"
    path.write_text(json.dumps({"schema_version": 2, **payload}))
    space = api.load_space(path)
    assert state.space_from_file("file", path.read_bytes()) == space
    api.save_space(space, path)
    assert json.loads(path.read_bytes()) == {"schema_version": 2, **payload}
    d = Design.from_dict({**_design().to_dict(), "space": payload, "points": [[0.5]]})
    assert d.space == space and d.to_dict()["schema_version"] == 2


def test_gui_operations_accept_mixed_spaces() -> None:
    d = _design()
    assert state.points_table(d) == {name: [value] for name, value in ROW.items()}
    assert state.parse_bounds_rows(state.space_rows(SPACE)) == SPACE
    assert (
        candidates.constraint_placeholder(SPACE, comment="c")
        == "rate + depth <= 2.5\n# c"
    )
    table = selection.selected_points_table(
        api.Selection(np.array([0]), d.points, SPACE, api.SelectConfig())
    )
    assert table == {"index": [0], **{name: [value] for name, value in ROW.items()}}
    records = charts.point_records(d, [0, 3, 4])
    assert records == [{"d0": 0.25, "d3": LABELS[0], "d4": "true", "role": "design"}]
    request = state.build_request(
        n_samples=2, space=SPACE, method="lhs", config_values={}, seed_text="1"
    )
    assert request.run() == api.sample(2, SPACE, "lhs", seed=1)
    augmented = augmentation.build_augment_request(
        existing=d.points,
        n_new=1,
        space=SPACE,
        method="gfp",
        config_values={},
        seed_text="1",
    ).run()
    assert augmented == api.augment(d.points, 1, SPACE, "gfp", seed=1)
    chosen = selection.build_select_request(
        candidates=d.points, n_samples=1, space=SPACE, criterion="maximin"
    ).run()
    assert np.array_equal(chosen.points, d.points)
    pool = candidates.build_pool_request(
        space=SPACE, constraint_text="flag", n_select=1, ratio=2, seed_text="1"
    ).run()
    assert pool.points[:, 4].all()
    key = comparison.cache_key(1, SPACE, "sobol", api.SobolConfig(), 1)
    assert SPACE.parameters in key


@pytest.mark.parametrize("case", ["normal", "narrow"])
def test_main_bytes(case: str, tmp_path: Path) -> None:
    # Captured on 5d6715c with NumPy 2.5.5 and SciPy 1.18.1. Avoid
    # platform-dependent L-BFGS-B rounding in the ordinary 2D case.
    reference = json.loads(
        Path(__file__).with_name("continuous_main.json").read_bytes()
    )[case]
    bounds = np.array(
        [[1.0, np.nextafter(1.0, 2.0)]]
        if case == "narrow"
        else [[-2.0, 3.0], [0.0, 1.0]]
    )
    original = Space(bounds)
    typed = Space.from_parameters(
        tuple(Continuous(f"x{i}", lo, hi) for i, (lo, hi) in enumerate(bounds))
    )
    assert original == typed
    for space in (original, typed):
        for method in api.list_methods():
            config = (
                api.MaxProConfig(continuous=False)
                if case == "normal" and method == "maxpro"
                else None
            )
            design = api.sample(3, space, method, config=config, seed=1)
            assert design.points.tobytes().hex() == reference[method]
            if method == "sobol":
                path = tmp_path / "out"
                # These JSON files predate version 2 for continuous spaces.
                path.write_bytes(reference["design"].encode())
                assert json.loads(path.read_bytes())["schema_version"] == 1
                loaded = api.load_design(path)
                assert loaded == replace(design, versions=loaded.versions)
                assert loaded.points.tobytes() == design.points.tobytes()
                path.write_bytes(reference["space"].encode())
                assert "schema_version" not in json.loads(path.read_bytes())
                assert api.load_space(path) == space
                api.save_points(design.points, path, space=space)
                assert path.read_bytes() == reference["csv"].encode()
        pool = api.feasible_candidates(
            space, lambda x: np.ones(len(x), bool), 3, seed=1
        )
        assert pool.points.tobytes().hex() == reference["pool"]

        if case == "normal":
            for method in api.list_augment_methods():
                config = (
                    api.MaxProConfig(continuous=False) if method == "maxpro" else None
                )
                augmented = api.augment(
                    [[0.0, 0.0]], 3, space, method, seed=1, config=config
                )
                assert (
                    augmented.points.tobytes().hex() == reference[f"augment-{method}"]
                )
            for criterion in (api.SelectConfig("maximin"), api.SelectConfig("maxpro")):
                selected = api.select(
                    np.array([[0, 0], [0, 1], [2, 0], [2, 1], [1, 0.5]]),
                    3,
                    space=space,
                    config=criterion,
                )
                assert (
                    selected.points.tobytes().hex()
                    == reference[f"select-{criterion.criterion}"]
                )


@pytest.mark.parametrize(
    ("lo", "hi"), [(1, 1), (0, np.inf), (-1e308, 1e308), (0, 10**400)]
)
def test_invalid_continuous(lo: float, hi: float) -> None:
    with pytest.raises(ValueError, match="rate"):
        Continuous("rate", lo, hi)


def test_mixed_exact_bounds() -> None:
    space = Space.from_parameters((Continuous("rate", 0, 2**53), Boolean("flag")))
    with pytest.raises(ValueError, match="rate"):
        space.from_records([{"flag": False, "rate": 2**53 + 1}])
    for value in (np.nextafter(1.0, 2.0), np.nan):
        with pytest.raises(ValueError, match="rate"):
            SPACE.from_records([{**ROW, "rate": value}])
