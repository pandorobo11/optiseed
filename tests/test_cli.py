"""Tests of the ``optiseed`` command line (run in-process through ``main``)."""

import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.cli import main

BOUNDS = [[-5.0, 5.0], [100.0, 200.0], [0.0, 0.001]]
SPACE = api.Space(np.array(BOUNDS))

# CLI --config JSON and the equivalent config object of every method.
EXPLICIT_CONFIGS: dict[str, tuple[str, api.Config]] = {
    "sobol": ('{"scramble": false}', api.SobolConfig(scramble=False)),
    "lhs": (
        '{"optimization": null, "scramble": false}',
        api.LHSConfig(optimization=None, scramble=False),
    ),
    "gfp": ('{"candidate_ratio": 3}', api.GFPConfig(candidate_ratio=3)),
    "best-candidate": (
        '{"candidates_per_point": 4}',
        api.BestCandidateConfig(candidates_per_point=4),
    ),
    "maxpro": (
        '{"swap_iterations": 50, "max_iterations": 20}',
        api.MaxProConfig(swap_iterations=50, max_iterations=20),
    ),
}


def _write_space(tmp_path: Path, data: Any, name: str = "space.json") -> Path:
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data), "utf-8")
    return path


def _error(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    assert main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("optiseed: error: ")
    return captured.err


def _usage_error(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == 2
    return capsys.readouterr().err


# --- sample -----------------------------------------------------------------


@pytest.mark.parametrize("method", api.list_methods())
@pytest.mark.parametrize("seed", [0, 12345, 2**63 - 1])
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_sample_json_matches_api(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    method: Any,
    seed: int,
    explicit: bool,
) -> None:
    out = tmp_path / "design.json"
    argv = ["sample", "--method", method, "--n", "6", "--bounds", json.dumps(BOUNDS)]
    argv += ["--seed", str(seed), "--out", str(out)]
    config: api.Config | None = None
    if explicit:
        config_json, config = EXPLICIT_CONFIGS[method]
        argv += ["--config", config_json]
    assert main(argv) == 0

    expected = api.sample(6, SPACE, method, config=config, seed=seed)
    design = api.load_design(out)
    assert np.array_equal(design.points, expected.points)
    assert design == expected
    assert capsys.readouterr().out == (
        f"wrote 6 points ({method}, n_dim=3, seed={seed}) to {out}\n"
    )


def test_sample_config_json_accepts_maxpro_auto(tmp_path: Path) -> None:
    out = tmp_path / "design.json"
    assert (
        main(
            [
                "sample",
                "--method",
                "maxpro",
                "--n",
                "34",
                "--bounds",
                json.dumps(BOUNDS),
                "--seed",
                "0",
                "--config",
                '{"swap_iterations": null, "continuous": false}',
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert api.load_design(out).config == api.MaxProConfig(
        swap_iterations=1020, continuous=False
    )


@pytest.mark.parametrize("method", api.list_methods())
def test_sample_csv_with_space_file_matches_api(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], method: Any
) -> None:
    names = ["width", "height", "gap"]
    space_path = _write_space(tmp_path, {"bounds": BOUNDS, "names": names})
    out = tmp_path / "points.CSV"
    argv = ["sample", "--method", method, "--n", "5", "--space", str(space_path)]
    assert main([*argv, "--seed", "0", "--out", str(out)]) == 0

    space = api.Space(np.array(BOUNDS), tuple(names))
    expected = api.sample(5, space, method, seed=0)
    assert out.read_text("utf-8").splitlines()[0] == "width,height,gap"
    assert np.array_equal(api.load_points(out, space=space), expected.points)
    assert "seed=0" in capsys.readouterr().out


def test_sample_without_seed_reports_effective_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "design.json"
    assert main(["sample", "--method", "lhs", "--n", "4", "--bounds", "[[0, 1]]",
                 "--out", str(out)]) == 0  # fmt: skip
    design = api.load_design(out)
    assert f"seed={design.seed})" in capsys.readouterr().out
    again = api.sample(4, design.space, "lhs", seed=design.seed)
    assert np.array_equal(again.points, design.points)


def test_space_file_names_are_optional(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space_path = _write_space(tmp_path, {"bounds": [[0, 1], [2, 3]]})
    out = tmp_path / "design.json"
    argv = ["sample", "--method", "sobol", "--n", "2", "--space", str(space_path)]
    assert main([*argv, "--seed", "1", "--out", str(out)]) == 0
    assert api.load_design(out).space.names == ("x0", "x1")


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--bounds", "[[1, 0]]"], "lower < upper"),
        (["--bounds", "[0, 1]"], "shape"),
        (["--bounds", '[["a", 1]]'], "only numbers"),
        (["--bounds", "[[0, 1]"], "invalid JSON in --bounds"),
        (["--bounds", "[[0, 1]]", "--config", "{bad"], "invalid JSON in --config"),
        (["--bounds", "[[0, 1]]", "--config", "[1]"], "JSON object"),
        (
            [
                "--bounds",
                "[[0, 1]]",
                "--config",
                '{"candidate_ratio": 2, "candidate_ratio": 3}',
            ],
            "duplicate key 'candidate_ratio'",
        ),
        (["--bounds", "[[0, 1]]", "--config", '{"ratio": 2}'], "unknown \\['ratio'\\]"),
        (
            ["--bounds", "[[0, 1]]", "--config", '{"candidate_ratio": 0}'],
            "candidate_ratio",
        ),
        (["--bounds", "[[0, 1]]", "--seed", "-1"], "0 <= seed < 2\\*\\*63"),
        (["--bounds", "[[0, 1]]", "--seed", str(2**63)], "0 <= seed < 2\\*\\*63"),
    ],
)
def test_sample_invalid_values_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    out = tmp_path / "design.json"
    argv = ["sample", "--method", "gfp", "--n", "3", "--out", str(out), *extra]
    err = _error(capsys, argv)
    assert re.search(message, err), err
    assert not out.exists()


def test_sample_invalid_n_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["sample", "--method", "lhs", "--n", "0", "--bounds", "[[0, 1]]"]
    err = _error(capsys, [*argv, "--out", str(tmp_path / "d.json")])
    assert "n_samples" in err


@pytest.mark.parametrize("out", ["design.txt", "design", "design.json.gz"])
def test_sample_unknown_output_suffix_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], out: str
) -> None:
    argv = ["sample", "--method", "lhs", "--n", "2", "--bounds", "[[0, 1]]"]
    err = _error(capsys, [*argv, "--out", str(tmp_path / out)])
    assert "expected --out to end with .json or .csv" in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "No such file"),
        ("{", "invalid JSON in '.*space.json'"),
        ('{"bounds": [[0, NaN]]}', "non-finite number NaN"),
        ("[[0, 1]]", "to hold a JSON object, got list"),
        ('{"names": ["a"]}', "to have key 'bounds'"),
        ('{"bounds": [[0, 1]], "extra": 1}', "to have key 'bounds'"),
        ('{"bounds": [[0, 1]], "names": "a"}', "'names' .* to be a list, got str"),
        (
            '{"bounds": [[0, 1]], "names": ["a", "b"]}',
            "invalid space in .*expected 1 names",
        ),
        ('{"bounds": [[0, 1], [0, 1]], "names": ["a", "a"]}', "unique names"),
    ],
)
def test_sample_invalid_space_file_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: str | None,
    message: str,
) -> None:
    space_path = tmp_path / "space.json"
    if content is not None:
        space_path.write_text(content, "utf-8")
    argv = ["sample", "--method", "lhs", "--n", "2", "--space", str(space_path)]
    err = _error(capsys, [*argv, "--out", str(tmp_path / "d.json")])
    assert re.search(message, err), err


def test_sample_unwritable_output_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "missing-directory" / "design.json"
    argv = ["sample", "--method", "lhs", "--n", "2", "--bounds", "[[0, 1]]"]
    assert "No such file" in _error(capsys, [*argv, "--out", str(out)])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["sample", "--method", "nope", "--n", "2", "--bounds", "[[0,1]]",
          "--out", "d.json"], "invalid choice: 'nope'"),
        (["sample", "--method", "lhs", "--n", "two", "--bounds", "[[0,1]]",
          "--out", "d.json"], "invalid int value: 'two'"),
        (["sample", "--method", "lhs", "--n", "2", "--out", "d.json"],
         "one of the arguments --bounds --space is required"),
        (["sample", "--method", "lhs", "--n", "2", "--bounds", "[[0,1]]",
          "--space", "s.json", "--out", "d.json"], "not allowed with argument"),
        (["sample", "--method", "lhs", "--n", "2", "--bounds", "[[0,1]]"],
         "the following arguments are required: --out"),
        (["sample", "--method", "lhs", "--n", "2", "--bounds", "[[0,1]]",
          "--seed", "1.5", "--out", "d.json"], "invalid int value: '1.5'"),
        ([], "the following arguments are required: COMMAND"),
        (["frobnicate"], "invalid choice: 'frobnicate'"),
        (["evaluate"], "the following arguments are required: PATH"),
    ],
)  # fmt: skip
def test_usage_errors_exit_2(
    capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    assert message in _usage_error(capsys, argv)


# --- augment ----------------------------------------------------------------

EXISTING = np.array([[-4.0, 120.0, 0.0002], [3.0, 180.0, 0.0009]])


def _augment_inputs(tmp_path: Path) -> tuple[Path, Path, api.Space]:
    names = ["width", "height", "gap"]
    space_path = _write_space(tmp_path, {"bounds": BOUNDS, "names": names})
    space = api.Space(np.array(BOUNDS), tuple(names))
    existing_path = tmp_path / "existing.csv"
    api.save_points(EXISTING, existing_path, space=space)
    return existing_path, space_path, space


@pytest.mark.parametrize("method", api.list_augment_methods())
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_augment_json_matches_api(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], method: Any, explicit: bool
) -> None:
    existing_path, space_path, space = _augment_inputs(tmp_path)
    out = tmp_path / "design.json"
    argv = ["augment", "--existing", str(existing_path), "--space", str(space_path)]
    argv += ["--method", method, "--n", "4", "--seed", "0", "--out", str(out)]
    config: api.Config | None = None
    if explicit:
        config_json, config = EXPLICIT_CONFIGS[method]
        argv += ["--config", config_json]
    assert main(argv) == 0

    expected = api.augment(EXISTING, 4, space, method, config=config, seed=0)
    design = api.load_design(out)
    assert design == expected
    assert design.n_existing == 2
    assert np.array_equal(design.points[:2], EXISTING)
    assert capsys.readouterr().out == (
        f"wrote 6 points (2 existing + 4 new; {method}, n_dim=3, seed=0) to {out}\n"
    )


def test_augment_csv_writes_all_points(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    existing_path, space_path, space = _augment_inputs(tmp_path)
    out = tmp_path / "all.csv"
    assert main(["augment", "--existing", str(existing_path), "--space",
                 str(space_path), "--method", "best-candidate", "--n", "3",
                 "--out", str(out)]) == 0  # fmt: skip
    seed = int(re.findall(r"seed=(\d+)\)", capsys.readouterr().out)[0])
    expected = api.augment(EXISTING, 3, space, "best-candidate", seed=seed)
    assert out.read_text("utf-8").splitlines()[0] == "width,height,gap"
    assert np.array_equal(api.load_points(out, space=space), expected.points)


@pytest.mark.parametrize(
    ("method", "message"),
    [("sobol", "same space, config and seed"), ("lhs", "Latin hypercube")],
)
def test_augment_rejects_structured_methods(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], method: str, message: str
) -> None:
    existing_path, space_path, _ = _augment_inputs(tmp_path)
    err = _error(capsys, ["augment", "--existing", str(existing_path), "--space",
                          str(space_path), "--method", method, "--n", "2",
                          "--out", str(tmp_path / "d.json")])  # fmt: skip
    assert "cannot augment" in err
    assert message in err


def test_augment_input_errors_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    existing_path, space_path, _ = _augment_inputs(tmp_path)
    base = ["augment", "--space", str(space_path), "--method", "gfp"]
    out = ["--out", str(tmp_path / "d.json")]
    bad_header = tmp_path / "bad.csv"
    bad_header.write_text("a,b,c\n0,150,0\n", "utf-8")
    outside = tmp_path / "outside.csv"
    outside.write_text("width,height,gap\n9,150,0\n", "utf-8")
    assert "header" in _error(
        capsys, [*base, "--existing", str(bad_header), "--n", "2", *out]
    )
    assert "line 2" in _error(
        capsys, [*base, "--existing", str(outside), "--n", "2", *out]
    )
    assert "n_new" in _error(
        capsys, [*base, "--existing", str(existing_path), "--n", "0", *out]
    )
    assert "No such file" in _error(
        capsys, [*base, "--existing", str(tmp_path / "missing.csv"), "--n", "2", *out]
    )
    assert ".json or .csv" in _error(
        capsys,
        [*base, "--existing", str(existing_path), "--n", "2", "--out", "d.txt"],
    )
    assert "candidate_ratio" in _error(
        capsys,
        [*base, "--existing", str(existing_path), "--n", "2",
         "--config", '{"candidate_ratio": 0}', *out],
    )  # fmt: skip
    assert "JSON object" in _error(
        capsys,
        [*base, "--existing", str(existing_path), "--n", "2", "--config", "[]", *out],
    )


def test_augment_requires_existing_and_space(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _usage_error(
        capsys, ["augment", "--method", "gfp", "--n", "2", "--out", "d.json"]
    )
    assert "--existing" in err
    assert "--space" in err


# --- evaluate ---------------------------------------------------------------


def _report_lines(report: api.QualityReport) -> list[str]:
    return [
        f"n_samples: {report.n_samples}",
        f"n_dim: {report.n_dim}",
        f"centered_discrepancy: {report.centered_discrepancy!r}",
        f"min_distance: {report.min_distance!r}",
        f"covering_radius: {report.covering_radius!r}",
        f"projection_2d_min_distance: {report.projection_2d_min_distance!r}",
        f"maxpro_criterion: {report.maxpro_criterion!r}",
    ]


def _parse_report(output: str) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for line in output.splitlines():
        name, text = line.split(": ")
        values[name] = None if text == "None" else float(text)
    return values


@pytest.mark.parametrize("method", api.list_methods())
def test_evaluate_design_matches_api(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], method: Any
) -> None:
    design = api.sample(7, SPACE, method, seed=3)
    path = tmp_path / "design.json"
    api.save_design(design, path)
    assert main(["evaluate", str(path)]) == 0
    output = capsys.readouterr().out
    report = api.evaluate(design)
    assert output.splitlines() == _report_lines(report)
    values = _parse_report(output)
    assert values["centered_discrepancy"] == report.centered_discrepancy
    assert values["min_distance"] == report.min_distance
    assert values["covering_radius"] == report.covering_radius
    assert values["maxpro_criterion"] == report.maxpro_criterion


def test_evaluate_csv_with_space_matches_api(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space = api.Space(np.array(BOUNDS), ("a", "b", "c"))
    design = api.sample(5, space, "best-candidate", seed=0)
    points_path = tmp_path / "points.csv"
    api.save_points(design.points, points_path, space=space)
    space_path = _write_space(tmp_path, {"bounds": BOUNDS, "names": ["a", "b", "c"]})
    assert main(["evaluate", str(points_path), "--space", str(space_path)]) == 0
    expected = api.evaluate_points(design.points, space=space)
    assert capsys.readouterr().out.splitlines() == _report_lines(expected)


def test_evaluate_prints_none_for_undefined_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "design.json"
    api.save_design(
        api.sample(1, api.Space(np.array([[0.0, 1.0]])), "lhs", seed=0), path
    )
    assert main(["evaluate", str(path)]) == 0
    values = _parse_report(capsys.readouterr().out)
    assert values["min_distance"] is None
    assert values["projection_2d_min_distance"] is None
    assert values["maxpro_criterion"] is None


def test_evaluate_errors_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space_path = _write_space(tmp_path, {"bounds": [[0, 1]]})
    design_path = tmp_path / "design.json"
    api.save_design(
        api.sample(2, api.Space(np.array([[0.0, 1.0]])), "lhs", seed=0), design_path
    )
    bad_csv = tmp_path / "points.csv"
    bad_csv.write_text("x0\n0.5\n2.0\n", "utf-8")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"schema_version": 9}', "utf-8")

    cases = [
        (["evaluate", str(tmp_path / "missing.json")], "No such file"),
        (["evaluate", str(tmp_path / "missing.csv"), "--space", str(space_path)],
         "No such file"),
        (["evaluate", str(tmp_path / "points.txt")], "expected a .json or .csv"),
        (["evaluate", str(bad_csv)], "--space is required"),
        (["evaluate", str(design_path), "--space", str(space_path)],
         "--space is only used with CSV input"),
        (["evaluate", str(bad_csv), "--space", str(space_path)], "line 3"),
        (["evaluate", str(bad_json)], "invalid design in"),
    ]  # fmt: skip
    for argv, message in cases:
        assert message in _error(capsys, argv)


# --- methods ----------------------------------------------------------------


def test_methods_lists_api_methods(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["methods"]) == 0
    assert capsys.readouterr().out.splitlines() == api.list_methods()


def test_main_defaults_to_sys_argv(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["optiseed", "methods"])
    assert main() == 0
    assert capsys.readouterr().out.splitlines() == api.list_methods()


def test_help_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["sample", "--help"])
    assert info.value.code == 0
    assert "--bounds JSON" in capsys.readouterr().out


def test_sample_summary_escapes_path_unencodable_on_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252"))
    out = tmp_path / "\u70b9.csv"
    argv = ["sample", "--method", "sobol", "--n", "2", "--bounds", "[[0, 1]]"]
    assert main([*argv, "--seed", "3", "--out", str(out)]) == 0
    sys.stdout.flush()
    summary = buffer.getvalue().decode("cp1252")
    assert "seed=3)" in summary
    assert "\\u70b9.csv" in summary
    assert out.is_file()


def test_space_file_rejects_duplicate_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space = _write_space(tmp_path, '{"bounds": [[0, 1]], "bounds": [[0, 2]]}')
    argv = ["sample", "--method", "sobol", "--n", "2", "--space", str(space)]
    err = _error(capsys, [*argv, "--out", str(tmp_path / "d.json")])
    assert "duplicate key 'bounds'" in err


# --- select -----------------------------------------------------------------


def _select_inputs(tmp_path: Path) -> tuple[Path, Path, Path, api.Space]:
    space = api.Space(np.array([[0.0, 4.0], [10.0, 20.0]]), ("a", "b"))
    space_path = tmp_path / "space.json"
    api.save_space(space, space_path)
    grid = np.array([[x, y] for x in (0.0, 2.0, 4.0) for y in (10.0, 15.0, 20.0)])
    candidates = tmp_path / "candidates.csv"
    api.save_points(grid, candidates, space=space)
    existing = tmp_path / "existing.csv"
    api.save_points([[0.0, 10.0]], existing, space=space)
    return space_path, candidates, existing, space


@pytest.mark.parametrize("criterion", ["maximin", "maxpro"])
def test_select_round_trip_matches_api(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], criterion: str
) -> None:
    space_path, candidates, existing, space = _select_inputs(tmp_path)
    out = tmp_path / "selected.csv"
    indices_out = tmp_path / "indices.csv"
    argv = [
        "select",
        str(candidates),
        "--space",
        str(space_path),
        "--n",
        "3",
        "--existing",
        str(existing),
        "--criterion",
        criterion,
        "--out",
        str(out),
        "--indices-out",
        str(indices_out),
    ]
    assert main(argv) == 0
    expected = api.select(
        api.load_points(candidates, space=space),
        3,
        space=space,
        existing=api.load_points(existing, space=space),
        config=api.SelectConfig(criterion=criterion),  # type: ignore[arg-type]
    )
    np.testing.assert_array_equal(api.load_points(out, space=space), expected.points)
    lines = indices_out.read_text(encoding="utf-8").splitlines()
    assert lines == ["index", *map(str, expected.indices.tolist())]
    assert capsys.readouterr().out == (
        f"selected 3 of 9 candidates (1 existing; {criterion}, n_dim=2) to {out}\n"
    )


def test_select_defaults_to_maximin_without_existing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space_path, candidates, _, space = _select_inputs(tmp_path)
    out = tmp_path / "selected.csv"
    argv = ["select", str(candidates), "--space", str(space_path), "--n", "2"]
    assert main([*argv, "--out", str(out)]) == 0
    assert api.load_points(out, space=space).tolist() == [[2.0, 15.0], [0.0, 10.0]]
    assert "(0 existing; maximin, n_dim=2)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--n", "10", "--out", "o.csv"], r"expected n_samples <= 9"),
        (["--n", "2", "--out", "o.json"], r"expected --out to end with .csv"),
        (
            ["--n", "2", "--out", "o.csv", "--indices-out", "i.txt"],
            r"expected --indices-out to end with .csv",
        ),
        (["--n", "2", "--out", "o.csv", "--existing", "missing.csv"], r"missing"),
    ],
)
def test_select_errors_exit_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    space_path, candidates, _, _ = _select_inputs(tmp_path)
    extra = [
        str(tmp_path / item) if item.endswith((".csv", ".json", ".txt")) else item
        for item in extra
    ]
    err = _error(
        capsys, ["select", str(candidates), "--space", str(space_path), *extra]
    )
    assert re.search(message, err)
    assert not (tmp_path / "o.csv").exists()


def _alias_same(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "result.csv", tmp_path / "result.csv"


def _alias_relative(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "sub").mkdir()
    return tmp_path / "result.csv", tmp_path / "sub" / ".." / "result.csv"


def _alias_symlink(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "result.csv"
    target.write_text("keep\n", encoding="utf-8")
    link = tmp_path / "link.csv"
    try:
        link.symlink_to(target)
    except OSError:  # pragma: no cover - symlinks need privileges on Windows
        pytest.skip("symbolic links are not available")
    return target, link


def _alias_hardlink(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "result.csv"
    target.write_text("keep\n", encoding="utf-8")
    link = tmp_path / "hard.csv"
    try:
        link.hardlink_to(target)
    except OSError:  # pragma: no cover - file systems without hard links
        pytest.skip("hard links are not available")
    return target, link


@pytest.mark.parametrize(
    "aliases", [_alias_same, _alias_relative, _alias_symlink, _alias_hardlink]
)
def test_select_rejects_aliased_outputs_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], aliases: Any
) -> None:
    space_path, candidates, _, _ = _select_inputs(tmp_path)
    out, indices_out = aliases(tmp_path)
    before = out.read_text(encoding="utf-8") if out.exists() else None
    argv = ["select", str(candidates), "--space", str(space_path), "--n", "2"]
    err = _error(capsys, [*argv, "--out", str(out), "--indices-out", str(indices_out)])
    assert "expected --out and --indices-out to be different files" in err
    if before is None:
        assert not out.exists()
    else:
        assert out.read_text(encoding="utf-8") == before


def test_select_accepts_distinct_existing_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space_path, candidates, _, space = _select_inputs(tmp_path)
    out = tmp_path / "selected.csv"
    indices_out = tmp_path / "indices.csv"
    out.write_text("old\n", encoding="utf-8")
    indices_out.write_text("old\n", encoding="utf-8")
    argv = ["select", str(candidates), "--space", str(space_path), "--n", "2"]
    assert main([*argv, "--out", str(out), "--indices-out", str(indices_out)]) == 0
    assert api.load_points(out, space=space).shape == (2, 2)
    assert indices_out.read_text(encoding="utf-8").splitlines()[0] == "index"
    capsys.readouterr()


def test_select_requires_space_n_and_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    err = _usage_error(capsys, ["select", "c.csv", "--n", "2", "--out", "o.csv"])
    assert "--space" in err
    err = _usage_error(
        capsys,
        [
            "select",
            "c.csv",
            "--space",
            "s.json",
            "--n",
            "2",
            "--out",
            "o.csv",
            "--criterion",
            "gfp",
        ],
    )
    assert "invalid choice" in err
