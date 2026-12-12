"""Tests of the method comparison logic in :mod:`optiseed.gui.comparison`."""

import csv
import dataclasses
import doctest
import io
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import comparison, state

SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))


def _request(
    methods: tuple[str, ...] = ("sobol", "lhs", "gfp"),
    *,
    seed_text: str = "11",
    n_samples: int = 6,
    config_values: dict[str, dict[str, object]] | None = None,
) -> comparison.ComparisonRequest:
    return comparison.build_comparison(
        n_samples=n_samples,
        space=SPACE,
        methods=methods,
        config_values=config_values or {},
        seed_text=seed_text,
    )


def _report(**values: Any) -> api.QualityReport:
    base = api.QualityReport(4, 2, 0.1, 0.2, 0.3, 0.2, 5.0)
    return dataclasses.replace(base, **values)


def _clock(step: float = 0.5) -> Any:
    ticks = iter(np.arange(1000) * step)
    return lambda: float(next(ticks))


def test_module_doctests_pass() -> None:
    result = doctest.testmod(comparison)
    assert result.attempted > 0
    assert result.failed == 0


def test_every_metric_has_a_direction_in_report_order() -> None:
    fields = [field.name for field in dataclasses.fields(api.QualityReport)]
    assert comparison.metric_names() == tuple(fields[2:])
    assert tuple(comparison.METRIC_DIRECTIONS) == comparison.metric_names()


def test_metric_directions() -> None:
    assert comparison.METRIC_DIRECTIONS == {
        "centered_discrepancy": "lower",
        "min_distance": "higher",
        "covering_radius": "lower",
        "projection_2d_min_distance": "higher",
        "maxpro_criterion": "lower",
    }
    assert comparison.metric_header("maxpro_criterion") == "maxpro_criterion ↓"
    assert comparison.metric_header("projection_2d_min_distance") == (
        "projection_2d_min_distance ↑"
    )
    with pytest.raises(ValueError, match="got 'n_dim'"):
        comparison.metric_header("n_dim")


@pytest.mark.parametrize(
    ("values", "direction", "expected"),
    [
        ([0.3, 0.1, 0.2], "lower", {1}),
        ([0.3, 0.1, 0.2], "higher", {0}),
        ([0.1, 0.1, 0.2], "lower", {0, 1}),
        ([0.1, 0.1 * (1 + 1e-14), 0.2], "lower", {0, 1}),
        ([0.1, 0.1 * (1 + 1e-9), 0.2], "lower", {0}),
        ([None, 0.5, 0.4], "higher", {1}),
        ([None, None, 0.4], "higher", set()),
        ([0.4], "lower", set()),
        ([], "lower", set()),
        ([math.nan, 0.5, 0.6], "lower", {1}),
        ([math.inf, 5.0, 7.0], "lower", {1}),
        ([math.inf, math.inf], "lower", {0, 1}),
        ([0.0, 0.0, 1.0], "lower", {0, 1}),
    ],
)
def test_best_indices(
    values: list[float | None], direction: Any, expected: set[int]
) -> None:
    assert comparison.best_indices(values, direction) == expected


def test_best_indices_rejects_unknown_direction() -> None:
    with pytest.raises(ValueError, match="'lower' or 'higher'"):
        comparison.best_indices([1.0, 2.0], "best")  # type: ignore[arg-type]


def test_build_comparison_validates_every_method() -> None:
    request = _request(
        ("maxpro", "lhs"),
        config_values={"maxpro": {"swap_iterations": 7}, "unused": {"x": 1}},
    )
    assert request.methods == ("maxpro", "lhs")
    assert request.configs == (
        ("maxpro", api.MaxProConfig(swap_iterations=7)),
        ("lhs", api.LHSConfig()),
    )
    assert request.seed == 11
    assert _request(seed_text=" ").seed is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"methods": ()}, "at least one method"),
        ({"methods": ("lhs", "sobol", "lhs")}, r"repeated \['lhs'\]"),
        ({"methods": ("halton",)}, "halton"),
        ({"seed_text": "-1"}, "decimal integer"),
        ({"n_samples": 0}, ">= 1"),
        ({"config_values": {"gfp": {"candidate_ratio": 0}}}, "candidate_ratio"),
    ],
)
def test_build_comparison_rejects_invalid_input(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _request(**kwargs)


def test_cache_key_covers_every_input() -> None:
    key = comparison.cache_key(4, SPACE, "lhs", api.LHSConfig(), 1)
    same = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0]]), ("width", "height"))
    assert key == comparison.cache_key(4, same, "lhs", api.LHSConfig(), 1)
    assert hash(key) == hash(comparison.cache_key(4, same, "lhs", api.LHSConfig(), 1))
    different = [
        comparison.cache_key(5, SPACE, "lhs", api.LHSConfig(), 1),
        comparison.cache_key(
            4,
            api.Space(np.array([[-5.0, 5.0], [100.0, 201.0]]), SPACE.names),
            "lhs",
            api.LHSConfig(),
            1,
        ),
        comparison.cache_key(
            4, api.Space(SPACE.bounds, ("w", "height")), "lhs", api.LHSConfig(), 1
        ),
        comparison.cache_key(4, SPACE, "sobol", api.SobolConfig(), 1),
        comparison.cache_key(4, SPACE, "lhs", api.LHSConfig(scramble=False), 1),
        comparison.cache_key(4, SPACE, "lhs", api.LHSConfig(), 2),
    ]
    assert len({key, *different}) == len(different) + 1


def test_run_comparison_with_seed_matches_api() -> None:
    request = _request(config_values={"gfp": {"candidate_ratio": 3}})
    calls: list[tuple[int, str]] = []
    result = comparison.run_comparison(
        request, {}, on_method=lambda i, m: calls.append((i, m)), clock=_clock()
    )
    assert calls == [(0, "sobol"), (1, "lhs"), (2, "gfp")]
    assert result.seed == 11
    assert result.seed_drawn is False
    for method_result, (method, config) in zip(
        result.results, request.configs, strict=True
    ):
        expected = api.sample(6, SPACE, method, config=config, seed=11)
        assert method_result.method == method
        assert np.array_equal(method_result.design.points, expected.points)
        assert method_result.design == expected
        assert method_result.report == api.evaluate(expected)
        assert method_result.seconds == 0.5


def test_blank_seed_draws_one_seed_for_every_method() -> None:
    result = comparison.run_comparison(_request(seed_text=""), {})
    assert result.seed_drawn is True
    assert {r.design.seed for r in result.results} == {result.seed}
    for method_result in result.results:
        again = api.sample(
            6,
            SPACE,
            method_result.method,
            config=method_result.design.config,
            seed=result.seed,
        )
        assert method_result.design == again


def test_cache_reuses_results_and_keeps_their_time() -> None:
    cache: dict[comparison.CacheKey, comparison.MethodResult] = {}
    first = comparison.run_comparison(_request(), cache, clock=_clock(0.25))
    assert len(cache) == 3

    def fail() -> float:
        raise AssertionError("a cached result must not be sampled again")

    again = comparison.run_comparison(_request(), cache, clock=fail)
    assert again == first
    assert len(cache) == 3

    # Changing any input (here the number of points) samples again.
    changed = comparison.run_comparison(_request(n_samples=7), cache, clock=_clock())
    assert len(cache) == 6
    assert [r.design.n_samples for r in changed.results] == [7, 7, 7]


def test_cache_is_trimmed_to_most_recently_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comparison, "MAX_CACHE_ENTRIES", 4)
    cache: dict[comparison.CacheKey, comparison.MethodResult] = {}
    comparison.run_comparison(_request(("sobol", "lhs")), cache)
    comparison.run_comparison(_request(("gfp", "best-candidate")), cache)
    # Using sobol again makes it the most recent; lhs is the oldest.
    comparison.run_comparison(_request(("sobol", "maxpro")), cache)
    assert len(cache) == 4
    assert [key[3] for key in cache] == ["gfp", "best-candidate", "sobol", "maxpro"]


def test_cache_stays_within_limit_when_a_comparison_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comparison, "MAX_CACHE_ENTRIES", 2)
    cache: dict[comparison.CacheKey, comparison.MethodResult] = {}
    comparison.run_comparison(_request(("sobol", "lhs")), cache)
    real_sample = api.sample

    def failing_sample(n: int, space: api.Space, method: str, **kw: object) -> object:
        if method == "gfp":
            raise ValueError("injected failure")
        return real_sample(n, space, method, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(api, "sample", failing_sample)
    for seed in (11, 12, 13):
        request = comparison.ComparisonRequest(
            4,
            SPACE,
            (
                ("best-candidate", api.BestCandidateConfig()),
                ("maxpro", api.MaxProConfig(swap_iterations=5, max_iterations=2)),
                ("gfp", api.GFPConfig()),
            ),
            seed,
        )
        with pytest.raises(ValueError, match="injected failure"):
            comparison.run_comparison(request, cache)
        assert len(cache) <= 2


def test_run_comparison_rejects_empty_request() -> None:
    request = comparison.ComparisonRequest(4, SPACE, (), 0)
    with pytest.raises(ValueError, match="at least one method"):
        comparison.run_comparison(request, {})


def test_metrics_table_marks_best_values_and_keeps_none() -> None:
    designs = [api.sample(4, SPACE, m, seed=0) for m in ("sobol", "lhs", "gfp")]
    results = (
        comparison.MethodResult(designs[0], _report(min_distance=None), 0.001),
        comparison.MethodResult(
            designs[1],
            _report(centered_discrepancy=0.05, maxpro_criterion=math.inf),
            12.345,
        ),
        comparison.MethodResult(
            designs[2],
            _report(min_distance=0.1, projection_2d_min_distance=None),
            1.0,
        ),
    )
    table = comparison.metrics_table(comparison.Comparison(0, False, results))
    assert list(table) == [
        "method",
        "centered_discrepancy ↓",
        "min_distance ↑",
        "covering_radius ↓",
        "projection_2d_min_distance ↑",
        "maxpro_criterion ↓",
        "time [s]",
    ]
    assert table["method"] == ["sobol", "lhs", "gfp"]
    assert table["centered_discrepancy ↓"] == ["0.1", "0.05 ★", "0.1"]
    assert table["min_distance ↑"] == ["None", "0.2 ★", "0.1"]
    assert table["covering_radius ↓"] == ["0.3 ★", "0.3 ★", "0.3 ★"]
    assert table["projection_2d_min_distance ↑"] == ["0.2 ★", "0.2 ★", "None"]
    assert table["maxpro_criterion ↓"] == ["5 ★", "inf", "5 ★"]
    assert table["time [s]"] == ["0.001", "12.3", "1"]


def test_metrics_table_of_one_method_marks_nothing() -> None:
    result = comparison.run_comparison(_request(("lhs",)), {})
    table = comparison.metrics_table(result)
    assert not any(
        comparison.BEST_MARK in value for column in table.values() for value in column
    )


def test_is_current_compares_requests_by_value() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 2.0]]))

    def request(**changes: Any) -> comparison.ComparisonRequest:
        values: dict[str, Any] = {
            "n_samples": 4,
            "space": api.Space(np.array([[0.0, 1.0], [0.0, 2.0]])),
            "methods": ["sobol", "lhs"],
            "config_values": {},
            "seed_text": "5",
        }
        values.update(changes)
        return comparison.build_comparison(**values)

    stored = request()
    assert comparison.is_current(stored, request())
    assert comparison.is_current(stored, request(seed_text=" 5 "))
    assert not comparison.is_current(stored, request(n_samples=5))
    assert not comparison.is_current(
        stored, request(space=api.Space(np.array([[0.0, 1.0]])))
    )
    assert not comparison.is_current(
        stored, request(space=api.Space(space.bounds, ("a", "b")))
    )
    assert not comparison.is_current(stored, request(methods=["lhs", "sobol"]))
    assert not comparison.is_current(
        stored, request(config_values={"sobol": {"scramble": False}})
    )
    assert not comparison.is_current(stored, request(seed_text=""))
    assert not comparison.is_current(stored, None)
    assert not comparison.is_current(None, stored)
    blank = request(seed_text="")
    assert comparison.is_current(blank, request(seed_text="  "))


def _comparison_with_reports(*reports: api.QualityReport) -> comparison.Comparison:
    design = api.sample(4, SPACE, "sobol", seed=3)
    other = api.sample(4, SPACE, "lhs", seed=3)
    designs = (design, other)
    return comparison.Comparison(
        3,
        False,
        tuple(
            comparison.MethodResult(designs[index], report, 0.1 * (index + 1))
            for index, report in enumerate(reports)
        ),
    )


def test_metrics_csv_writes_raw_values_and_empty_cells() -> None:
    result = _comparison_with_reports(
        _report(centered_discrepancy=1 / 3, projection_2d_min_distance=None),
        _report(min_distance=0.1 + 0.2),
    )
    rows = list(csv.reader(io.StringIO(comparison.metrics_csv(result).decode())))
    assert rows[0] == [
        "method",
        "n_samples",
        "seed",
        *comparison.metric_names(),
        "time_s",
    ]
    assert [row[0] for row in rows[1:]] == ["sobol", "lhs"]
    assert [row[1:3] for row in rows[1:]] == [["4", "3"], ["4", "3"]]
    first = dict(zip(rows[0], rows[1], strict=True))
    second = dict(zip(rows[0], rows[2], strict=True))
    # Round-trippable floats, not the six-digit display strings.
    assert float(first["centered_discrepancy"]) == 1 / 3
    assert float(second["min_distance"]) == 0.1 + 0.2
    assert float(second["time_s"]) == 0.2
    assert first["projection_2d_min_distance"] == ""
    assert second["projection_2d_min_distance"] == "0.2"
    # No arrows or best marks anywhere.
    text = comparison.metrics_csv(result).decode()
    assert comparison.BEST_MARK not in text
    assert not set(comparison.DIRECTION_ARROWS.values()) & set(text)
    assert text.endswith("\n") and "\r" not in text


def test_metrics_csv_of_run_comparison_matches_reports() -> None:
    result = comparison.run_comparison(_request(), {})
    rows = list(csv.DictReader(io.StringIO(comparison.metrics_csv(result).decode())))
    assert len(rows) == len(result.results)
    for row, method_result in zip(rows, result.results, strict=True):
        assert row["method"] == method_result.method
        assert int(row["seed"]) == result.seed == 11
        assert int(row["n_samples"]) == 6
        for metric in comparison.metric_names():
            value = getattr(method_result.report, metric)
            if value is None:
                assert row[metric] == ""
            else:
                assert float(row[metric]) == value


def test_comparison_zip_holds_every_file_and_is_deterministic(
    tmp_path: Path,
) -> None:
    result = comparison.run_comparison(_request(), {})
    data = comparison.comparison_zip(result)
    assert comparison.comparison_zip(result) == data
    archive = zipfile.ZipFile(io.BytesIO(data))
    assert archive.testzip() is None
    assert archive.namelist() == [
        "metrics.csv",
        "design-sobol.json",
        "points-sobol.csv",
        "design-lhs.json",
        "points-lhs.csv",
        "design-gfp.json",
        "points-gfp.csv",
    ]
    assert {info.date_time for info in archive.infolist()} == {comparison.ZIP_TIMESTAMP}
    assert {info.create_system for info in archive.infolist()} == {
        comparison.ZIP_CREATE_SYSTEM_UNIX
    }
    assert archive.read("metrics.csv") == comparison.metrics_csv(result)
    for method_result in result.results:
        design = method_result.design
        method = design.method
        assert archive.read(f"design-{method}.json") == state.design_json(design)
        assert archive.read(f"points-{method}.csv") == state.points_csv(design)
        # The points CSV round-trips through the library reader.
        path = tmp_path / f"points-{method}.csv"
        path.write_bytes(archive.read(f"points-{method}.csv"))
        assert np.array_equal(api.load_points(path, space=SPACE), design.points)
        json_path = tmp_path / f"design-{method}.json"
        json_path.write_bytes(archive.read(f"design-{method}.json"))
        assert api.load_design(json_path) == design


def test_zip_archive_does_not_depend_on_the_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = comparison.run_comparison(_request(), {})
    files = comparison.comparison_files(result)
    data = comparison.zip_archive(files)
    assert data == comparison.comparison_zip(result)
    # zipfile records the current platform unless told otherwise.
    monkeypatch.setattr(sys, "platform", "win32")
    assert comparison.zip_archive(files) == data
