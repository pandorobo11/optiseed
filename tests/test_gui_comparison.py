"""Tests of the method comparison logic in :mod:`optiseed.gui.comparison`."""

import csv
import dataclasses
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


def test_every_metric_has_a_direction_in_report_order() -> None:
    fields = [field.name for field in dataclasses.fields(api.QualityReport)]
    # The region descriptors close the report and are not metrics.
    assert fields[-2:] == list(state.REGION_FIELDS)
    assert comparison.metric_names() == tuple(fields[2:-2])
    assert tuple(comparison.METRIC_DIRECTIONS) == comparison.metric_names()


def test_metric_directions() -> None:
    assert comparison.METRIC_DIRECTIONS == {
        "centered_discrepancy": "lower",
        "min_distance": "higher",
        "covering_radius": "lower",
        "projection_2d_min_distance": "higher",
        "maxpro_criterion": "lower",
        "numeric_min_distance": "higher",
    }
    assert comparison.metric_header("maxpro_criterion") == "maxpro_criterion ↓"
    assert comparison.metric_header("numeric_min_distance") == (
        "numeric_min_distance ↑"
    )
    for field in state.REGION_FIELDS:
        with pytest.raises(ValueError, match=f"got '{field}'"):
            comparison.metric_header(field)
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
    assert [key[2] for key in cache] == ["gfp", "best-candidate", "sobol", "maxpro"]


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


def test_continuous_comparison_hides_numeric_min_distance() -> None:
    result = _comparison_with_reports(_report(), _report(min_distance=0.4))
    assert comparison.hidden_metrics(result) == ("numeric_min_distance",)
    table = comparison.metrics_table(result, comparison.assess(result))
    assert not any(header.startswith("numeric_min_distance") for header in table)
    for focus in comparison.FOCUS_METRICS:
        assessment = comparison.assess(result, focus)
        assert "numeric_min_distance" not in assessment.metrics
        assert "numeric_min_distance" not in assessment.excluded
    # The CSV columns do not depend on the space: the hidden metric is empty.
    rows = list(csv.reader(io.StringIO(comparison.metrics_csv(result).decode())))
    column = rows[0].index("numeric_min_distance")
    assert [row[column] for row in rows[1:]] == ["", ""]


def test_region_descriptors_are_never_compared() -> None:
    region = {"n_infeasible": 2, "region_fraction": 0.5}
    result = _comparison_with_reports(_report(**region), _report(**region))
    assert not set(state.REGION_FIELDS) & set(comparison.metric_names())
    for focus, metrics in comparison.FOCUS_METRICS.items():
        assert not set(state.REGION_FIELDS) & set(metrics), focus
    table = comparison.metrics_table(result, comparison.assess(result))
    assert not any(
        header.startswith(field) for header in table for field in state.REGION_FIELDS
    )
    for data in (
        comparison.metrics_csv(result),
        comparison.summary_csv(result),
    ):
        header = data.decode().splitlines()[0]
        assert "n_infeasible" not in header
        assert "region_fraction" not in header
    assert set(comparison.summarize(result)[0].means) == set(comparison.metric_names())


def test_metrics_csv_writes_raw_values_and_empty_cells() -> None:
    result = _comparison_with_reports(
        _report(centered_discrepancy=1 / 3, projection_2d_min_distance=None),
        _report(min_distance=0.1 + 0.2),
    )
    rows = list(csv.reader(io.StringIO(comparison.metrics_csv(result).decode())))
    assert rows[0] == [
        "method",
        "repeat",
        "n_samples",
        "seed",
        *comparison.metric_names(),
        "time_s",
    ]
    assert [row[0] for row in rows[1:]] == ["sobol", "lhs"]
    assert [row[1:4] for row in rows[1:]] == [["1", "4", "3"], ["1", "4", "3"]]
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
        "summary.csv",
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
    assert archive.read("summary.csv") == comparison.summary_csv(result)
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


def test_build_comparison_validates_repeats() -> None:
    request = comparison.build_comparison(
        n_samples=4,
        space=SPACE,
        methods=["sobol"],
        config_values={},
        seed_text="1",
        repeats=10,
    )
    assert request.repeats == 10
    assert _request().repeats == 1
    for repeats in (0, 11, True, 2.0):
        with pytest.raises(ValueError, match="repeats to be an integer from 1 to 10"):
            comparison.build_comparison(
                n_samples=4,
                space=SPACE,
                methods=["sobol"],
                config_values={},
                seed_text="1",
                repeats=repeats,  # type: ignore[arg-type]
            )
    bad = dataclasses.replace(request, repeats=0)
    with pytest.raises(ValueError, match="got 0"):
        comparison.run_comparison(bad, {})


@pytest.mark.parametrize("seed", [0, 1, 11, 2**63 - 1])
def test_repeat_seeds_are_deterministic_and_valid(seed: int) -> None:
    seeds = comparison.repeat_seeds(seed, comparison.MAX_REPEATS)
    assert len(seeds) == comparison.MAX_REPEATS
    assert seeds[0] == seed
    assert seeds == comparison.repeat_seeds(seed, comparison.MAX_REPEATS)
    assert all(isinstance(value, int) and 0 <= value < 2**63 for value in seeds)
    assert len(set(seeds)) == len(seeds)
    # Adding repeats keeps the earlier seeds.
    for repeats in range(1, comparison.MAX_REPEATS):
        assert comparison.repeat_seeds(seed, repeats) == seeds[:repeats]
    # The documented rule.
    words = np.random.SeedSequence(seed).generate_state(
        comparison.MAX_REPEATS - 1, dtype=np.uint64
    )
    assert seeds[1:] == tuple(int(word) >> 1 for word in words)


@pytest.mark.parametrize("seed", [-1, 2**63, True, 1.0])
def test_repeat_seeds_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises(ValueError, match="seed 0 <= seed < 2"):
        comparison.repeat_seeds(seed, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="repeats"):
        comparison.repeat_seeds(1, 0)


def test_repeated_comparison_uses_one_seed_per_repeat() -> None:
    request = dataclasses.replace(_request(("sobol", "lhs")), repeats=3)
    steps: list[tuple[int, str]] = []
    result = comparison.run_comparison(
        request, {}, on_method=lambda step, method: steps.append((step, method))
    )
    assert steps == [(i, m) for i, m in enumerate(["sobol", "lhs"] * 3)]
    assert result.n_repeats == 3 and len(result.runs) == 3
    seeds = comparison.repeat_seeds(11, 3)
    assert result.seeds == seeds and result.seed == 11
    single = comparison.run_comparison(_request(("sobol", "lhs")), {})
    # Repeat 1 is unchanged.
    assert [r.design for r in result.results] == [r.design for r in single.results]
    for run, seed in zip(result.runs, seeds, strict=True):
        assert [r.method for r in run] == ["sobol", "lhs"]
        for method_result in run:
            expected = api.sample(6, SPACE, method_result.method, seed=seed)
            assert method_result.design == expected
            assert method_result.report == api.evaluate(expected)


def test_repeated_blank_seed_derives_from_drawn_seed() -> None:
    request = dataclasses.replace(_request(("lhs", "gfp"), seed_text=""), repeats=2)
    result = comparison.run_comparison(request, {})
    assert result.seed_drawn
    assert result.seeds == comparison.repeat_seeds(result.seed, 2)
    assert {r.design.seed for r in result.repeat_results[0]} == {result.seeds[1]}


def test_repeats_reuse_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: dict[comparison.CacheKey, comparison.MethodResult] = {}
    request = _request(("sobol", "lhs"))
    first = comparison.run_comparison(dataclasses.replace(request, repeats=2), cache)
    assert len(cache) == 4

    def no_sampling(*args: object, **kwargs: object) -> api.Design:
        raise AssertionError("cached repeats must not be sampled again")

    monkeypatch.setattr(api, "sample", no_sampling)
    assert comparison.run_comparison(request, cache).results == first.results
    again = comparison.run_comparison(dataclasses.replace(request, repeats=2), cache)
    assert again == first


def test_cache_holds_every_method_with_every_repeat() -> None:
    n_methods = len(api.list_methods())
    assert comparison.MAX_CACHE_ENTRIES >= n_methods * comparison.MAX_REPEATS
    cache: dict[comparison.CacheKey, comparison.MethodResult] = {}
    request = dataclasses.replace(
        _request(tuple(api.list_methods()), n_samples=3), repeats=10
    )
    comparison.run_comparison(request, cache)
    assert len(cache) == n_methods * 10


def _repeated(
    *runs: tuple[api.QualityReport, ...], seconds: float = 0.5
) -> comparison.Comparison:
    designs = [api.sample(4, SPACE, method, seed=3) for method in ("sobol", "lhs")]
    results = tuple(
        tuple(
            comparison.MethodResult(designs[index], report, seconds * (repeat + 1))
            for index, report in enumerate(run)
        )
        for repeat, run in enumerate(runs)
    )
    return comparison.Comparison(3, False, results[0], results[1:])


def test_summarize_means_sample_sd_and_none_handling() -> None:
    result = _repeated(
        (_report(min_distance=0.1, maxpro_criterion=None), _report(min_distance=None)),
        (_report(min_distance=0.2, maxpro_criterion=4.0), _report(min_distance=None)),
        (_report(min_distance=0.6, maxpro_criterion=6.0), _report(min_distance=None)),
    )
    sobol, lhs = comparison.summarize(result)
    assert sobol.method == "sobol" and lhs.method == "lhs"
    assert sobol.means["min_distance"] == pytest.approx(0.3)
    assert sobol.sds["min_distance"] == pytest.approx(np.std([0.1, 0.2, 0.6], ddof=1))
    assert sobol.means["centered_discrepancy"] == pytest.approx(0.1)
    assert sobol.sds["centered_discrepancy"] == 0.0
    # None in some repeats: undefined and reported as partial.
    assert sobol.means["maxpro_criterion"] is None
    assert sobol.sds["maxpro_criterion"] is None
    assert sobol.partial == ("maxpro_criterion",)
    # None in every repeat: undefined, not partial.
    assert lhs.means["min_distance"] is None and lhs.partial == ()
    assert sobol.mean_seconds == pytest.approx(1.0)


def test_summarize_of_one_repeat_has_no_sd() -> None:
    result = _repeated((_report(), _report(min_distance=float("nan"))))
    sobol, lhs = comparison.summarize(result)
    assert sobol.means["min_distance"] == 0.2
    assert all(value is None for value in sobol.sds.values())
    assert lhs.means["min_distance"] is None


@pytest.mark.parametrize(
    ("values", "directions", "expected"),
    [
        # Mixed directions: the second method is better on both metrics.
        ([[0.2, 0.4], [0.1, 0.5]], ["lower", "higher"], {1}),
        ([[0.2, 0.5], [0.1, 0.4]], ["lower", "higher"], {0, 1}),
        ([[0.2, 0.4], [0.1, 0.5]], ["higher", "lower"], {0}),
        # Ties: equal rows do not dominate each other; equal on one metric
        # and better on the other dominates.
        ([[0.1, 0.5], [0.1, 0.5]], ["lower", "higher"], {0, 1}),
        ([[0.1, 0.5], [0.1, 0.4]], ["lower", "higher"], {0}),
        ([[0.1, 0.5], [0.1 * (1 + 1e-15), 0.5]], ["lower", "higher"], {0, 1}),
        ([[1.0]], ["lower"], {0}),
        ([[], []], [], {0, 1}),
    ],
)
def test_pareto_front(
    values: list[list[float]], directions: list[Any], expected: set[int]
) -> None:
    assert comparison.pareto_front(values, directions) == expected


def test_pareto_front_and_mean_ranks_reject_bad_input() -> None:
    for function in (comparison.pareto_front, comparison.mean_ranks):
        with pytest.raises(ValueError, match="got 'best'"):
            function([[1.0]], ["best"])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="expected 2 value"):
            function([[1.0, 2.0], [1.0]], ["lower", "lower"])
    with pytest.raises(ValueError, match="at least one metric"):
        comparison.mean_ranks([[], []], [])


def test_mean_ranks_average_ties() -> None:
    values = [[0.1, 3.0], [0.2, 3.0], [0.1, 1.0], [0.3, 3.0 * (1 + 1e-15)]]
    ranks = comparison.mean_ranks(values, ["lower", "higher"])
    # Metric 1: 0.1, 0.1 tie for ranks 1-2 (1.5), then 0.2 (3), 0.3 (4).
    # Metric 2 (higher): three 3.0 tie for ranks 1-3 (2), then 1.0 (4).
    assert ranks == [(1.5 + 2) / 2, (3 + 2) / 2, (1.5 + 4) / 2, (4 + 2) / 2]
    assert comparison.mean_ranks([[5.0]], ["higher"]) == [1.0]


def test_focus_metrics() -> None:
    assert comparison.FOCUS_METRICS == {
        "All metrics": comparison.metric_names(),
        "Coverage": ("min_distance", "covering_radius", "numeric_min_distance"),
        "Projection": ("projection_2d_min_distance", "maxpro_criterion"),
        "Uniformity": ("centered_discrepancy",),
    }
    assert comparison.DEFAULT_FOCUS == "All metrics"
    assert next(iter(comparison.FOCUS_METRICS)) == comparison.DEFAULT_FOCUS


def test_assess_uses_focus_and_excludes_undefined_metrics() -> None:
    better = _report(centered_discrepancy=0.05, min_distance=0.3)
    result = _repeated(
        (better, _report(projection_2d_min_distance=None)),
        (better, _report()),
    )
    all_metrics = comparison.assess(result)
    assert all_metrics.focus == "All metrics"
    assert all_metrics.excluded == ("projection_2d_min_distance",)
    assert all_metrics.metrics == (
        "centered_discrepancy",
        "min_distance",
        "covering_radius",
        "maxpro_criterion",
    )
    assert all_metrics.pareto == (True, False)
    assert all_metrics.mean_ranks == ((1 + 1 + 1.5 + 1.5) / 4, (2 + 2 + 1.5 + 1.5) / 4)
    uniformity = comparison.assess(result, "Uniformity")
    assert uniformity.metrics == ("centered_discrepancy",)
    assert uniformity.mean_ranks == (1.0, 2.0)
    projection = comparison.assess(result, "Projection")
    assert projection.metrics == ("maxpro_criterion",)
    assert projection.pareto == (True, True) and projection.mean_ranks == (1.5, 1.5)
    with pytest.raises(ValueError, match="got 'Speed'"):
        comparison.assess(result, "Speed")


def test_assess_without_defined_metrics() -> None:
    result = _repeated((_report(), _report(centered_discrepancy=None)))
    assessment = comparison.assess(result, "Uniformity")
    assert not assessment.assessed
    assert assessment.excluded == ("centered_discrepancy",)
    assert assessment.pareto == () and assessment.mean_ranks == ()
    table = comparison.metrics_table(result, assessment)
    assert comparison.MEAN_RANK_COLUMN not in table
    rows = list(
        csv.DictReader(
            io.StringIO(comparison.summary_csv(result, "Uniformity").decode())
        )
    )
    assert [(row["mean_rank"], row["pareto"]) for row in rows] == [("", "")] * 2


def test_assess_single_method() -> None:
    result = comparison.run_comparison(_request(("lhs",)), {})
    assessment = comparison.assess(result)
    assert assessment.pareto == (True,) and assessment.mean_ranks == (1.0,)
    table = comparison.metrics_table(result, assessment)
    # A single method is not a comparison: no best marks.
    assert table[comparison.MEAN_RANK_COLUMN] == ["1"]
    assert table[comparison.PARETO_COLUMN] == [comparison.PARETO_MARK]


def test_metrics_table_shows_means_sd_and_assessment() -> None:
    result = _repeated(
        (_report(min_distance=0.1), _report(min_distance=0.4, maxpro_criterion=None)),
        (_report(min_distance=0.3), _report(min_distance=0.4, maxpro_criterion=6.0)),
    )
    assessment = comparison.assess(result)
    table = comparison.metrics_table(result, assessment)
    assert list(table)[:3] == ["method", "mean rank", "Pareto"]
    assert list(table)[-1] == "time [s]"
    assert table["min_distance ↑"] == ["0.2 ± 0.14", "0.4 ± 0 ★"]
    assert table["maxpro_criterion ↓"] == ["5 ± 0", "None"]
    assert table["time [s]"] == ["0.75", "0.75"]
    # maxpro_criterion is undefined for lhs, so only min_distance separates
    # the methods (the other metrics tie).
    assert assessment.excluded == ("maxpro_criterion",)
    assert table["Pareto"] == ["", comparison.PARETO_MARK]
    assert table["mean rank"] == ["1.62", "1.38 ★"]
    # Without an assessment, no assessment columns.
    assert "mean rank" not in comparison.metrics_table(result)


def test_metrics_and_summary_csv_of_repeats() -> None:
    request = dataclasses.replace(_request(("sobol", "lhs")), repeats=3)
    result = comparison.run_comparison(request, {}, clock=_clock())
    rows = list(csv.DictReader(io.StringIO(comparison.metrics_csv(result).decode())))
    assert [(row["method"], row["repeat"]) for row in rows] == [
        (method, str(repeat)) for method in ("sobol", "lhs") for repeat in (1, 2, 3)
    ]
    seeds = comparison.repeat_seeds(11, 3)
    assert [int(row["seed"]) for row in rows] == list(seeds) * 2
    for row in rows:
        method_result = result.runs[int(row["repeat"]) - 1][
            ["sobol", "lhs"].index(row["method"])
        ]
        assert float(row["time_s"]) == method_result.seconds
        for metric in comparison.metric_names():
            value = getattr(method_result.report, metric)
            assert row[metric] == ("" if value is None else repr(value))

    summaries = comparison.summarize(result)
    assessment = comparison.assess(result, "Coverage")
    text = comparison.summary_csv(result, "Coverage").decode()
    assert text.endswith("\n") and "\r" not in text
    summary_rows = list(csv.DictReader(io.StringIO(text)))
    assert list(summary_rows[0]) == [
        "method",
        "repeats",
        *(
            f"{metric}_{kind}"
            for metric in comparison.metric_names()
            for kind in ("mean", "sd")
        ),
        "time_s_mean",
        "mean_rank",
        "pareto",
        "focus",
    ]
    for index, (row, summary) in enumerate(zip(summary_rows, summaries, strict=True)):
        assert row["method"] == summary.method and row["repeats"] == "3"
        assert row["focus"] == "Coverage"
        assert float(row["mean_rank"]) == assessment.mean_ranks[index]
        assert row["pareto"] == ("true" if assessment.pareto[index] else "false")
        assert float(row["time_s_mean"]) == summary.mean_seconds
        for metric in comparison.metric_names():
            mean, sd = summary.means[metric], summary.sds[metric]
            assert row[f"{metric}_mean"] == ("" if mean is None else repr(mean))
            assert row[f"{metric}_sd"] == ("" if sd is None else repr(sd))
    files = comparison.comparison_files(result, "Coverage")
    assert files["summary.csv"] == text.encode()
    # Designs are those of repeat 1.
    assert files["design-lhs.json"] == state.design_json(result.results[1].design)
    archive = zipfile.ZipFile(io.BytesIO(comparison.comparison_zip(result, "Coverage")))
    assert archive.read("summary.csv") == text.encode()


def test_summarize_keeps_infinite_means() -> None:
    inf = math.inf
    result = _repeated(
        (_report(maxpro_criterion=inf), _report(maxpro_criterion=inf)),
        (_report(maxpro_criterion=inf), _report(maxpro_criterion=5.0)),
    )
    both, mixed = comparison.summarize(result)
    assert both.means["maxpro_criterion"] == inf
    assert mixed.means["maxpro_criterion"] == inf
    assert both.sds["maxpro_criterion"] is None
    assert mixed.sds["maxpro_criterion"] is None
    assert both.partial == mixed.partial == ()
    # Other metrics are unaffected.
    assert both.sds["min_distance"] == 0.0


def test_summarize_mixed_signed_infinities_are_undefined() -> None:
    result = _repeated(
        (_report(min_distance=math.inf), _report(min_distance=-math.inf)),
        (_report(min_distance=-math.inf), _report(min_distance=-math.inf)),
    )
    mixed, negative = comparison.summarize(result)
    assert mixed.means["min_distance"] is None
    assert mixed.sds["min_distance"] is None
    assert mixed.partial == ("min_distance",)
    assert negative.means["min_distance"] == -math.inf


def test_summarize_does_not_overflow_with_huge_finite_values() -> None:
    result = _repeated(
        (_report(maxpro_criterion=1e308), _report(maxpro_criterion=1e308)),
        (_report(maxpro_criterion=1e308), _report(maxpro_criterion=-1e308)),
    )
    same, opposite = comparison.summarize(result)
    assert same.means["maxpro_criterion"] == pytest.approx(1e308)
    assert same.sds["maxpro_criterion"] == 0.0
    assert opposite.means["maxpro_criterion"] == 0.0
    assert opposite.sds["maxpro_criterion"] == pytest.approx(math.sqrt(2) * 1e308)
    # A standard deviation beyond the float range is inf, not an error.
    huge = _repeated(
        (_report(maxpro_criterion=1.7e308), _report()),
        (_report(maxpro_criterion=-1.7e308), _report()),
    )
    assert comparison.summarize(huge)[0].sds["maxpro_criterion"] == math.inf
    # Even the largest finite value, repeated, has a finite mean.
    largest = sys.float_info.max
    top = _repeated(*[(_report(maxpro_criterion=largest), _report())] * 3)
    summary = comparison.summarize(top)[0]
    assert summary.means["maxpro_criterion"] == largest
    assert summary.sds["maxpro_criterion"] == 0.0


def test_infinite_means_are_worst_for_lower_is_better() -> None:
    inf = math.inf
    result = _repeated(
        (_report(maxpro_criterion=inf), _report(maxpro_criterion=7.0)),
        (_report(maxpro_criterion=inf), _report(maxpro_criterion=9.0)),
    )
    assessment = comparison.assess(result, "Projection")
    assert assessment.metrics == ("projection_2d_min_distance", "maxpro_criterion")
    assert assessment.pareto == (False, True)
    assert assessment.mean_ranks == (1.75, 1.25)
    table = comparison.metrics_table(result, assessment)
    assert table["maxpro_criterion ↓"] == ["inf", f"8 ± 1.4 {comparison.BEST_MARK}"]
    assert table["mean rank"] == ["1.75", f"1.25 {comparison.BEST_MARK}"]
    assert table["Pareto"] == ["", comparison.PARETO_MARK]
    rows = list(csv.DictReader(io.StringIO(comparison.summary_csv(result).decode())))
    assert rows[0]["maxpro_criterion_mean"] == "inf"
    assert rows[0]["maxpro_criterion_sd"] == ""
    assert float(rows[0]["maxpro_criterion_mean"]) == inf
    raw = list(csv.DictReader(io.StringIO(comparison.metrics_csv(result).decode())))
    assert [row["maxpro_criterion"] for row in raw] == ["inf", "inf", "7.0", "9.0"]


def test_infinities_rank_with_both_directions() -> None:
    inf = math.inf
    assert comparison.mean_ranks([[inf], [1.0], [-inf]], ["lower"]) == [3.0, 2.0, 1.0]
    assert comparison.mean_ranks([[inf], [1.0], [inf]], ["higher"]) == [1.5, 3.0, 1.5]
    assert comparison.pareto_front([[inf, 1.0], [1.0, 1.0]], ["lower", "lower"]) == {1}


def test_nan_is_rejected_by_the_assessment_functions() -> None:
    for function in (comparison.pareto_front, comparison.mean_ranks):
        with pytest.raises(ValueError, match="not NaN"):
            function([[1.0], [math.nan]], ["lower"])


def test_metrics_csv_writes_nan_as_empty_cell() -> None:
    result = _comparison_with_reports(
        _report(min_distance=math.nan), _report(min_distance=-math.inf)
    )
    rows = list(csv.DictReader(io.StringIO(comparison.metrics_csv(result).decode())))
    assert [row["min_distance"] for row in rows] == ["", "-inf"]


def test_close_values_tie_transitively_without_cyclic_dominance() -> None:
    e = 0.75e-12
    values = [[1, 1 + 2 * e, 1 + e], [1 + e, 1, 1 + 2 * e], [1 + 2 * e, 1 + e, 1]]
    directions: list[Any] = ["lower"] * 3
    # 1, 1 + e and 1 + 2e chain into one tie group on every metric.
    assert comparison.mean_ranks(values, directions) == [2.0, 2.0, 2.0]
    assert comparison.pareto_front(values, directions) == {0, 1, 2}
    # A clear gap still separates groups.
    assert comparison.mean_ranks([[1.0], [1 + e], [1.1]], ["lower"]) == [1.5, 1.5, 3.0]


def test_pareto_front_is_never_empty_and_dominates_the_rest() -> None:
    for seed in range(200):
        rng = np.random.default_rng(seed)
        n_methods = int(rng.integers(1, 7))
        n_metrics = int(rng.integers(1, 5))
        # Few distinct levels with tiny perturbations, so near-ties are common.
        levels = rng.integers(0, 3, size=(n_methods, n_metrics)).astype(float)
        noise = rng.integers(-2, 3, size=(n_methods, n_metrics)) * 0.6e-12
        values = (1.0 + levels) * (1.0 + noise)
        if seed % 10 == 0:
            values[0, 0] = math.inf
        directions: list[Any] = list(rng.choice(["lower", "higher"], size=n_metrics))
        rows = values.tolist()
        front = comparison.pareto_front(rows, directions)
        ranks = comparison.mean_ranks(rows, directions)
        assert front
        # A dominating method has a lower mean rank, so the best mean ranks are
        # on the front.
        assert {i for i, rank in enumerate(ranks) if rank == min(ranks)} <= front
        for index in set(range(n_methods)) - front:
            assert any(ranks[other] < ranks[index] for other in front)


def test_comparison_files_reuse_fixed_files(monkeypatch: pytest.MonkeyPatch) -> None:
    result = comparison.run_comparison(_request(("sobol", "lhs")), {})
    fixed = comparison.fixed_files(result)
    assert list(fixed) == [
        "metrics.csv",
        "design-sobol.json",
        "points-sobol.csv",
        "design-lhs.json",
        "points-lhs.csv",
    ]

    def fail(*args: object) -> bytes:
        raise AssertionError("fixed files must be reused")

    monkeypatch.setattr(state, "design_json", fail)
    monkeypatch.setattr(comparison, "metrics_csv", fail)
    files = comparison.comparison_files(result, "Coverage", fixed=fixed)
    assert list(files) == ["metrics.csv", "summary.csv", *list(fixed)[1:]]
    assert files["summary.csv"] == comparison.summary_csv(result, "Coverage")
