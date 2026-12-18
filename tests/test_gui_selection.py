"""Tests of the Select tab's logic (``optiseed.gui.selection``)."""

from pathlib import Path

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import augmentation, candidates, charts, selection, state

SPACE = api.Space(np.array([[0.0, 2.0], [0.0, 2.0]]), ("a", "b"))
GRID = np.array([[x, y] for x in (0.0, 1.0, 2.0) for y in (0.0, 1.0, 2.0)])


def _request(**changes: object) -> selection.SelectRequest:
    arguments: dict[str, object] = {
        "candidates": GRID,
        "n_samples": 3,
        "space": SPACE,
        "criterion": "maximin",
    }
    arguments.update(changes)
    return selection.build_select_request(**arguments)  # type: ignore[arg-type]


def test_criteria_and_help() -> None:
    assert selection.CRITERIA == ("maximin", "maxpro")
    assert set(selection.CRITERION_HELP) == set(selection.CRITERIA)
    assert api.SelectConfig().criterion == selection.CRITERIA[0]


@pytest.mark.parametrize("criterion", ["maximin", "maxpro"])
def test_run_select_matches_api(criterion: str) -> None:
    existing = np.array([[0.0, 0.0]])
    request = _request(criterion=criterion, existing=existing)
    result = selection.run_select(request)
    expected = api.select(
        GRID,
        3,
        space=SPACE,
        existing=existing,
        config=api.SelectConfig(criterion=criterion),  # type: ignore[arg-type]
    )
    assert result.selection == expected
    assert result.n_candidates == 9
    assert np.array_equal(
        result.combined.points, np.vstack([existing, expected.points])
    )
    assert result.combined.roles() == ["existing"] + ["selected"] * 3
    mask = np.ones(9, dtype=bool)
    mask[expected.indices] = False
    assert np.array_equal(result.unselected, GRID[mask])
    # Uploaded candidates are the finite region of the evaluation.
    assert result.region == "candidates"
    assert result.report == api.evaluate_points(
        result.combined.points, space=SPACE, reference_points=GRID
    )
    assert result.report.centered_discrepancy is None


def test_run_select_without_existing() -> None:
    result = selection.run_select(_request())
    assert result.selection == api.select(GRID, 3, space=SPACE)
    assert result.combined.n_existing == 0
    assert result.combined.roles() == ["selected"] * 3
    assert np.array_equal(result.combined.points, result.selection.points)
    assert result.unselected.shape == (6, 2)


def test_empty_existing_means_none() -> None:
    request = _request(existing=np.empty((0, 2)))
    assert request.existing is None
    assert request == _request()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"space": "space"}, "expected a Space, got str"),
        ({"candidates": [0.0, 1.0]}, "expected candidates of shape"),
        ({"candidates": np.empty((0, 2))}, "expected at least one candidate"),
        ({"existing": [[0.0]]}, "expected existing points of shape"),
        ({"n_samples": True}, "to be an int, got True"),
        ({"n_samples": 0}, "to be >= 1, got 0"),
        ({"criterion": "minimax"}, "expected criterion to be one of"),
    ],
)
def test_build_select_request_rejects(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _request(**changes)


def test_requests_compare_bitwise() -> None:
    request = _request(existing=[[0.0, 0.0]])
    assert request == _request(existing=[[0.0, 0.0]])
    assert request != _request(existing=[[-0.0, 0.0]])
    assert request != _request()
    assert _request() != request
    negative = GRID.copy()
    negative[0, 0] = -0.0
    assert _request() != _request(candidates=negative)
    assert _request() != _request(n_samples=4)
    assert _request() != _request(criterion="maxpro")
    assert _request() != _request(space=api.Space(SPACE.bounds, ("u", "v")))
    assert request.__eq__("request") is NotImplemented
    with pytest.raises(TypeError):
        hash(request)


def test_request_keeps_read_only_copies() -> None:
    candidates = GRID.copy()
    existing = np.array([[0.5, 0.5]])
    request = _request(candidates=candidates, existing=existing)
    candidates[0, 0] = 1.5
    existing[0, 0] = 1.5
    assert request.candidates is not None and request.candidates[0, 0] == 0.0
    assert request.existing is not None and request.existing[0, 0] == 0.5
    assert not request.candidates.flags.writeable
    assert not request.existing.flags.writeable


def test_is_current() -> None:
    request = _request()
    assert selection.is_current(request, _request())
    assert not selection.is_current(request, _request(n_samples=4))
    assert not selection.is_current(None, request)
    assert not selection.is_current(request, None)


def test_selected_points_table() -> None:
    chosen = api.select(GRID, 3, space=SPACE)
    table = selection.selected_points_table(chosen)
    assert table == {
        "index": [4, 0, 2],
        "a": [1.0, 0.0, 0.0],
        "b": [1.0, 0.0, 2.0],
    }
    named = api.select(GRID, 1, space=api.Space(SPACE.bounds, ("index", "index_")))
    assert list(selection.selected_points_table(named)) == [
        "index__",
        "index",
        "index_",
    ]


@pytest.mark.parametrize("criterion", ["maximin", "maxpro"])
def test_downloads_equal_library_output(tmp_path: Path, criterion: str) -> None:
    space_file = tmp_path / "space.json"
    api.save_space(SPACE, space_file)
    candidates_file = tmp_path / "candidates.csv"
    api.save_points(GRID, candidates_file, space=SPACE)
    space = api.load_space(space_file)
    expected = api.select(
        api.load_points(candidates_file, space=space),
        4,
        space=space,
        config=api.SelectConfig(criterion=criterion),  # type: ignore[arg-type]
    )
    out = tmp_path / "out.csv"
    api.save_points(expected.points, out, space=space)
    indices = "".join(f"{i}\n" for i in ["index", *expected.indices.tolist()])
    chosen = selection.run_select(_request(n_samples=4, criterion=criterion))
    assert selection.selected_csv(chosen.selection) == out.read_bytes()
    assert selection.indices_csv(chosen.selection) == indices.encode("utf-8")


def test_combined_csv_matches_save_points(tmp_path: Path) -> None:
    existing = np.array([[0.5, 0.5]])
    result = selection.run_select(_request(existing=existing))
    path = tmp_path / "all.csv"
    api.save_points(np.vstack([existing, result.selection.points]), path, space=SPACE)
    assert selection.combined_csv(result) == path.read_bytes()


def test_array_csv_matches_save_points(tmp_path: Path) -> None:
    path = tmp_path / "p.csv"
    api.save_points(GRID, path, space=SPACE)
    assert state.array_csv(GRID, SPACE) == path.read_bytes()
    with pytest.raises(ValueError):
        state.array_csv([[3.0, 0.0]], SPACE)


def test_selected_points_are_a_chart_point_set() -> None:
    result = selection.run_select(_request(existing=[[0.0, 0.0]]))
    points = result.combined
    assert not points.points.flags.writeable
    spec = charts.scatter_matrix_spec(
        points,
        charts.MatrixOptions((0, 1)),
        roles=points.roles(),
        background=result.unselected,
    )
    roles = [record["role"] for record in spec["data"]["values"]]
    assert roles == ["candidate"] * 6 + ["existing"] + ["selected"] * 3


def test_mismatch_error_has_no_gui_guidance() -> None:
    # The page adds its guidance, in its language, after the library text.
    other = api.sample(
        4, api.Space(np.array([[0.0, 1.0], [0.0, 1.0]])), "sobol", seed=0
    )
    with pytest.raises(augmentation.SpaceMismatchError) as error:
        augmentation.read_points_file("c.json", state.design_json(other), SPACE)
    message = str(error.value)
    assert message.startswith("the space of 'c.json' differs")
    assert message.endswith(f"bounds {SPACE.bounds.tolist()}.")
    assert "sidebar;" not in message


CONSTRAINT = api.parse_constraint("a + b <= 2", SPACE)


def _pool(**changes: object) -> candidates.PoolRequest:
    arguments: dict[str, object] = {
        "space": SPACE,
        "constraint_text": "a + b <= 2",
        "n_select": 3,
        "ratio": 4,
        "seed_text": "5",
    }
    arguments.update(changes)
    return candidates.build_pool_request(**arguments)  # type: ignore[arg-type]


def test_filtered_upload_maps_indices_to_file_rows() -> None:
    request = _request(constraint=CONSTRAINT)
    mask = GRID.sum(axis=1) <= 2
    assert request.filtered is not None
    assert request.filtered.rows.tolist() == np.flatnonzero(mask).tolist()
    assert request.filtered.n_uploaded == GRID.shape[0]
    assert request.candidates is not None
    np.testing.assert_array_equal(request.candidates, GRID[mask])
    result = selection.run_select(request)
    local = api.select(GRID[mask], 3, space=SPACE)
    assert result.selection.indices.tolist() == (
        np.flatnonzero(mask)[local.indices].tolist()
    )
    np.testing.assert_array_equal(result.selection.points, local.points)
    np.testing.assert_array_equal(
        result.selection.points, GRID[result.selection.indices]
    )
    assert result.n_candidates == int(mask.sum())
    assert result.n_uploaded == GRID.shape[0]
    assert result.pool is None
    assert result.unselected.shape == (int(mask.sum()) - 3, 2)
    assert request.run() == result.selection
    assert (
        selection.indices_csv(result.selection)
        == "".join(
            f"{line}\n" for line in ["index", *map(str, result.selection.indices)]
        ).encode()
    )


def test_filtered_upload_without_passing_candidates() -> None:
    with pytest.raises(ValueError, match="satisfying the constraints, got none of 9"):
        _request(constraint=api.parse_constraint("a > 5", SPACE))


def test_constraint_changes_make_requests_differ() -> None:
    assert _request(constraint=CONSTRAINT) != _request()
    assert _request(constraint=CONSTRAINT) == _request(constraint=CONSTRAINT)
    # The same passing candidates under another constraint text still differ.
    other = api.parse_constraint("a + b <= 2.5", SPACE)
    assert not selection.is_current(
        _request(constraint=CONSTRAINT), _request(constraint=other)
    )
    # The same passing candidates at other rows of the file differ.
    shifted = np.vstack([[[2.0, 2.0]], GRID])
    assert _request(constraint=CONSTRAINT) != _request(
        candidates=shifted, constraint=CONSTRAINT
    )


def test_request_rejects_mismatched_sources() -> None:
    pool = _pool()
    with pytest.raises(ValueError, match="not both"):
        selection.SelectRequest(GRID, 1, SPACE, api.SelectConfig(), pool=pool)
    with pytest.raises(ValueError, match="not both"):
        selection.SelectRequest(None, 1, SPACE, api.SelectConfig())
    with pytest.raises(ValueError, match="got both"):
        _request(pool=pool)
    with pytest.raises(ValueError, match="got none"):
        _request(candidates=None)
    other = api.Space(SPACE.bounds, ("u", "v"))
    with pytest.raises(ValueError, match="pool request for the space"):
        _request(candidates=None, pool=pool, space=other)
    with pytest.raises(ValueError, match="constraint for the space"):
        _request(constraint=CONSTRAINT, space=other)


def test_generated_pool_selection_matches_library() -> None:
    pool_request = _pool()
    request = _request(candidates=None, pool=pool_request)
    assert request.candidates is None
    result = selection.run_select(request)
    pool = api.feasible_candidates(SPACE, "a + b <= 2", 12, seed=5)
    assert result.pool is not None
    np.testing.assert_array_equal(result.pool.points, pool.points)
    assert result.pool.seed == 5
    assert result.pool.constraint_text == "a + b <= 2"
    assert result.selection == api.select(pool.points, 3, space=SPACE)
    assert result.n_candidates == 12
    assert result.n_uploaded is None
    assert result.unselected.shape == (9, 2)
    assert candidates.pool_csv(result.pool) == state.array_csv(pool.points, SPACE)


def test_generated_pool_is_reused_from_cache() -> None:
    request = _request(candidates=None, pool=_pool())
    first = selection.run_select(request)
    assert first.pool is not None
    cached = (request.pool, first.pool)
    second = selection.run_select(request, cached_pool=cached)
    assert second.pool is first.pool
    # Another pool request regenerates.
    other = _request(candidates=None, pool=_pool(ratio=5))
    assert selection.run_select(other, cached_pool=cached).pool is not first.pool


def test_reuse_pool() -> None:
    request = _pool()
    pool = request.run()
    assert candidates.reuse_pool(request, (request, pool)) is pool
    assert candidates.reuse_pool(_pool(), (request, pool)) is pool
    for changed in (
        _pool(seed_text="6"),
        _pool(ratio=5),
        _pool(n_select=4),
        _pool(constraint_text="a + b <= 1"),
        _pool(constraint_text=""),
        _pool(max_candidates=4096),
        _pool(sampler="rejection"),
        _pool(sampler="hit-and-run"),
        _pool(space=api.Space(SPACE.bounds, ("a", "c")), constraint_text=""),
    ):
        assert candidates.reuse_pool(changed, (request, pool)) is None
    for entry in (None, (request,), (request, "pool"), ("request", pool)):
        assert candidates.reuse_pool(request, entry) is None
    # Without a seed every Select draws a fresh pool.
    blank = _pool(seed_text=" ")
    assert blank.seed is None
    assert candidates.reuse_pool(blank, (blank, blank.run())) is None


def test_pool_request_without_constraint_samples_the_whole_space() -> None:
    request = _pool(constraint_text="  \n# nothing yet\n")
    assert request.constraint is None and request.constraint_text is None
    pool = request.run()
    assert pool.constraint_text is None
    assert pool.n_accepted == pool.n_evaluated
    expected = api.feasible_candidates(
        SPACE, lambda points: np.ones(len(points), dtype=bool), 12, seed=5
    )
    np.testing.assert_array_equal(pool.points, expected.points)


def test_unconstrained_finite_pool_exhaustion() -> None:
    space = api.Space.from_parameters((api.Boolean("flag"),))
    request = _pool(space=space, constraint_text="", n_select=1, ratio=10)
    with pytest.raises(ValueError) as error:
        request.run()
    assert str(error.value) == (
        "expected 10 feasible points, got 2 (evaluated 2, accepted 2, unique 2). "
        "The finite space is exhausted. The space has 2 distinct combinations. "
        "Request at most 2 candidates."
    )


def test_build_pool_request_validates() -> None:
    request = _pool()
    assert request.n_feasible == 12
    assert request.seed == 5
    assert request.max_candidates == candidates.DEFAULT_MAX_CANDIDATES
    assert request.sampler == candidates.DEFAULT_SAMPLER == "auto"
    assert _pool(sampler="hit-and-run").sampler == "hit-and-run"
    with pytest.raises(
        ValueError,
        match=r"expected sampler 'auto', 'rejection' or 'hit-and-run', got 'gibbs'",
    ):
        _pool(sampler="gibbs")
    assert request.constraint_text == "a + b <= 2"
    with pytest.raises(ValueError, match="line 1, column 5"):
        _pool(constraint_text="a + c <= 1")
    with pytest.raises(ValueError, match="seed"):
        _pool(seed_text="-1")
    with pytest.raises(ValueError, match="max_candidates <= 2\\*\\*30"):
        _pool(max_candidates=2**30 + 1)
    with pytest.raises(ValueError, match=r"at most max_candidates \(10\)"):
        _pool(max_candidates=10)
    with pytest.raises(ValueError, match="feasible points"):
        _pool(constraint_text="a > 5", max_candidates=64).run()


@pytest.mark.parametrize(
    ("ratio", "n_select", "message"),
    [
        (0, 3, "candidates per selected point to be >= 1, got 0"),
        (2, 0, "points to select to be >= 1, got 0"),
        (True, 3, "candidates per selected point to be an int, got True"),
        (2, 1.5, "points to select to be an int, got 1.5"),
    ],
)
def test_n_feasible_rejects(ratio: object, n_select: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        candidates.n_feasible(ratio, n_select)  # type: ignore[arg-type]


def test_n_feasible() -> None:
    assert candidates.n_feasible(10, 15) == 150
    assert candidates.n_feasible(1, 1) == 1


def test_parse_constraint_and_blank_text() -> None:
    assert candidates.parse_constraint("", SPACE) is None
    assert candidates.parse_constraint("\r\n  # a\r# b", SPACE) is None
    parsed = candidates.parse_constraint("a <= 1 # c\n\nb >= 0", SPACE)
    assert parsed is not None and parsed.text == "a <= 1 # c\n\nb >= 0"
    with pytest.raises(ValueError, match="line 2"):
        candidates.parse_constraint("a <= 1\nb <=", SPACE)


def test_filter_uploaded_timestamps() -> None:
    space = api.Space(np.array([[1700000000.0, 1700000000.000010]]))
    points = np.linspace(1700000000.0, 1700000000.000010, 43)[:, None]
    expr = api.parse_constraint("x0 <= 1700000000.000005", space)
    filtered = candidates.filter_candidates(points, expr)
    np.testing.assert_array_equal(filtered.rows, np.arange(22))


def test_filter_candidates() -> None:
    filtered = candidates.filter_candidates(GRID, CONSTRAINT)
    mask = GRID.sum(axis=1) <= 2
    np.testing.assert_array_equal(filtered.points, GRID[mask])
    assert filtered.rows.tolist() == np.flatnonzero(mask).tolist()
    assert not filtered.points.flags.writeable
    assert not filtered.rows.flags.writeable


@pytest.mark.parametrize(
    ("names", "column", "expected"),
    [
        ("temperature", 0, "temperature"),
        ("temperature [K]", 0, "`temperature [K]`"),
        ("a`b", 1, "`a``b`"),
        ("and", 0, "`and`"),
        ("sqrt", 0, "`sqrt`"),
        ("e", 0, "`e`"),
        ("x", 0, "x"),
        ("a\nb", 3, "x[3]"),
        ("a\rb", 3, "x[3]"),
    ],
)
def test_quote_name(names: str, column: int, expected: str) -> None:
    assert candidates.quote_name(names, column) == expected


def test_placeholder_parses_in_its_space() -> None:
    spaces = [
        SPACE,
        api.Space(
            np.array([[20.0, 80.0], [1.0, 5.0], [10.0, 60.0]]),
            ("temperature", "pressure", "time"),
        ),
        api.Space(np.array([[0.0, 1.0]]), ("a b",)),
        api.Space(np.array([[-1e300, 1e300], [0.0, 1.0]]), ("pi", "x`y")),
    ]
    for space in spaces:
        text = candidates.constraint_placeholder(space)
        assert candidates.parse_constraint(text, space) is not None
    assert candidates.constraint_placeholder(spaces[1]).splitlines()[0] == (
        "temperature + pressure <= 53"
    )
    assert candidates.constraint_placeholder(spaces[3]).splitlines()[0] == (
        "`pi` + `x``y` <= 0.5"
    )
    assert candidates.constraint_placeholder(spaces[2]).splitlines()[1] == (
        "# one condition per line; every line must hold; "
        "== for numeric linear equalities"
    )
    translated = candidates.constraint_placeholder(spaces[2], comment="1 行に 1 条件")
    assert translated.splitlines()[1] == "# 1 行に 1 条件"
    assert candidates.parse_constraint(translated, spaces[2]) is not None


def test_sources() -> None:
    assert candidates.SOURCES == ("generate", "upload")
    assert candidates.SOURCES == (candidates.GENERATE, candidates.UPLOAD)
    assert candidates.DEFAULT_MAX_CANDIDATES == api.FeasibleConfig().max_candidates
    assert candidates.SAMPLERS == ("auto", "rejection", "hit-and-run")
    assert candidates.DEFAULT_SAMPLER == api.FeasibleConfig().sampler == "auto"
    for sampler in candidates.SAMPLERS:
        assert api.FeasibleConfig(sampler=sampler).sampler == sampler
    api.FeasibleConfig(max_candidates=candidates.MAX_MAX_CANDIDATES)


def test_constraint_text_and_upload_digest_make_requests_differ() -> None:
    pool = _pool(constraint_text="")
    plain = _request(candidates=None, pool=pool)
    commented = _request(candidates=None, pool=pool, constraint_text="# later")
    assert not selection.is_current(plain, commented)
    assert selection.is_current(
        commented, _request(candidates=None, pool=pool, constraint_text="# later")
    )
    # A changed row that the constraint filters out still changes the request.
    failing = int(np.flatnonzero(GRID.sum(axis=1) > 2)[0])
    changed = GRID.copy()
    changed[failing, 0] = 1.5
    assert changed[failing].sum() > 2
    first = _request(constraint=CONSTRAINT)
    second = _request(candidates=changed, constraint=CONSTRAINT)
    assert first.filtered is not None and second.filtered is not None
    np.testing.assert_array_equal(first.filtered.rows, second.filtered.rows)
    assert first.filtered.digest != second.filtered.digest
    assert not selection.is_current(first, second)


def test_points_digest() -> None:
    assert candidates.points_digest(GRID) == candidates.points_digest(GRID.copy())
    assert candidates.points_digest(GRID) != candidates.points_digest(GRID[:-1])
    assert candidates.points_digest(GRID) != candidates.points_digest(
        GRID.reshape(3, 6)
    )
    assert candidates.points_digest(GRID.T) == candidates.points_digest(GRID.T.copy())


def test_pool_request_passes_the_sampler_to_the_library() -> None:
    for sampler in ("rejection", "hit-and-run"):
        pool = _pool(sampler=sampler).run()
        expected = api.feasible_candidates(
            SPACE,
            "a + b <= 2",
            12,
            seed=5,
            config=api.FeasibleConfig(sampler=sampler),
        )
        np.testing.assert_array_equal(pool.points, expected.points)
        assert pool.sampler == sampler
    # The default keeps the rejection pool where rejection succeeds.
    default = _pool().run()
    np.testing.assert_array_equal(
        default.points, _pool(sampler="rejection").run().points
    )
    assert default.sampler == "rejection"


def test_pool_request_without_constraint_ignores_the_sampler() -> None:
    request = _pool(constraint_text="", sampler="hit-and-run")
    assert request.sampler == "auto"
    assert request == _pool(constraint_text="")
    # A request made directly samples the whole space all the same.
    direct = candidates.PoolRequest(SPACE, None, 12, 5, 1024, "hit-and-run")
    np.testing.assert_array_equal(direct.run().points, request.run().points)


def _failing_evaluation(
    monkeypatch: pytest.MonkeyPatch, *, fallback_fails: bool
) -> list[dict[str, object]]:
    """Make constrained evaluations (and optionally all others) raise."""
    original = api.evaluate_points
    calls: list[dict[str, object]] = []

    def evaluate(points: object, **kwargs: object) -> api.QualityReport:
        calls.append(kwargs)
        if kwargs.get("constraint") is not None or fallback_fails:
            raise ValueError("expected at least one feasible probe, got none.")
        return original(points, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(api, "evaluate_points", evaluate)
    return calls


def test_region_without_feasible_probes_falls_back_to_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _failing_evaluation(monkeypatch, fallback_fails=False)
    existing = np.array([[2.0, 2.0], [0.0, 0.0]])  # the first violates a + b <= 2
    request = _request(candidates=None, pool=_pool(), existing=existing)
    result = selection.run_select(request)
    assert len(calls) == 2
    assert result.pool is not None
    assert result.region == "pool"
    assert result.n_infeasible == 1
    assert result.evaluation_error == ""
    expected = api.evaluate_points(
        result.combined.points, space=SPACE, reference_points=result.pool.points
    )
    assert result.report == expected
    assert result.selection == api.select(
        result.pool.points, 3, space=SPACE, existing=existing
    )


def test_numeric_equality_is_measured_over_the_pool() -> None:
    constraint_text = "a + b == 2"
    # The library rejects the equality at once, with the documented error.
    with pytest.raises(ValueError, match=f"^{selection.EQUALITY_ERROR}"):
        api.evaluate_points(GRID, space=SPACE, constraint=constraint_text)
    existing = np.array([[0.0, 0.0]])  # violates the equality
    request = _request(
        candidates=None, pool=_pool(constraint_text=constraint_text), existing=existing
    )
    result = selection.run_select(request)
    assert result.pool is not None
    assert result.pool.sampler == "hit-and-run"
    assert result.region == "equality"
    assert result.n_infeasible == 1
    assert result.evaluation_error == ""
    assert result.report == api.evaluate_points(
        result.combined.points, space=SPACE, reference_points=result.pool.points
    )


def test_failed_fallback_keeps_the_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _failing_evaluation(monkeypatch, fallback_fails=True)
    result = selection.run_select(_request(candidates=None, pool=_pool()))
    assert len(calls) == 2
    assert result.report is None
    assert result.region == "pool"
    assert result.n_infeasible == 0
    assert result.evaluation_error == "expected at least one feasible probe, got none."
    assert result.pool is not None
    assert result.selection == api.select(result.pool.points, 3, space=SPACE)
    assert result.unselected.shape == (9, 2)


def test_failed_unconstrained_evaluation_keeps_the_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _failing_evaluation(monkeypatch, fallback_fails=True)
    result = selection.run_select(_request())
    assert result.report is None
    assert result.region == "candidates"
    assert result.n_infeasible is None
    assert result.evaluation_error.startswith("expected at least one")
    assert result.selection == api.select(GRID, 3, space=SPACE)
