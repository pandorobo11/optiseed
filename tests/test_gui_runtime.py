"""Tests of the MaxPro runtime estimate shown as a GUI warning."""

import numpy as np
import pytest

from optiseed import api
from optiseed.gui import runtime


@pytest.mark.parametrize("swap_iterations", [None, 1, 30, 5000, 100000])
@pytest.mark.parametrize(("n_free", "n_dim"), [(1, 1), (10, 2), (200, 6), (5000, 20)])
def test_swap_budget_matches_library(
    swap_iterations: int | None, n_free: int, n_dim: int
) -> None:
    config = api.MaxProConfig(swap_iterations=swap_iterations)
    assert runtime.swap_budget(config, n_free, n_dim) == config._swap_budget(
        n_free, n_dim
    )


def test_estimate_increases_with_points_and_dimensions() -> None:
    config = api.MaxProConfig()
    by_points = [runtime.estimate_maxpro_seconds(n, 6, config) for n in (10, 100, 1000)]
    by_dims = [runtime.estimate_maxpro_seconds(200, d, config) for d in (2, 6, 20)]
    assert by_points == sorted(by_points) and len(set(by_points)) == 3
    assert by_dims == sorted(by_dims) and len(set(by_dims)) == 3


def test_estimate_increases_with_existing_points() -> None:
    config = api.MaxProConfig()
    estimates = [
        runtime.estimate_maxpro_seconds(100, 6, config, n_existing=n)
        for n in (0, 100, 1000)
    ]
    assert estimates == sorted(estimates) and len(set(estimates)) == 3


def test_continuous_off_is_faster() -> None:
    on = runtime.estimate_maxpro_seconds(500, 6, api.MaxProConfig())
    off = runtime.estimate_maxpro_seconds(500, 6, api.MaxProConfig(continuous=False))
    assert 0 < off < on


def test_refinement_scales_with_max_iterations() -> None:
    off = runtime.estimate_maxpro_seconds(500, 6, api.MaxProConfig(continuous=False))
    short = runtime.estimate_maxpro_seconds(
        500, 6, api.MaxProConfig(max_iterations=100)
    )
    full = runtime.estimate_maxpro_seconds(500, 6, api.MaxProConfig())
    assert short - off == pytest.approx((full - off) / 2)


def test_single_new_point_skips_annealing_when_augmenting() -> None:
    config = api.MaxProConfig(continuous=False)
    # Only the greedy start remains: 100 candidates against 51 points.
    greedy = runtime.GREEDY_SECONDS * 100 * 51 * (6 + runtime.GREEDY_DIM_OFFSET)
    assert runtime.estimate_maxpro_seconds(
        1, 6, config, n_existing=50
    ) == pytest.approx(greedy)
    # Sampling a single point returns it as drawn, whatever the budget.
    many = api.MaxProConfig(swap_iterations=1_000_000)
    assert runtime.estimate_maxpro_seconds(1, 6, many) == 0.0
    assert runtime.maxpro_slow_estimate(1, 6, {"swap_iterations": 1_000_000}) is None


def test_strategy_constants_match_library() -> None:
    from optiseed.strategies import maxpro

    assert runtime._SWAP_CACHE_BYTES == maxpro._CACHE_BYTES
    assert runtime._AUGMENT_CANDIDATE_RATIO == maxpro.AUGMENT_CANDIDATE_RATIO


@pytest.mark.parametrize(
    ("n", "n_dim", "continuous", "measured"),
    [
        (200, 6, True, 0.29),
        (500, 6, True, 1.3),
        (1000, 6, True, 4.7),
        (200, 20, True, 0.97),
        (1000, 5, False, 1.53),
        (1000, 10, False, 2.08),
        (2000, 10, False, 5.02),
    ],
)
def test_estimate_is_within_a_factor_of_three_of_measurements(
    n: int, n_dim: int, continuous: bool, measured: float
) -> None:
    config = api.MaxProConfig(continuous=continuous)
    estimate = runtime.estimate_maxpro_seconds(n, n_dim, config)
    assert measured / 3 < estimate < measured * 3


@pytest.mark.parametrize(
    ("n_existing", "n_new", "n_dim", "continuous", "measured"),
    [
        # Default swap budget, with and without continuous refinement,
        # measured with the linear greedy start and the swap cache.
        (100, 1600, 2, False, 1.45),
        (100, 1600, 2, True, 2.54),
        (100, 1600, 6, False, 3.43),
        (100, 400, 6, True, 0.80),
        (1000, 200, 6, True, 0.79),
    ],
)
def test_augment_estimate_is_within_a_factor_of_three_of_measurements(
    n_existing: int, n_new: int, n_dim: int, continuous: bool, measured: float
) -> None:
    config = api.MaxProConfig(continuous=continuous)
    estimate = runtime.estimate_maxpro_seconds(
        n_new, n_dim, config, n_existing=n_existing
    )
    assert measured / 3 < estimate < measured * 3


@pytest.mark.parametrize(
    ("n_existing", "n_new", "n_dim", "measured"),
    [
        (100, 1600, 2, 0.53),
        (100, 1600, 6, 1.08),
        (1000, 200, 6, 0.078),
        (50, 50, 180, 0.042),
        (50, 50, 200, 0.27),
        (50, 50, 300, 0.43),
    ],
)
def test_greedy_estimate_is_within_a_factor_of_three_of_measurements(
    n_existing: int, n_new: int, n_dim: int, measured: float
) -> None:
    # Isolate placement so annealing and refinement cannot hide a bad estimate.
    config = api.MaxProConfig(continuous=False, swap_iterations=1)
    estimate = runtime.estimate_maxpro_seconds(
        n_new, n_dim, config, n_existing=n_existing
    )
    assert measured / 3 < estimate < measured * 3


def test_warning_threshold_boundary() -> None:
    config = api.MaxProConfig()
    seconds = runtime.estimate_maxpro_seconds(1000, 6, config)
    values = {"continuous": True}
    assert runtime.maxpro_slow_estimate(1000, 6, values, threshold=seconds) is None
    estimate = runtime.maxpro_slow_estimate(1000, 6, values, threshold=seconds * 0.999)
    assert estimate == runtime.SlowEstimate(seconds, continuous=True)


def test_default_threshold() -> None:
    assert runtime.maxpro_slow_estimate(1000, 6, {}) is None
    assert runtime.maxpro_slow_estimate(1500, 6, {}) is not None
    assert runtime.maxpro_slow_estimate(200, 6, {}) is None
    assert runtime.maxpro_slow_estimate(1500, 6, {"continuous": False}) is None


def test_estimate_without_continuous_records_it() -> None:
    estimate = runtime.maxpro_slow_estimate(3000, 6, {"continuous": False})
    assert estimate is not None
    assert not estimate.continuous


def test_invalid_config_values_give_no_estimate() -> None:
    assert runtime.maxpro_slow_estimate(5000, 6, {"max_iterations": 0}) is None


def test_repeats_multiply_the_estimate() -> None:
    seconds = runtime.estimate_maxpro_seconds(500, 6, api.MaxProConfig())
    assert seconds < runtime.SLOW_THRESHOLD_SECONDS < 5 * seconds
    assert runtime.maxpro_slow_estimate(500, 6, {}) is None
    estimate = runtime.maxpro_slow_estimate(500, 6, {}, repeats=5)
    assert estimate is not None
    assert estimate.seconds == pytest.approx(5 * seconds)


@pytest.mark.parametrize(
    ("n", "n_dim", "measured"),
    [
        # High dimensions, where the refinement falls back to the log domain.
        (200, 80, 1.44),
        (200, 100, 2.02),
        (200, 120, 3.34),
        (200, 150, 11.08),
        (100, 150, 3.06),
        (50, 300, 1.97),
    ],
)
def test_high_dimensional_estimate_is_within_a_factor_of_three(
    n: int, n_dim: int, measured: float
) -> None:
    config = api.MaxProConfig(swap_iterations=1000)
    estimate = runtime.estimate_maxpro_seconds(n, n_dim, config)
    assert measured / 3 < estimate < measured * 3


def test_refinement_cost_grows_through_the_fallback_range() -> None:
    costs = [
        runtime.refine_seconds_per_pair_dimension(d) for d in (6, 100, 125, 150, 400)
    ]
    assert costs == sorted(costs)
    assert costs[0] == costs[1] == runtime.REFINE_SECONDS
    assert costs[3] == costs[4] == runtime.REFINE_LOG_SECONDS


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.2, (1, "s")), (6.4, (6, "s")), (89.4, (89, "s")), (90.0, (2, "min"))],
)
def test_rounded_duration(seconds: float, expected: tuple[int, str]) -> None:
    assert runtime.rounded_duration(seconds) == expected


def test_slow_estimate() -> None:
    assert runtime.maxpro_slow_estimate(200, 6, {}) is None
    assert runtime.maxpro_slow_estimate(1500, 6, {"max_iterations": 0}) is None
    estimate = runtime.maxpro_slow_estimate(1500, 6, {})
    assert estimate is not None and estimate.continuous
    assert estimate.seconds == runtime.estimate_maxpro_seconds(
        1500, 6, api.MaxProConfig()
    )
    slow = runtime.maxpro_slow_estimate(3000, 6, {"continuous": False}, repeats=2)
    assert slow is not None and not slow.continuous


def _mixed_space(
    n_continuous: int, n_integer: int, n_categorical: int, n_boolean: int
) -> api.Space:
    parameters: list[
        api.Continuous | api.Integer | api.Discrete | api.Categorical | api.Boolean
    ] = []
    for index in range(n_continuous):
        parameters.append(api.Continuous(f"c{index}", 0.0, 1.0))
    for index in range(n_integer):
        parameters.append(api.Integer(f"i{index}", 1, 20))
    for index in range(n_categorical):
        parameters.append(api.Categorical(f"k{index}", ("a", "b", "c")))
    for index in range(n_boolean):
        parameters.append(api.Boolean(f"b{index}"))
    return api.Space.from_parameters(parameters)


@pytest.mark.parametrize(
    ("counts", "n_new", "n_existing", "measured"),
    [
        ((2, 1, 1, 1), 50, 0, 0.090),
        ((2, 1, 1, 1), 200, 0, 1.048),
        ((2, 1, 1, 1), 200, 200, 1.774),
        ((2, 1, 1, 1), 500, 0, 6.317),
        ((1, 0, 0, 1), 200, 0, 0.509),
        ((0, 2, 2, 1), 200, 0, 0.445),
        ((0, 6, 3, 1), 200, 0, 1.183),
        ((0, 6, 3, 1), 200, 200, 2.665),
        ((9, 0, 0, 1), 200, 0, 2.716),
        ((6, 2, 1, 1), 50, 0, 0.222),
        ((6, 2, 1, 1), 200, 0, 2.750),
        ((6, 2, 1, 1), 400, 0, 11.130),
        ((6, 2, 1, 1), 1, 1000, 0.015),
        ((6, 2, 1, 1), 100, 400, 4.561),
        ((6, 2, 1, 1), 400, 400, 28.512),
        ((12, 4, 3, 1), 50, 0, 0.549),
        ((12, 4, 3, 1), 200, 0, 6.156),
    ],
)
def test_mixed_estimate_is_within_a_factor_of_two_of_measurements(
    counts: tuple[int, int, int, int],
    n_new: int,
    n_existing: int,
    measured: float,
) -> None:
    space = _mixed_space(*counts)
    estimate = runtime.estimate_maxpro_seconds(
        n_new, space, api.MaxProConfig(), n_existing=n_existing
    )
    assert measured / 2 < estimate < measured * 2


@pytest.mark.parametrize(
    ("n_new", "n_dim", "n_existing", "config", "expected"),
    [
        (400, 10, 0, api.MaxProConfig(), 1.2482),
        (400, 10, 400, api.MaxProConfig(), 2.9697999999999998),
        (200, 6, 0, api.MaxProConfig(continuous=False), 0.13008),
        (100, 150, 0, api.MaxProConfig(swap_iterations=1000), 3.44365),
        (
            50,
            200,
            50,
            api.MaxProConfig(continuous=False, swap_iterations=1),
            0.2829324,
        ),
    ],
)
def test_continuous_estimates_are_unchanged_for_spaces_including_log_scale(
    n_new: int,
    n_dim: int,
    n_existing: int,
    config: api.MaxProConfig,
    expected: float,
) -> None:
    linear = api.Space.from_parameters(
        [api.Continuous(f"x{i}", 0.0, 1.0) for i in range(n_dim)]
    )
    log_space = api.Space.from_parameters(
        [
            api.Continuous(f"x{i}", 1.0, 100.0, scale="log" if i == 0 else "linear")
            for i in range(n_dim)
        ]
    )
    by_dim = runtime.estimate_maxpro_seconds(
        n_new, n_dim, config, n_existing=n_existing
    )
    by_linear = runtime.estimate_maxpro_seconds(
        n_new, linear, config, n_existing=n_existing
    )
    by_log = runtime.estimate_maxpro_seconds(
        n_new, log_space, config, n_existing=n_existing
    )
    assert by_dim == expected
    assert by_linear == by_dim
    assert by_log == by_dim


def test_mixed_space_without_continuous_skips_refinement_and_advice() -> None:
    space = _mixed_space(0, 6, 3, 1)
    on = runtime.estimate_maxpro_seconds(500, space, api.MaxProConfig(continuous=True))
    off = runtime.estimate_maxpro_seconds(
        500, space, api.MaxProConfig(continuous=False)
    )
    assert on == off
    assert on > runtime.SLOW_THRESHOLD_SECONDS
    estimate = runtime.maxpro_slow_estimate(500, space, {"continuous": True})
    assert estimate == runtime.SlowEstimate(on, continuous=False)


def test_mixed_config_options_and_edge_cases() -> None:
    space = _mixed_space(6, 2, 1, 1)
    assert runtime.estimate_maxpro_seconds(1, space, api.MaxProConfig()) == 0.0
    assert (
        runtime.maxpro_slow_estimate(1, space, {"swap_iterations": 1_000_000}) is None
    )

    off = runtime.estimate_maxpro_seconds(
        200, space, api.MaxProConfig(continuous=False)
    )
    short = runtime.estimate_maxpro_seconds(
        200, space, api.MaxProConfig(max_iterations=50)
    )
    default = runtime.estimate_maxpro_seconds(200, space, api.MaxProConfig())
    long = runtime.estimate_maxpro_seconds(
        200, space, api.MaxProConfig(max_iterations=600)
    )
    assert 0 < off < short < default < long

    fewer_swaps = runtime.estimate_maxpro_seconds(
        200, space, api.MaxProConfig(swap_iterations=1000, continuous=False)
    )
    assert 0 < fewer_swaps < off

    assert runtime.maxpro_slow_estimate(200, space, {}) is None
    repeated = runtime.maxpro_slow_estimate(200, space, {}, repeats=3)
    assert repeated == runtime.SlowEstimate(3 * default, continuous=True)

    # A small finite space caps augmentation candidates by its capacity.
    small = api.Space.from_parameters(
        (
            api.Integer("i", 1, 5),
            api.Discrete("d", (0.0, 1.0, 2.0)),
            api.Boolean("b"),
        )
    )
    # Capacity is 5 * 3 * 2 = 30: 10 distinct existing points leave 20
    # candidates, fewer than the usual 100 for one new point (which is neither
    # annealed nor refined). Repeated existing points take up one combination
    # only, but each is still compared with.
    config = api.MaxProConfig(continuous=False)
    per_candidate = (
        runtime.MIXED_GREEDY_SECONDS * 11 * (3 + runtime.MIXED_GREEDY_DIM_OFFSET)
    )
    distinct = np.array([[i, d, 0.0] for i in range(1, 6) for d in (0.0, 2.0)])
    copies = np.tile([2.0, 1.0, 1.0], (10, 1))
    for points, candidates in ((None, 20), (distinct, 20), (copies, 29)):
        assert runtime.estimate_maxpro_seconds(
            1, small, config, n_existing=10, existing=points
        ) == pytest.approx(per_candidate * candidates)
    # The library rejects more points than the space has left.
    assert runtime.estimate_maxpro_seconds(30, small, config) > 0
    assert runtime.estimate_maxpro_seconds(31, small, config) == 0.0
    assert runtime.estimate_maxpro_seconds(21, small, config, n_existing=10) == 0.0


def _integer_space(n_dim: int, n_levels: int) -> api.Space:
    return api.Space.from_parameters(
        [api.Integer(f"i{index}", 1, n_levels) for index in range(n_dim)]
    )


@pytest.mark.parametrize(
    ("space", "n_new", "config", "measured"),
    [
        # A minimal swap budget leaves the full criterion evaluations, whose
        # cost is quadratic in the number of points.
        (_integer_space(5, 20), 3000, api.MaxProConfig(swap_iterations=1), 0.731),
        (_integer_space(5, 20), 10000, api.MaxProConfig(swap_iterations=1), 7.985),
        (
            _mixed_space(3, 2, 0, 0),
            5000,
            api.MaxProConfig(swap_iterations=10, max_iterations=1),
            7.241,
        ),
        # Most swaps repeat a row and are skipped in a (nearly) full space.
        (_integer_space(5, 4), 1024, api.MaxProConfig(), 0.431),
        (_integer_space(5, 4), 1000, api.MaxProConfig(), 0.394),
        (_integer_space(5, 4), 800, api.MaxProConfig(), 0.598),
        (_integer_space(5, 4), 500, api.MaxProConfig(), 0.778),
        (_mixed_space(0, 0, 0, 11), 1500, api.MaxProConfig(), 1.512),
        # Rows that differ only in the exchanged column trade places, which is
        # scored even in a full space, and common when one parameter has most
        # of the levels.
        (_integer_space(1, 4000), 4000, api.MaxProConfig(), 13.23),
        (
            api.Space.from_parameters((api.Integer("i", 1, 2000), api.Boolean("b"))),
            4000,
            api.MaxProConfig(),
            11.57,
        ),
    ],
)
def test_mixed_estimate_covers_small_budgets_and_full_spaces(
    space: api.Space, n_new: int, config: api.MaxProConfig, measured: float
) -> None:
    estimate = runtime.estimate_maxpro_seconds(n_new, space, config)
    assert measured / 3 < estimate < measured * 3


def test_repeated_existing_points_leave_more_candidates() -> None:
    space = api.Space.from_parameters(
        (*(api.Integer(f"i{i}", 0, 9) for i in range(4)), api.Boolean("b"))
    )
    # 20,000 copies of one point: measured 19.8 s, as 19,999 of the 20,000
    # combinations remain candidates.
    values = {"swap_iterations": 1}
    estimate = runtime.maxpro_slow_estimate(
        200, space, values, existing=np.tile([3.0, 1.0, 4.0, 1.0, 0.0], (20_000, 1))
    )
    assert estimate is not None
    assert 19.8 / 3 < estimate.seconds < 19.8 * 3


def _product(*levels: range) -> np.ndarray:
    grid = np.meshgrid(*levels, indexing="ij")
    return np.stack(grid, axis=-1).reshape(-1, len(levels)).astype(float)


@pytest.mark.parametrize(
    ("n_levels", "existing", "n_new", "measured"),
    [
        # The existing points leave one level of the last parameter free, so
        # new rows often differ in one column only and trade places ...
        ((700, 16), _product(range(1, 701), range(1, 16)), 700, 12.595),
        # ... and few combinations of the free level are taken.
        ((30, 30, 10), _product(*[range(1, 31)] * 2, range(1, 10)), 200, 2.801),
        ((5, 5, 5, 5, 4), _product(*[range(1, 6)] * 4, range(1, 4)), 300, 0.959),
        # As many existing points spread at random leave fewer swaps to score.
        (
            (700, 16),
            np.random.default_rng(1).permutation(_product(range(1, 701), range(1, 17)))[
                :10_500
            ],
            700,
            2.603,
        ),
    ],
)
def test_estimate_depends_on_the_combinations_left_by_existing_points(
    n_levels: tuple[int, ...], existing: np.ndarray, n_new: int, measured: float
) -> None:
    space = api.Space.from_parameters(
        [api.Integer(f"i{index}", 1, count) for index, count in enumerate(n_levels)]
    )
    config = api.MaxProConfig()
    estimate = runtime.estimate_maxpro_seconds(n_new, space, config, existing=existing)
    assert measured / 3 < estimate < measured * 3
    # The random proposals behind the estimate are fixed.
    assert estimate == runtime.estimate_maxpro_seconds(
        n_new, space, config, existing=existing
    )


def test_estimate_for_two_points_in_an_almost_full_space() -> None:
    def all_but(n_levels: int, *free: tuple[int, int]) -> np.ndarray:
        points = _product(*[range(1, n_levels + 1)] * 2)
        keep = [tuple(point) not in free for point in points]
        return np.asarray(points[keep])

    # Two of the three pairs of free combinations can trade places, and every
    # such swap evaluates the full criterion again: measured 8.999 s.
    slow = runtime.maxpro_slow_estimate(
        2,
        _integer_space(2, 100),
        {"swap_iterations": 10_000},
        existing=all_but(100, (1, 1), (1, 100), (100, 1)),
    )
    assert slow is not None
    assert 8.999 / 3 < slow.seconds < 8.999 * 3
    # The only pair cannot trade places, so no swap is scored: measured 0.148 s.
    fast = runtime.estimate_maxpro_seconds(
        2,
        _integer_space(2, 320),
        api.MaxProConfig(),
        existing=all_but(320, (1, 1), (320, 320)),
    )
    assert fast < 1


def test_scored_swap_share_matches_enumeration() -> None:
    # Three of the four points of a 2 x 2 space: two of the three pairs differ
    # in one column, trade places for that column and exchange equal values for
    # the other; the third pair would need both remaining points.
    share = runtime._scored_swap_share([2, 2], np.empty(0, dtype=np.int64), 3)
    assert share == pytest.approx(1 / 3, abs=0.02)


def test_estimate_of_huge_finite_designs() -> None:
    many_levels = _integer_space(60, 20)
    many_points = _integer_space(5, 20)
    config = api.MaxProConfig()
    for space, n_new in ((many_levels, 1000), (many_points, 200_000)):
        estimate = runtime.estimate_maxpro_seconds(n_new, space, config)
        assert estimate > runtime.SLOW_THRESHOLD_SECONDS
    # More existing rows than combinations are possible if rows are repeated.
    repeated = np.tile([1.0, 2.0], (110_000, 1))
    assert runtime.maxpro_slow_estimate(
        300, _integer_space(2, 20), {}, existing=repeated
    )


@pytest.mark.parametrize(
    ("counts", "n_new", "n_existing", "config", "measured"),
    [
        # Measured after the constants were set, to check that they generalize.
        ((2, 1, 1, 1), 1000, 0, api.MaxProConfig(), 28.526),
        ((30, 5, 3, 2), 100, 100, api.MaxProConfig(), 9.109),
        ((6, 2, 1, 1), 300, 0, api.MaxProConfig(max_iterations=1000), 17.349),
        ((6, 2, 1, 1), 300, 300, api.MaxProConfig(continuous=False), 5.251),
        ((6, 2, 1, 1), 200, 200, api.MaxProConfig(swap_iterations=500), 4.921),
        # Equal values skip many swaps when every parameter has two levels.
        ((0, 0, 0, 12), 300, 300, api.MaxProConfig(), 2.593),
        # The 8000 possible points limit the candidates of the greedy start.
        ((0, 3, 0, 0), 1000, 500, api.MaxProConfig(), 5.618),
    ],
)
def test_mixed_estimate_is_within_a_factor_of_three_of_new_measurements(
    counts: tuple[int, int, int, int],
    n_new: int,
    n_existing: int,
    config: api.MaxProConfig,
    measured: float,
) -> None:
    estimate = runtime.estimate_maxpro_seconds(
        n_new, _mixed_space(*counts), config, n_existing=n_existing
    )
    assert measured / 3 < estimate < measured * 3
