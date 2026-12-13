"""Tests of the MaxPro runtime estimate shown as a GUI warning."""

import doctest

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
    assert runtime.maxpro_warning(1, 6, {"swap_iterations": 1_000_000}) is None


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
    assert runtime.maxpro_warning(1000, 6, values, threshold=seconds) is None
    message = runtime.maxpro_warning(1000, 6, values, threshold=seconds * 0.999)
    assert message is not None
    assert runtime.format_seconds(seconds) in message
    assert "varies by machine" in message
    assert "turn off continuous" in message


def test_default_threshold() -> None:
    assert runtime.maxpro_warning(1000, 6, {}) is None
    assert runtime.maxpro_warning(1500, 6, {}) is not None
    assert runtime.maxpro_warning(200, 6, {}) is None
    assert runtime.maxpro_warning(1500, 6, {"continuous": False}) is None


def test_warning_without_continuous_suggests_fewer_points() -> None:
    message = runtime.maxpro_warning(3000, 6, {"continuous": False})
    assert message is not None
    assert "continuous" not in message
    assert "reduce the number of points" in message


def test_invalid_config_values_give_no_warning() -> None:
    assert runtime.maxpro_warning(5000, 6, {"max_iterations": 0}) is None


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.2, "about 1 s"),
        (6.4, "about 6 s"),
        (89.0, "about 89 s"),
        (200.0, "about 3 min"),
    ],
)
def test_format_seconds(seconds: float, text: str) -> None:
    assert runtime.format_seconds(seconds) == text


def test_repeats_multiply_the_estimate() -> None:
    seconds = runtime.estimate_maxpro_seconds(500, 6, api.MaxProConfig())
    assert seconds < runtime.SLOW_THRESHOLD_SECONDS < 5 * seconds
    assert runtime.maxpro_warning(500, 6, {}) is None
    message = runtime.maxpro_warning(500, 6, {}, repeats=5)
    assert message is not None
    assert runtime.format_seconds(5 * seconds) in message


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


def test_slow_estimate_matches_warning() -> None:
    assert runtime.maxpro_slow_estimate(200, 6, {}) is None
    assert runtime.maxpro_slow_estimate(1500, 6, {"max_iterations": 0}) is None
    estimate = runtime.maxpro_slow_estimate(1500, 6, {})
    assert estimate is not None and estimate.continuous
    assert estimate.seconds == runtime.estimate_maxpro_seconds(
        1500, 6, api.MaxProConfig()
    )
    message = runtime.maxpro_warning(1500, 6, {})
    assert message is not None
    assert runtime.format_seconds(estimate.seconds) in message
    slow = runtime.maxpro_slow_estimate(3000, 6, {"continuous": False}, repeats=2)
    assert slow is not None and not slow.continuous


def test_module_doctests_pass() -> None:
    result = doctest.testmod(runtime)
    assert result.attempted > 0
    assert result.failed == 0
