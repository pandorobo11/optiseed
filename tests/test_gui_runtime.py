"""Tests of the MaxPro runtime estimate shown as a GUI warning."""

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
    assert runtime.estimate_maxpro_seconds(1, 6, config, n_existing=50) == 0.0
    assert runtime.estimate_maxpro_seconds(1, 6, config) > 0.0


@pytest.mark.parametrize(
    ("n", "n_dim", "continuous", "measured"),
    [
        (200, 6, True, 0.29),
        (500, 6, True, 1.3),
        (1000, 6, True, 4.7),
        (200, 20, True, 0.97),
        (1000, 6, False, 2.5),
    ],
)
def test_estimate_is_within_a_factor_of_three_of_measurements(
    n: int, n_dim: int, continuous: bool, measured: float
) -> None:
    config = api.MaxProConfig(continuous=continuous)
    estimate = runtime.estimate_maxpro_seconds(n, n_dim, config)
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
    assert runtime.maxpro_warning(1000, 6, {}) is not None
    assert runtime.maxpro_warning(200, 6, {}) is None
    assert runtime.maxpro_warning(1000, 6, {"continuous": False}) is None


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
