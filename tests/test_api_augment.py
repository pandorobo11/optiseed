"""Tests of ``optiseed.augment``."""

import tracemalloc
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import optiseed
from optiseed import api

SPACE = api.Space(np.array([[-5.0, 5.0], [100.0, 200.0], [0.0, 1.0]]))
EXISTING = np.array([[-4.0, 120.0, 0.1], [0.0, 150.0, 0.5], [4.5, 199.0, 0.9]])
FAST_CONFIGS: dict[str, api.Config] = {
    "gfp": api.GFPConfig(candidate_ratio=5),
    "best-candidate": api.BestCandidateConfig(candidates_per_point=5),
    "maxpro": api.MaxProConfig(swap_iterations=100, max_iterations=30),
}


def test_augment_is_exported() -> None:
    assert optiseed.augment is api.augment
    assert optiseed.list_augment_methods() == ["gfp", "best-candidate", "maxpro"]


@pytest.mark.parametrize("method", api.list_augment_methods())
def test_existing_rows_are_kept_bit_for_bit(method: Any) -> None:
    design = api.augment(
        EXISTING, 5, SPACE, method, config=FAST_CONFIGS[method], seed=0
    )
    assert design.points.shape == (8, 3)
    assert design.n_existing == 3
    assert design.points[:3].tobytes() == EXISTING.tobytes()
    assert np.all(design.points >= SPACE.bounds[:, 0])
    assert np.all(design.points <= SPACE.bounds[:, 1])
    assert design.method == method
    assert design.config == FAST_CONFIGS[method]


def test_default_config_is_recorded() -> None:
    design = api.augment(EXISTING, 2, SPACE, "gfp", seed=1)
    assert design.config == api.GFPConfig()


def test_maxpro_automatic_budget_counts_only_new_points(tmp_path: Path) -> None:
    design = api.augment(
        EXISTING, 34, SPACE, "maxpro", config=api.MaxProConfig(continuous=False), seed=0
    )
    assert design.config == api.MaxProConfig(swap_iterations=1020, continuous=False)
    path = tmp_path / "augmented.json"
    api.save_design(design, path)
    loaded = api.load_design(path)
    assert loaded == design
    assert loaded.to_dict()["config"]["swap_iterations"] == 1020
    assert loaded == api.augment(
        loaded.points[: loaded.n_existing],
        loaded.n_samples - loaded.n_existing,
        loaded.space,
        loaded.method,
        config=loaded.config,
        seed=loaded.seed,
    )


def test_integer_existing_points_are_kept_as_float() -> None:
    space = api.Space(np.array([[0.0, 10.0], [0.0, 10.0]]))
    design = api.augment([[1, 2], [3, 4]], 2, space, "gfp", seed=0)
    assert design.points[:2].tolist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize("method", api.list_augment_methods())
def test_deterministic_per_seed(method: Any) -> None:
    config = FAST_CONFIGS[method]
    first = api.augment(EXISTING, 4, SPACE, method, config=config, seed=11)
    second = api.augment(EXISTING, 4, SPACE, method, config=config, seed=11)
    other = api.augment(EXISTING, 4, SPACE, method, config=config, seed=12)
    assert first == second
    assert not np.array_equal(first.points[3:], other.points[3:])


@pytest.mark.parametrize("method", api.list_augment_methods())
def test_regenerates_from_saved_design(tmp_path: Path, method: Any) -> None:
    design = api.augment(EXISTING, 4, SPACE, method, config=FAST_CONFIGS[method])
    path = tmp_path / "design.json"
    api.save_design(design, path)
    loaded = api.load_design(path)
    assert loaded == design
    again = api.augment(
        loaded.points[: loaded.n_existing],
        loaded.n_samples - loaded.n_existing,
        loaded.space,
        loaded.method,
        config=loaded.config,
        seed=loaded.seed,
    )
    assert again == design


def test_duplicate_existing_points_are_allowed() -> None:
    existing = np.array([[0.0, 150.0, 0.5]] * 3)
    for method in api.list_augment_methods():
        config = FAST_CONFIGS[method]
        design = api.augment(existing, 3, SPACE, method, config=config, seed=0)
        assert np.array_equal(design.points[:3], existing)
        report = api.evaluate_points(design.points[3:], space=SPACE)
        assert report.min_distance is not None
        assert report.min_distance > 0.0


def test_maxpro_augments_a_grid_whose_points_share_coordinates() -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
    grid = [[x, y] for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)]
    design = api.augment(grid, 4, space, "maxpro", seed=0)
    new = design.points[9:]
    # The new points avoid every grid coordinate and each other's.
    for column in range(2):
        values = new[:, column]
        assert len(set(values.tolist())) == 4
        assert not set(values.tolist()) & {0.0, 0.5, 1.0}


@pytest.mark.parametrize(
    ("method", "message"),
    [
        ("sobol", "same space, config and seed"),
        ("lhs", "Latin hypercube"),
    ],
)
def test_structured_methods_are_rejected(method: Any, message: str) -> None:
    with pytest.raises(ValueError, match="cannot augment") as info:
        api.augment(EXISTING, 2, SPACE, method)
    assert message in str(info.value)
    assert "'gfp', 'best-candidate', 'maxpro'" in str(info.value)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"method": "random"}, "unknown method"),
        ({"n_new": 0}, "n_new to be a positive integer"),
        ({"n_new": True}, "n_new to be an integer"),
        ({"n_new": 2.0}, "n_new to be an integer"),
        ({"space": [[0.0, 1.0]]}, "expected space to be a Space"),
        ({"existing": np.empty((0, 3))}, "invalid existing points: expected points"),
        ({"existing": EXISTING[:, :2]}, "invalid existing points: .*shape"),
        ({"existing": [1.0, 2.0, 3.0]}, "shape"),
        ({"existing": [[0.0, 150.0, np.nan]]}, "finite"),
        ({"existing": [[0.0, 250.0, 0.5]]}, "within bounds.*row 0, dimension 1"),
        ({"config": api.SobolConfig()}, "expected config of type GFPConfig"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**63}, "seed"),
    ],
)
def test_invalid_input_raises(kwargs: dict[str, Any], message: str) -> None:
    arguments: dict[str, Any] = {
        "existing": EXISTING,
        "n_new": 2,
        "space": SPACE,
        "method": "gfp",
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        api.augment(
            arguments.pop("existing"),
            arguments.pop("n_new"),
            arguments.pop("space"),
            arguments.pop("method"),
            **arguments,
        )


def test_sample_records_no_existing_points() -> None:
    assert api.sample(4, SPACE, "gfp", seed=0).n_existing == 0


@pytest.mark.parametrize("scramble", [True, False])
@pytest.mark.parametrize(("n_existing", "n_new"), [(8, 8), (5, 11), (1, 3)])
def test_sobol_designs_extend_by_resampling_with_the_same_seed(
    scramble: bool, n_existing: int, n_new: int
) -> None:
    # Documented alternative to augmenting a Sobol' design (docs/augment.rst).
    config = api.SobolConfig(scramble=scramble)
    for seed in (0, 1, 2**62):
        short = api.sample(n_existing, SPACE, "sobol", config=config, seed=seed)
        long = api.sample(n_existing + n_new, SPACE, "sobol", config=config, seed=seed)
        assert np.array_equal(long.points[:n_existing], short.points)


def _new_point_min_distance(unit: np.ndarray, n_existing: int) -> float:
    new = unit[n_existing:]
    gaps = np.linalg.norm(new[:, None, :] - unit[None, :, :], axis=2)
    gaps[:, n_existing:][np.diag_indices(new.shape[0])] = np.inf
    return float(gaps.min())


@pytest.mark.parametrize("method", api.list_augment_methods())
def test_new_points_are_better_spread_than_uniform_random_additions(
    method: Any,
) -> None:
    space = api.Space(np.array([[0.0, 1.0]] * 3))
    augmented, uniform = [], []
    for seed in range(8):
        rng = np.random.default_rng(1000 + seed)
        existing = rng.random((10, 3))
        design = api.augment(existing, 10, space, method, seed=seed)
        augmented.append(_new_point_min_distance(design.points, 10))
        random = np.concatenate((existing, rng.random((10, 3))))
        uniform.append(_new_point_min_distance(random, 10))
    assert np.mean(augmented) > 1.5 * np.mean(uniform)


# --- memory layout of the existing points ----------------------------------------


def _layouts(points: np.ndarray) -> dict[str, np.ndarray]:
    wide = np.zeros((points.shape[0] * 2, points.shape[1] * 3))
    wide[::2, ::3] = points
    return {
        "C": np.ascontiguousarray(points),
        "F": np.asfortranarray(points),
        "strided": wide[::2, ::3],
        "transposed": np.ascontiguousarray(points.T).T,
    }


@pytest.mark.parametrize("method", api.list_augment_methods())
@pytest.mark.parametrize("n_new", [1, 3])
def test_new_points_do_not_depend_on_memory_layout(method: Any, n_new: int) -> None:
    space = api.Space(np.array([[0.0, 1.0]] * 8))
    config = FAST_CONFIGS[method]
    for seed in range(3):
        points = np.random.default_rng(100 + seed).random((7, 8))
        designs = {
            name: api.augment(layout, n_new, space, method, config=config, seed=seed)
            for name, layout in _layouts(points).items()
        }
        reference = designs["C"]
        restored = api.Design.from_dict(reference.to_dict())
        again = api.augment(
            restored.points[:7], n_new, space, method, config=config, seed=seed
        )
        for design in (*designs.values(), again):
            assert design == reference
            assert np.array_equal(design.points, reference.points)


def test_maxpro_fortran_order_round_trip_with_default_config() -> None:
    # Reproduction of a review finding (8 dimensions, default config).
    space = api.Space(np.array([[0.0, 1.0]] * 8))
    existing = np.asfortranarray(np.random.default_rng(100).random((7, 8)))
    first = api.augment(existing, 1, space, "maxpro", seed=0)
    restored = api.Design.from_dict(first.to_dict())
    assert api.augment(restored.points[:7], 1, space, "maxpro", seed=0) == first


# --- seed reuse: new points never repeat existing points ---------------------------


def _assert_new_points_are_new(design: api.Design, *, maxpro: bool) -> None:
    existing = design.points[: design.n_existing]
    new = design.points[design.n_existing :]
    everything = np.concatenate((existing, new))
    for index, point in enumerate(new):
        others = np.delete(everything, design.n_existing + index, axis=0)
        assert not np.any(np.all(others == point, axis=1))
        if maxpro:
            assert not np.any(others == point)


@pytest.mark.parametrize(("n_existing", "n_new"), [(100, 1), (200, 2)])
def test_maxpro_reused_seed_does_not_repeat_existing_points(
    n_existing: int, n_new: int
) -> None:
    # The candidates of seed 0 are exactly the existing points.
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
    existing = np.random.default_rng(0).random((n_existing, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        design = api.augment(existing, n_new, space, "maxpro", seed=0)
    _assert_new_points_are_new(design, maxpro=True)


@pytest.mark.parametrize(
    ("method", "config"),
    [
        ("gfp", None),
        ("best-candidate", api.BestCandidateConfig(candidates_per_point=1)),
        ("maxpro", api.MaxProConfig(swap_iterations=20, max_iterations=5)),
    ],
)
def test_repeated_single_point_augment_with_one_seed_stays_distinct(
    method: Any, config: api.Config | None
) -> None:
    space = api.Space(np.array([[0.0, 1.0], [0.0, 1.0]]))
    points = np.random.default_rng(5).random((1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(15):
            design = api.augment(points, 1, space, method, config=config, seed=0)
            _assert_new_points_are_new(design, maxpro=method == "maxpro")
            points = design.points
    assert np.unique(points, axis=0).shape[0] == 16


# --- rounding in the unit cube mapping ----------------------------------------------

AUGMENT_CASES: list[tuple[Any, api.Config | None]] = [
    ("gfp", None),
    ("best-candidate", api.BestCandidateConfig(candidates_per_point=1)),
    ("maxpro", None),
]


def test_maxpro_new_point_is_not_an_existing_point_after_scaling() -> None:
    # Reproduction of a review finding: a candidate distinct from x[4] in the
    # unit cube mapped back to exactly x[4].
    space = api.Space(np.array([[1.0, 2.0]] * 2))
    existing = space.from_unit_cube(np.random.default_rng(0).random((100, 2)))
    design = api.augment(existing, 1, space, "maxpro", seed=0)
    assert not np.array_equal(design.points[-1], existing[4])
    _assert_new_points_are_new(design, maxpro=True)


@pytest.mark.parametrize("bounds", [[[1, 2]] * 2, [[-3.7, 11.1]] * 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n_existing", [10, 100])
@pytest.mark.parametrize(("method", "config"), AUGMENT_CASES)
def test_new_points_are_new_in_space_coordinates_with_reused_seed(
    bounds: list[list[float]],
    seed: int,
    n_existing: int,
    method: Any,
    config: api.Config | None,
) -> None:
    # The candidates of the seed are the unit-cube draws behind the existing
    # points, which differ from them only by the rounding of the mapping.
    space = api.Space(np.array(bounds, dtype=np.float64))
    unit = np.random.default_rng(seed).random((n_existing, space.n_dim))
    existing = space.from_unit_cube(unit)
    n_new = 1 if method == "maxpro" else 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        design = api.augment(existing, n_new, space, method, config=config, seed=seed)
    _assert_new_points_are_new(design, maxpro=method == "maxpro")


@pytest.mark.parametrize("bounds", [[[1, 2]] * 2, [[-3.7, 11.1]] * 3])
@pytest.mark.parametrize(("method", "config"), AUGMENT_CASES)
def test_repeated_single_point_augment_stays_distinct_in_space_coordinates(
    bounds: list[list[float]], method: Any, config: api.Config | None
) -> None:
    space = api.Space(np.array(bounds, dtype=np.float64))
    points = space.from_unit_cube(np.random.default_rng(5).random((1, space.n_dim)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(15):
            design = api.augment(points, 1, space, method, config=config, seed=1)
            _assert_new_points_are_new(design, maxpro=method == "maxpro")
            points = design.points
    assert np.unique(points, axis=0).shape[0] == 16


def test_maxpro_refinement_near_a_subnormal_coordinate_does_not_warn() -> None:
    # Reproduction of a review finding: the gradient overflowed next to 1e-310.
    space = api.Space(np.array([[0.0, 1.0]]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        design = api.augment([[1e-310], [0.49], [1.0]], 1, space, "maxpro", seed=0)
    _assert_new_points_are_new(design, maxpro=True)


# --- memory ------------------------------------------------------------------------


def test_maxpro_augment_memory_grows_with_new_points_not_all_pairs() -> None:
    # All pairs of 2005 points in 8 dimensions would need 2005**2 * 8 * 8 bytes
    # (~245 MiB) for the difference tensor; only new-point pairs are stored.
    space = api.Space(np.array([[0.0, 1.0]] * 8))
    existing = np.random.default_rng(1).random((2000, 8))
    config = api.MaxProConfig(swap_iterations=20, max_iterations=3)
    tracemalloc.start()
    try:
        api.augment(existing, 5, space, "maxpro", config=config, seed=0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16 * 2**20
