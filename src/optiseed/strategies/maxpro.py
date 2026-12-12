"""Maximum projection (MaxPro) designs.

The design minimizes the MaxPro criterion ``psi`` (see
:mod:`optiseed.metrics.maxpro`) in two stages, following Section 3 of Joseph,
Gul and Ba (2015):

1. Simulated annealing over Latin hypercubes: starting from a scrambled Latin
   hypercube, two entries of a random column are swapped, which keeps the
   Latin property. The best design seen (including the initial one) is kept.
2. Optional continuous refinement of ``log(psi)`` with L-BFGS-B on
   ``[0, 1]^(n * p)``. The result is used only when it improves ``psi``.

:func:`augment_unit` extends an existing point set with the same two stages
applied to the new points only, started from a greedy candidate selection.

References
----------
Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371-380.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import qmc

from optiseed.core.config import MaxProConfig
from optiseed.core.space import Space
from optiseed.metrics.maxpro import (
    augment_log_sum,
    augment_pair_count,
    free_log_products,
    log_maxpro_augment_criterion,
    log_maxpro_augment_value_and_gradient,
    log_maxpro_criterion,
    log_maxpro_value_and_gradient,
)
from optiseed.strategies._candidates import (
    CandidateSampler,
    draw_candidates,
    uniform_candidates,
)
from optiseed.strategies._greedy import (
    OutputCoordinates,
    identity_output,
    maxpro_greedy_augment,
    shares_coordinate,
)

INITIAL_TEMPERATURE: Final[float] = 5e-2
"""Annealing temperature of the first swap, in units of ``log(psi)``."""

FINAL_TEMPERATURE: Final[float] = 5e-4
"""Annealing temperature of the last swap, in units of ``log(psi)``."""

AUGMENT_CANDIDATE_RATIO: Final[int] = 100
"""Uniform candidates per new point for the greedy start of :func:`augment_unit`.

It is fixed (not a :class:`~optiseed.core.config.MaxProConfig` field). The
greedy start costs ``O(AUGMENT_CANDIDATE_RATIO * n_new * (n_existing + n_new)
* n_dim)`` time and ``O(AUGMENT_CANDIDATE_RATIO * n_new * n_dim)`` memory.
"""

_INFEASIBLE_LOG_PSI: Final[float] = 1e6
# Finite stand-in for log(psi) = inf in stage 2. Any finite log(psi) of points
# in [0, 1] is far below this (squared differences are >= ~1e-308, so
# log(psi) <= ~710 + log(n^2)), so L-BFGS-B's line search simply backtracks
# from steps that project two points onto the same face of the cube. Passing
# inf instead makes SciPy stop at the starting point.


def annealing_temperature(iteration: int, iterations: int) -> float:
    """Return the temperature of swap ``iteration`` (0-based).

    The schedule is geometric from :data:`INITIAL_TEMPERATURE` to
    :data:`FINAL_TEMPERATURE`. Because the objective is ``log(psi)``, a swap
    that makes ``psi`` worse by a factor ``1 + r`` (small ``r``) is accepted
    with probability about ``exp(-r / T)``: at the start a 5 % worse swap is
    accepted with probability ``exp(-1)``, at the end almost never.

    Parameters
    ----------
    iteration : int
        Swap index, ``0 <= iteration < iterations``.
    iterations : int
        Total number of swaps.

    Returns
    -------
    float
        The temperature.

    Examples
    --------
    >>> annealing_temperature(0, 10) == INITIAL_TEMPERATURE
    True
    >>> annealing_temperature(9, 10) == FINAL_TEMPERATURE
    True
    """
    if iterations <= 1:
        return INITIAL_TEMPERATURE
    fraction = iteration / (iterations - 1)
    ratio = FINAL_TEMPERATURE / INITIAL_TEMPERATURE
    return float(INITIAL_TEMPERATURE * ratio**fraction)


def anneal_swaps(
    points: npt.NDArray[np.float64],
    iterations: int,
    rng: np.random.Generator,
    *,
    n_fixed: int = 0,
) -> npt.NDArray[np.float64]:
    """Run stage 1: simulated annealing of column swaps on a Latin hypercube.

    Each iteration picks a random column and two distinct random rows, swaps
    the two entries, and accepts the swap when ``log(psi)`` does not increase,
    or otherwise with probability ``exp(-increase / T)`` where ``T`` follows
    :func:`annealing_temperature`. A swap changes only the pair terms that
    involve the two rows, so the pairwise log products are updated in
    ``O(n)`` and the criterion re-evaluated with one log-sum-exp.

    Parameters
    ----------
    points : numpy.ndarray
        Initial design of shape ``(n_samples, n_dim)`` with at least two free
        rows, whose values are distinct in every column.
    iterations : int
        Number of swaps to attempt.
    rng : numpy.random.Generator
        Source of randomness.
    n_fixed : int, optional
        Number of leading rows that are held fixed (for augmentation). Swaps
        are made only between the remaining rows, and the criterion leaves
        out the pairs of two fixed rows (see
        :func:`~optiseed.metrics.maxpro.log_maxpro_augment_criterion`). The
        memory is then ``O(n_free * n_samples)``.

    Returns
    -------
    numpy.ndarray
        The best design seen, never worse than ``points`` in ``psi``; the
        fixed rows are unchanged.

    Examples
    --------
    >>> import numpy as np
    >>> start = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    >>> best = anneal_swaps(start, 50, np.random.default_rng(0))
    >>> bool(log_maxpro_criterion(best) <= log_maxpro_criterion(start))
    True
    """
    if n_fixed > 0:
        return _anneal_augment(points, iterations, rng, n_fixed)
    design = points.copy()
    n_samples, n_dim = design.shape
    # log_products[i, j] = sum_k 2 log|x_ik - x_jk| (not log of the square,
    # which underflows for tiny gaps); the diagonal is +inf so that it
    # contributes exp(-inf) = 0 to the log-sum-exp over all entries.
    differences = design[:, np.newaxis, :] - design[np.newaxis, :, :]
    with np.errstate(divide="ignore"):
        log_products = 2.0 * np.sum(np.log(np.abs(differences)), axis=2)
    np.fill_diagonal(log_products, np.inf)
    # Every pair appears twice in the full matrix.
    normalizer = math.log(n_samples * (n_samples - 1))

    def log_psi() -> float:
        return float((logsumexp(-log_products) - normalizer) / n_dim)

    initial_value = log_psi()
    current_value = initial_value
    best_value = initial_value
    best_design = design.copy()
    for iteration in range(iterations):
        temperature = annealing_temperature(iteration, iterations)
        column_index = int(rng.integers(n_dim))
        row_a, row_b = (int(row) for row in rng.choice(n_samples, 2, replace=False))
        column = design[:, column_index]
        with np.errstate(divide="ignore"):
            delta = 2.0 * (
                np.log(np.abs(column[row_b] - column))
                - np.log(np.abs(column[row_a] - column))
            )
        delta[[row_a, row_b]] = 0.0
        saved_a = log_products[row_a].copy()
        saved_b = log_products[row_b].copy()
        _set_row(log_products, row_a, saved_a + delta)
        _set_row(log_products, row_b, saved_b - delta)
        candidate_value = log_psi()
        increase = candidate_value - current_value
        if increase <= 0.0 or rng.random() < math.exp(-increase / temperature):
            column[[row_a, row_b]] = column[[row_b, row_a]]
            current_value = candidate_value
            if current_value < best_value:
                best_value = current_value
                best_design = design.copy()
        else:
            _set_row(log_products, row_a, saved_a)
            _set_row(log_products, row_b, saved_b)
    # Guard against rounding drift of the incremental updates.
    exact_best = log_maxpro_criterion(best_design)
    return best_design if exact_best <= log_maxpro_criterion(points) else points.copy()


def _anneal_augment(
    points: npt.NDArray[np.float64],
    iterations: int,
    rng: np.random.Generator,
    n_fixed: int,
) -> npt.NDArray[np.float64]:
    """Run :func:`anneal_swaps` with fixed rows on the free-row pair block.

    Only the ``(n_free, n_samples)`` log products of the pairs that involve a
    free row are kept (see
    :func:`~optiseed.metrics.maxpro.free_log_products`), so the memory is
    ``O(n_free * n_samples)``. The random draws and the acceptance rule are
    those of :func:`anneal_swaps`.
    """
    design = points.copy()
    n_samples, n_dim = design.shape
    fixed = design[:n_fixed]
    # log_products[i, j]: free row n_fixed + i with row j; +inf for j = n_fixed + i.
    log_products = free_log_products(fixed, design[n_fixed:])
    normalizer = math.log(augment_pair_count(n_fixed, n_samples - n_fixed))

    def log_psi() -> float:
        if np.any(np.isneginf(log_products)):
            return math.inf
        return float((augment_log_sum(log_products, n_fixed) - normalizer) / n_dim)

    initial_value = log_psi()
    current_value = initial_value
    best_value = initial_value
    best_design = design.copy()
    for iteration in range(iterations):
        temperature = annealing_temperature(iteration, iterations)
        column_index = int(rng.integers(n_dim))
        row_a, row_b = (
            n_fixed + int(row) for row in rng.choice(n_samples - n_fixed, 2, False)
        )
        column = design[:, column_index]
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = 2.0 * (
                np.log(np.abs(column[row_b] - column))
                - np.log(np.abs(column[row_a] - column))
            )
        delta[[row_a, row_b]] = 0.0
        free_a, free_b = row_a - n_fixed, row_b - n_fixed
        saved_a = log_products[free_a].copy()
        saved_b = log_products[free_b].copy()
        _set_free_row(log_products, n_fixed, free_a, saved_a + delta)
        _set_free_row(log_products, n_fixed, free_b, saved_b - delta)
        candidate_value = log_psi()
        increase = candidate_value - current_value
        if increase <= 0.0 or rng.random() < math.exp(-increase / temperature):
            column[[row_a, row_b]] = column[[row_b, row_a]]
            current_value = candidate_value
            if current_value < best_value:
                best_value = current_value
                best_design = design.copy()
        else:
            _set_free_row(log_products, n_fixed, free_a, saved_a)
            _set_free_row(log_products, n_fixed, free_b, saved_b)
    # Guard against rounding drift of the incremental updates.
    exact_best = log_maxpro_augment_criterion(fixed, best_design[n_fixed:])
    if exact_best <= log_maxpro_augment_criterion(fixed, points[n_fixed:]):
        return best_design
    return points.copy()


def refine_continuous(
    points: npt.NDArray[np.float64], max_iterations: int, *, n_fixed: int = 0
) -> npt.NDArray[np.float64]:
    """Run stage 2: L-BFGS-B minimization of ``log(psi)`` on the unit cube.

    Parameters
    ----------
    points : numpy.ndarray
        Starting design of shape ``(n_samples, n_dim)``, ``n_samples >= 2``,
        in ``[0, 1]``.
    max_iterations : int
        Maximum number of L-BFGS-B iterations.
    n_fixed : int, optional
        Number of leading rows that are held fixed (for augmentation). Only
        the remaining rows are optimized, and the criterion leaves out the
        pairs of two fixed rows (memory ``O(n_free * n_samples)``).

    Returns
    -------
    numpy.ndarray
        The optimized design if it has a strictly smaller ``psi`` than
        ``points``, otherwise a copy of ``points``. Non-convergence is not an
        error. The fixed rows are copied unchanged.

    Examples
    --------
    >>> import numpy as np
    >>> start = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    >>> refined = refine_continuous(start, 50)
    >>> bool(log_maxpro_criterion(refined) <= log_maxpro_criterion(start))
    True
    """
    if n_fixed > 0:
        return _refine_augment(points, max_iterations, n_fixed)
    shape = points.shape

    def objective(
        flat: npt.NDArray[np.float64],
    ) -> tuple[float, npt.NDArray[np.float64]]:
        value, gradient = log_maxpro_value_and_gradient(flat.reshape(shape))
        if math.isinf(value):
            return _INFEASIBLE_LOG_PSI, gradient.ravel()
        return value, gradient.ravel()

    result = minimize(
        objective,
        points.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * points.size,
        options={"maxiter": max_iterations},
    )
    candidate = np.clip(np.asarray(result.x, dtype=np.float64).reshape(shape), 0, 1)
    if log_maxpro_criterion(candidate) < log_maxpro_criterion(points):
        return candidate
    return points.copy()


def _refine_augment(
    points: npt.NDArray[np.float64], max_iterations: int, n_fixed: int
) -> npt.NDArray[np.float64]:
    """Run :func:`refine_continuous` on the free rows with memory ``O(n_free * n)``."""
    fixed = points[:n_fixed]
    free_start = points[n_fixed:]

    def objective(
        flat: npt.NDArray[np.float64],
    ) -> tuple[float, npt.NDArray[np.float64]]:
        # A free coordinate within a subnormal distance of another point can
        # overflow the gradient; such trials count as infeasible.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            value, gradient = log_maxpro_augment_value_and_gradient(
                fixed, flat.reshape(free_start.shape)
            )
        if not (math.isfinite(value) and np.all(np.isfinite(gradient))):
            return _INFEASIBLE_LOG_PSI, np.zeros(free_start.size)
        return value, gradient.ravel()

    result = minimize(
        objective,
        free_start.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * free_start.size,
        options={"maxiter": max_iterations},
    )
    free = np.clip(
        np.asarray(result.x, dtype=np.float64).reshape(free_start.shape), 0, 1
    )
    if log_maxpro_augment_criterion(fixed, free) < log_maxpro_augment_criterion(
        fixed, free_start
    ):
        return np.concatenate((fixed, free))
    return points.copy()


def sample_unit(
    n_samples: int, n_dim: int, config: MaxProConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Return a MaxPro design in the unit cube.

    Parameters
    ----------
    n_samples : int
        Number of points. With ``n_samples = 1`` the criterion is undefined
        and the initial Latin hypercube point is returned without optimizing.
    n_dim : int
        Number of dimensions.
    config : MaxProConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness for the initial Latin hypercube and annealing.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` in ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> config = MaxProConfig(swap_iterations=20, max_iterations=10)
    >>> sample_unit(4, 2, config, np.random.default_rng(0)).shape
    (4, 2)
    """
    design = initial_design(n_samples, n_dim, rng)
    if n_samples == 1:
        return design
    design = anneal_swaps(design, config.swap_iterations, rng)
    if config.continuous:
        design = refine_continuous(design, config.max_iterations)
    return design


def augment_unit(
    existing: npt.NDArray[np.float64],
    n_new: int,
    config: MaxProConfig,
    rng: np.random.Generator,
    output: OutputCoordinates | None = None,
    *,
    candidate_sampler: CandidateSampler = uniform_candidates,
) -> npt.NDArray[np.float64]:
    """Return ``n_new`` points that extend ``existing`` by the MaxPro criterion.

    The objective is ``psi`` of the combined set with the pairs of two
    existing points left out: those pairs do not depend on the new points,
    and leaving them out keeps the objective finite when existing points
    share a coordinate. The new points are found in three steps:

    0. Greedy start: :data:`AUGMENT_CANDIDATE_RATIO` ``* n_new`` uniform
       candidates are drawn and selected one by one with
       :func:`~optiseed.strategies._greedy.maxpro_greedy_augment`, the
       sequential rule of ``MaxProAugment`` in the R package ``MaxPro``.
    1. Stage 1 (when ``n_new >= 2``): :func:`anneal_swaps` with
       ``config.swap_iterations`` swaps between new points only.
    2. Stage 2 (when ``config.continuous``): :func:`refine_continuous` with
       ``config.max_iterations`` on the new points only.

    As in :func:`sample_unit`, stage 1 never returns a worse design and the
    stage 2 result is used only when it improves the objective. No new point
    shares a coordinate with an existing point or another new point, in the
    unit cube or in the coordinates of ``output``: the greedy start excludes
    such candidates, the swaps of stage 1 only permute the values of each
    column among the new points, and a stage 2 result that would share a
    coordinate after mapping to ``output`` is discarded.

    Parameters
    ----------
    existing : numpy.ndarray
        Existing points in the unit cube, shape ``(n_existing, n_dim)`` with
        ``n_existing >= 1``.
    n_new : int
        Number of points to add.
    config : MaxProConfig
        Method config; the fields have the same meaning as for
        :func:`sample_unit`.
    rng : numpy.random.Generator
        Source of randomness for the candidates and the annealing.
    output : OutputCoordinates, optional
        The coordinates in which the new points are returned. By default the
        unit cube.
    candidate_sampler : CandidateSampler, optional
        Replaces the uniform candidate generator (useful for testing).

    Returns
    -------
    numpy.ndarray
        The new points only, shape ``(n_new, n_dim)`` in ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> existing = np.array([[0.1, 0.2], [0.8, 0.7]])
    >>> config = MaxProConfig(swap_iterations=20, max_iterations=10)
    >>> augment_unit(existing, 3, config, np.random.default_rng(0)).shape
    (3, 2)
    """
    n_existing, n_dim = existing.shape

    def draw(count: int) -> npt.NDArray[np.float64]:
        return draw_candidates(candidate_sampler, count, n_dim, rng)

    mapping = identity_output(existing) if output is None else output
    start = maxpro_greedy_augment(
        existing, n_new, draw, AUGMENT_CANDIDATE_RATIO, output=mapping
    )
    design = np.concatenate((existing, start))
    if n_new >= 2:
        design = anneal_swaps(design, config.swap_iterations, rng, n_fixed=n_existing)
    if config.continuous:
        refined = refine_continuous(design, config.max_iterations, n_fixed=n_existing)
        if not shares_coordinate(
            mapping.decode(refined[n_existing:]), mapping.existing
        ):
            design = refined
    return design[n_existing:]


def initial_design(
    n_samples: int, n_dim: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Return the scrambled, unoptimized Latin hypercube that stage 1 starts from.

    Parameters
    ----------
    n_samples : int
        Number of points.
    n_dim : int
        Number of dimensions.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` in ``[0, 1)``.

    Examples
    --------
    >>> import numpy as np
    >>> initial_design(3, 2, np.random.default_rng(0)).shape
    (3, 2)
    """
    engine = qmc.LatinHypercube(n_dim, scramble=True, optimization=None, rng=rng)
    return engine.random(n_samples)


def generate(
    n_samples: int, space: Space, config: MaxProConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Generate a MaxPro design in ``space``.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Target search space.
    config : MaxProConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    """
    return space.from_unit_cube(sample_unit(n_samples, space.n_dim, config, rng))


def _set_row(
    matrix: npt.NDArray[np.float64], index: int, row: npt.NDArray[np.float64]
) -> None:
    matrix[index] = row
    matrix[:, index] = row


def _set_free_row(
    log_products: npt.NDArray[np.float64],
    n_fixed: int,
    index: int,
    row: npt.NDArray[np.float64],
) -> None:
    log_products[index] = row
    log_products[:, n_fixed + index] = row[n_fixed:]
