"""Maximum projection (MaxPro) designs.

The design minimizes the MaxPro criterion ``psi`` (see
:mod:`optiseed.metrics.maxpro`) in two stages, following Section 3 of Joseph,
Gul and Ba (2015):

1. Simulated annealing over Latin hypercubes: starting from a scrambled Latin
   hypercube, two entries of a random column are swapped, which keeps the
   Latin property. The best design seen (including the initial one) is kept.
2. Optional continuous refinement of ``log(psi)`` with L-BFGS-B on
   ``[0, 1]^(n * p)``. The result is used only when it improves ``psi``.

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
from optiseed.metrics.maxpro import log_maxpro_criterion, log_maxpro_value_and_gradient

INITIAL_TEMPERATURE: Final[float] = 5e-2
"""Annealing temperature of the first swap, in units of ``log(psi)``."""

FINAL_TEMPERATURE: Final[float] = 5e-4
"""Annealing temperature of the last swap, in units of ``log(psi)``."""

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
    points: npt.NDArray[np.float64], iterations: int, rng: np.random.Generator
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
        Initial design of shape ``(n_samples, n_dim)``, ``n_samples >= 2``,
        with distinct values in every column.
    iterations : int
        Number of swaps to attempt.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        The best design seen, never worse than ``points`` in ``psi``.

    Examples
    --------
    >>> import numpy as np
    >>> start = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    >>> best = anneal_swaps(start, 50, np.random.default_rng(0))
    >>> bool(log_maxpro_criterion(best) <= log_maxpro_criterion(start))
    True
    """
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


def refine_continuous(
    points: npt.NDArray[np.float64], max_iterations: int
) -> npt.NDArray[np.float64]:
    """Run stage 2: L-BFGS-B minimization of ``log(psi)`` on the unit cube.

    Parameters
    ----------
    points : numpy.ndarray
        Starting design of shape ``(n_samples, n_dim)``, ``n_samples >= 2``,
        in ``[0, 1]``.
    max_iterations : int
        Maximum number of L-BFGS-B iterations.

    Returns
    -------
    numpy.ndarray
        The optimized design if it has a strictly smaller ``psi`` than
        ``points``, otherwise a copy of ``points``. Non-convergence is not an
        error.

    Examples
    --------
    >>> import numpy as np
    >>> start = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    >>> refined = refine_continuous(start, 50)
    >>> bool(log_maxpro_criterion(refined) <= log_maxpro_criterion(start))
    True
    """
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
