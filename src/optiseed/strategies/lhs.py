"""Latin hypercube sampling, optionally optimized for centered discrepancy.

References
----------
McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). Comparison of three
methods for selecting values of input variables in the analysis of output from
a computer code. *Technometrics*, 21(2), 239-245.

Damblin, G., Couplet, M., & Iooss, B. (2013). Numerical studies of
space-filling designs: optimization of Latin Hypercube Samples and
subprojection properties. *Journal of Simulation*, 7(4), 276-289.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core.config import LHSConfig
from optiseed.core.space import Space


def sample_unit(
    n_samples: int, n_dim: int, config: LHSConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Return a Latin hypercube sample in the unit cube.

    Delegates to :class:`scipy.stats.qmc.LatinHypercube`. With
    ``optimization="random-cd"``, SciPy swaps pairs of coordinates within a
    column while the centered discrepancy decreases.

    Parameters
    ----------
    n_samples : int
        Number of points; each dimension is split into ``n_samples`` cells.
    n_dim : int
        Number of dimensions.
    config : LHSConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` with exactly one point per cell
        in every dimension.

    Examples
    --------
    >>> import numpy as np
    >>> points = sample_unit(
    ...     4, 1, LHSConfig(optimization=None, scramble=False),
    ...     np.random.default_rng(0),
    ... )
    >>> sorted(points[:, 0].tolist())
    [0.125, 0.375, 0.625, 0.875]
    """
    engine = qmc.LatinHypercube(
        n_dim,
        scramble=config.scramble,
        optimization=config.optimization,
        rng=rng,
    )
    return engine.random(n_samples)


def generate(
    n_samples: int, space: Space, config: LHSConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Generate a Latin hypercube design in ``space``.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Target search space.
    config : LHSConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    """
    return space.from_unit_cube(sample_unit(n_samples, space.n_dim, config, rng))
