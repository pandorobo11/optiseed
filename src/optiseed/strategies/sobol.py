"""Sobol' low-discrepancy sequence.

References
----------
Sobol', I. M. (1967). On the distribution of points in a cube and the
approximate evaluation of integrals. *USSR Computational Mathematics and
Mathematical Physics*, 7(4), 86-112.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
from scipy.stats import qmc

from optiseed.core.config import SobolConfig
from optiseed.core.space import Space


def sample_unit(
    n_samples: int, n_dim: int, config: SobolConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Return the first ``n_samples`` points of a Sobol' sequence.

    Parameters
    ----------
    n_samples : int
        Number of points (validated by the caller).
    n_dim : int
        Number of dimensions.
    config : SobolConfig
        ``scramble=True`` applies linear matrix scrambling and a digital random
        shift drawn from ``rng``; ``False`` gives the deterministic sequence,
        which starts at the origin.
    rng : numpy.random.Generator
        Source of randomness for scrambling.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` in ``[0, 1)``.

    Notes
    -----
    The balance properties of a Sobol' sequence hold only for prefixes whose
    length is a power of two; other ``n_samples`` give a valid but less
    uniform design. SciPy warns about this on every such call; the warning is
    suppressed here and documented instead, since ``n_samples`` is an
    explicit user choice.

    Examples
    --------
    >>> import numpy as np
    >>> sample_unit(2, 1, SobolConfig(scramble=False), np.random.default_rng(0))
    array([[0. ],
           [0.5]])
    """
    engine = qmc.Sobol(n_dim, scramble=config.scramble, rng=rng)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The balance properties of Sobol' points require",
            category=UserWarning,
        )
        return engine.random(n_samples)


def generate(
    n_samples: int, space: Space, config: SobolConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Generate a Sobol' design in ``space``.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Target search space.
    config : SobolConfig
        Method config.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.
    """
    return space.from_unit_cube(sample_unit(n_samples, space.n_dim, config, rng))
