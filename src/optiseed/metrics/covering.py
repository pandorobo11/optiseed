r"""Covering radius (fill distance) of a point set in the unit cube.

The covering radius of a design :math:`D = \{p_1, \dots, p_n\}` is

.. math::

    h(D) = \max_{x \in [0, 1]^d} \min_{1 \le i \le n} \lVert x - p_i \rVert_2,

the radius of the largest empty ball centred in the cube, also called the fill
distance or the minimax-distance criterion (Johnson, Moore and Ylvisaker,
1990; Pronzato and Müller, 2012). Lower is better.

The maximum over the whole cube has no cheap closed form, so
:func:`covering_radius` evaluates the inner minimum on a fixed, deterministic
probe set and returns the largest value. Because every probe lies in the cube,
the result is a lower bound of :math:`h(D)`. Its accuracy degrades as the
dimension grows: a fixed number of probes covers a high-dimensional cube ever
more sparsely, so the gap to the true covering radius widens.

References
----------
Johnson, M. E., Moore, L. M., & Ylvisaker, D. (1990). Minimax and maximin
distance designs. *Journal of Statistical Planning and Inference*, 26(2),
131-148.

Pronzato, L., & Müller, W. G. (2012). Design of computer experiments: space
filling and beyond. *Statistics and Computing*, 22(3), 681-701.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from scipy.stats import qmc

from optiseed.core.validation import validate_unit_points

PROBE_LOG2_COUNT: Final[int] = 14
"""Base-2 logarithm of the number of Sobol' probe points (``2**14 = 16384``)."""

MAX_CORNER_DIM: Final[int] = 10
"""Largest dimension whose ``2**n_dim`` cube corners are added to the probes.

Corners are often where the largest empty ball lies. Up to ten dimensions
they add at most 1024 probes; above that they are omitted.
"""


def covering_radius(points: npt.ArrayLike) -> float:
    """Return a lower-bound estimate of the covering radius in the unit cube.

    The estimate is the largest Euclidean distance from a probe point to its
    nearest design point. The probes are the first ``2**PROBE_LOG2_COUNT``
    points of the unscrambled Sobol' sequence in ``n_dim`` dimensions plus,
    when ``n_dim <= MAX_CORNER_DIM``, the ``2**n_dim`` corners of the cube.
    The probe set depends only on ``n_dim``, so the result is deterministic.

    Parameters
    ----------
    points : array_like
        Points of shape ``(n_samples, n_dim)`` with values in ``[0, 1]`` and
        ``n_samples >= 1``.

    Returns
    -------
    float
        Estimated covering radius (lower is better). It never exceeds the
        true covering radius; the gap grows with ``n_dim``.

    Raises
    ------
    ValueError
        If ``points`` is not a valid unit-cube point set.

    Examples
    --------
    >>> covering_radius([[0.25], [0.75]])
    0.25
    >>> round(covering_radius([[0.5, 0.5]]), 12)
    0.707106781187
    """
    unit = validate_unit_points(points)
    probes = _probes(unit.shape[1])
    distances, _ = KDTree(unit).query(probes)
    return float(np.max(distances))


def _probes(n_dim: int) -> npt.NDArray[np.float64]:
    sobol = qmc.Sobol(n_dim, scramble=False).random_base2(PROBE_LOG2_COUNT)
    if n_dim > MAX_CORNER_DIM:
        return sobol
    corners = ((np.arange(2**n_dim)[:, np.newaxis] >> np.arange(n_dim)) & 1).astype(
        np.float64
    )
    return np.vstack([sobol, corners])
