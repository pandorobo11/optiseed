"""Seed resolution and random number generator construction.

Every sampling call derives all randomness (scrambling, candidate draws,
annealing) from a single :class:`numpy.random.Generator` backed by
:class:`numpy.random.PCG64` and seeded with the *effective* seed.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from optiseed.core.validation import validate_seed

RNG_NAME: Final[str] = "PCG64"
"""Name of the bit generator recorded in serialized designs."""


def resolve_seed(seed: object) -> int:
    """Return the effective seed for ``seed``.

    Parameters
    ----------
    seed : int or None
        An integer with ``0 <= seed < 2**63`` is returned unchanged. ``None``
        draws one 63-bit integer from fresh OS entropy via
        :class:`numpy.random.SeedSequence`.

    Returns
    -------
    int
        The effective seed, ``0 <= seed < 2**63``.

    Raises
    ------
    ValueError
        If ``seed`` is neither ``None`` nor a valid seed.

    Examples
    --------
    >>> resolve_seed(42)
    42
    >>> 0 <= resolve_seed(None) < 2**63
    True
    """
    if seed is None:
        state = np.random.SeedSequence().generate_state(1, dtype=np.uint64)
        return int(state[0]) >> 1
    return validate_seed(seed)


def make_generator(seed: int) -> np.random.Generator:
    """Create the PCG64 generator for an effective seed.

    Parameters
    ----------
    seed : int
        Effective seed, ``0 <= seed < 2**63``.

    Returns
    -------
    numpy.random.Generator
        A new generator backed by :class:`numpy.random.PCG64`.

    Raises
    ------
    ValueError
        If ``seed`` is not a valid seed.

    Examples
    --------
    >>> a = make_generator(7).random()
    >>> b = make_generator(7).random()
    >>> a == b
    True
    """
    return np.random.Generator(np.random.PCG64(validate_seed(seed)))
