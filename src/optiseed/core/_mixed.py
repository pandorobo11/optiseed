"""Generation coordinates and finite products for typed spaces."""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from collections.abc import Iterable
from decimal import Decimal

import numpy as np
import numpy.typing as npt

from optiseed.core.space import Continuous, Discrete, Space, _count

type Points = npt.NDArray[np.float64]


def capacity(space: Space) -> int | None:
    if any(isinstance(p, Continuous) for p in space.parameters):
        return None
    return math.prod(
        _count(p) for p in space.parameters if not isinstance(p, Continuous)
    )


def format_count(count: int) -> str:
    """Keep large counts readable without converting huge integers to strings."""
    if count >= 10**100:
        return f"about {Decimal(count):.3e}"
    return str(count)


def capacity_description(space: Space, size: int, used: int = 0) -> str:
    """Explain a finite product, omitting long lists of factors."""
    total = format_count(size)
    if 2 <= space.n_dim <= 6:
        factors = " \u00d7 ".join(
            str(_count(p)) for p in space.parameters if not isinstance(p, Continuous)
        )
        total = f"{factors} = {total}"
    description = f"The space has {total} distinct combinations."
    if used:
        remaining = format_count(size - used)
        description += f" Existing points use {used}, leaving {remaining} available."
    return description


def check_capacity(space: Space, n: int, existing: Points | None = None) -> None:
    size = capacity(space)
    if size is not None:
        used = 0 if existing is None else len(set(map(tuple, existing)))
        remaining = size - used
        if n > remaining:
            noun = "point" if remaining == 1 else "points"
            if used:
                noun = f"new {noun}"
            raise ValueError(
                f"expected at most {format_count(remaining)} {noun}, "
                f"got {format_count(n)}. "
                f"{capacity_description(space, size, used)}"
            )


def grid_index(b: int, m: int, g: int, t: int = 0) -> int:
    return (b * m + t) >> g


def from_grid(space: Space, unit: Points, g: int, rng: np.random.Generator) -> Points:
    """Decode grid points, consuming extra digits in row-major order."""
    points = space.from_unit_cube(unit)
    large = []
    for i, p in enumerate(space.parameters):
        if isinstance(p, Continuous):
            continue
        m = _count(p)
        if m > 2**20:
            large.append((i, m, p))
        elif g > 33:
            # Multiplication can round up across a bin boundary on a 53-bit grid.
            indices = np.fromiter(
                (grid_index(int(x * (1 << g)), m, g) for x in unit[:, i]), np.int64
            )
            points[:, i] = (
                np.asarray(p.levels)[indices]
                if isinstance(p, Discrete)
                else space.bounds[i, 0] + indices
            )
    if large:
        for row, out in zip(unit, points, strict=True):
            for i, m, param in large:
                j = grid_index(int(row[i] * (1 << g)), m, g, int(rng.integers(m)))
                out[i] = (
                    param.levels[j]
                    if isinstance(param, Discrete)
                    else space.bounds[i, 0] + j
                )
    return points


def row_id(space: Space, row: Points) -> int:
    result = 0
    for i, p in enumerate(space.parameters):
        assert not isinstance(p, Continuous)
        j = (
            int(np.searchsorted(p.levels, row[i]))
            if isinstance(p, Discrete)
            else int(row[i] - space.bounds[i, 0])
        )
        result = result * _count(p) + j
    return result


def decode_ids(space: Space, ids: Iterable[int]) -> Points:
    rows = []
    for index in ids:
        row = []
        for i in reversed(range(space.n_dim)):
            p = space.parameters[i]
            assert not isinstance(p, Continuous)
            index, j = divmod(index, _count(p))
            row.append(
                p.levels[j] if isinstance(p, Discrete) else space.bounds[i, 0] + j
            )
        rows.append(row[::-1])
    return np.asarray(rows, dtype=np.float64)


def _below(limit: int, rng: np.random.Generator) -> int:
    if limit <= 2**63:
        return int(rng.integers(limit))
    bits = (limit - 1).bit_length()
    while True:
        value = int.from_bytes(rng.bytes((bits + 7) // 8), "little") & ((1 << bits) - 1)
        if value < limit:
            return value


def draw_ids(size: int, used: list[int], n: int, rng: np.random.Generator) -> list[int]:
    """Sample ranks among unused IDs and insert each result in sorted order."""
    result = []
    for _ in range(n):
        rank = _below(size - len(used), rng)
        lo, hi = rank, rank + len(used)
        while lo < hi:
            mid = (lo + hi) // 2
            if mid - bisect_right(used, mid) < rank:
                lo = mid + 1
            else:
                hi = mid
        insort(used, lo)
        result.append(lo)
    return result
