"""Quantization and mixed criteria for devdocs/research/variable-types.md.

Run from the root with uv run python devdocs/research/variable-types/experiments.py.
"""

from __future__ import annotations

from itertools import product
from math import prod

import numpy as np
import numpy.typing as npt
import scipy
from scipy.spatial.distance import pdist

from optiseed import api

Array = npt.NDArray[np.float64]
LEVELS = (5, 3, 2)
SPACE = api.Space(np.tile([0.0, 1.0], (5, 1)))
SEEDS = range(10)


def decode(unit: Array) -> Array:
    """Map the last three coordinates to integer, category and boolean codes."""
    x = unit.copy()
    for j, m in enumerate(LEVELS, 2):
        x[:, j] = np.minimum(np.floor(m * unit[:, j]), m - 1)
    x[:, 2] += 1
    return x


def balance(unit: Array, seed: int) -> Array:
    """Assign contiguous level blocks by stratum rank, randomizing the surplus."""
    rng = np.random.default_rng(seed)
    x = unit.copy()
    for k, m in enumerate(LEVELS, 2):
        order = np.argsort(unit[:, k])
        counts = np.full(m, len(x) // m)
        counts[rng.permutation(m)[: len(x) % m]] += 1
        x[order, k] = np.repeat(np.arange(m), counts) + int(k == 2)
        assert np.ptp(np.bincount(x[:, k].astype(int) - int(k == 2), minlength=m)) <= 1
    return x


def differences(x: Array, y: Array) -> Array:
    """Return numeric range differences and nominal mismatches."""
    delta = np.abs(x - y)
    delta[..., 2] /= 4
    delta[..., 3:] = delta[..., 3:] != 0
    return delta


def mixed_gfp(n: int, seed: int) -> Array:
    """Replay GFP's candidate draw and first index with mixed distances."""
    rng = np.random.default_rng(seed)
    pool = decode(rng.random((api.GFPConfig().candidate_ratio * n, 5)))
    index = int(rng.integers(len(pool)))
    nearest = np.full(len(pool), np.inf)
    selected = []
    for _ in range(n):
        selected.append(index)
        delta = differences(pool, pool[index])
        nearest = np.minimum(nearest, np.sum(delta**2, axis=1))
        index = int(nearest.argmax())
    return pool[selected]


def psi(delta: Array) -> float:
    """Equation (9), evaluated directly for these small designs."""
    factors = delta + np.array([0, 0, 1 / 5, 1 / 3, 1 / 2])
    return float(np.mean(np.prod(factors**-2, axis=1)) ** (1 / 5))


def improve(x: Array, seed: int) -> Array:
    """Try 500 within-column swaps while keeping the continuous plane fixed."""
    rng = np.random.default_rng(seed)
    x = x.copy()
    for _ in range(500):
        i, j = rng.choice(len(x), 2, replace=False)
        k = rng.integers(2, 5)
        if x[i, k] == x[j, k]:
            continue
        # The pair (i, j) is invariant. Only pairs to other rows change.
        other = np.delete(x, [i, j], axis=0)
        before = differences(x[[i, j], None], other).reshape(-1, 5)
        x[i, k], x[j, k] = x[j, k], x[i, k]
        after = differences(x[[i, j], None], other).reshape(-1, 5)
        if psi(after) >= psi(before):
            x[i, k], x[j, k] = x[j, k], x[i, k]
    return x


def metrics(x: Array) -> list[float]:
    """Measure full and projected collisions, marginal ranges and geometry."""
    n = len(x)
    i, j = np.triu_indices(n, 1)
    delta = differences(x[i], x[j])
    gaps = [
        np.ptp(np.bincount(x[:, k].astype(int) - int(k == 2), minlength=m))
        for k, m in enumerate(LEVELS, 2)
    ]
    return [100 * (1 - len(np.unique(a, axis=0)) / n) for a in (x, x[:, 2:])] + [
        *map(float, gaps),
        pdist(x[:, :2]).min(),
        np.mean(np.prod(delta[:, :2] ** -2, axis=1)) ** 0.5,
        np.linalg.norm(delta, axis=1).min(),
        psi(delta),
    ]


def check_discrete_capacity() -> int:
    """Check the prefix construction up to saturation, using identity permutations."""
    cases = 0
    for levels in product(range(2, 6), repeat=3):
        for n in range(1, prod(levels) + 1):
            rows: list[tuple[int, ...]] = [()] * n
            for m in levels:
                rows = [(*row, i % m) for i, row in enumerate(sorted(rows))]
                counts = np.bincount([row[-1] for row in rows], minlength=m)
                assert np.ptp(counts) <= 1
            assert len(set(rows)) == n
            cases += 1
    return cases


def main() -> None:
    """Print means over identical seed sets for each method and size."""
    print(np.__version__, scipy.__version__)
    print("Discrete capacity cases:", check_discrete_capacity())
    print("n method dup% discrete_dup% integer category boolean d2 psi2 d5 psi5")
    methods: tuple[api.Method, ...] = ("sobol", "lhs", "gfp", "maxpro")
    for n in (10, 20, 50):
        rows: dict[str, list[list[float]]] = {}
        for seed in SEEDS:
            for method in methods:
                unit = api.sample(n, SPACE, method, seed=seed).points
                x = decode(unit)
                rows.setdefault(method, []).append(metrics(x))
                if method == "lhs":
                    rows.setdefault("balanced", []).append(metrics(balance(unit, seed)))
                if method == "gfp":
                    rows.setdefault("mixed-gfp", []).append(metrics(mixed_gfp(n, seed)))
                if method == "maxpro":
                    rows.setdefault("swap", []).append(metrics(improve(x, seed)))
        for name, values in rows.items():
            print(n, name, *(f"{v:.3f}" for v in np.mean(values, axis=0)))


if __name__ == "__main__":
    main()
