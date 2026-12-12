"""Benchmark of MaxPro augmentation approaches (not part of the test suite).

Run from the repository root with ``uv run python scripts/augment_benchmark.py``.
Existing points are uniform random; the combined set (existing + new) is
scored in the unit cube, and each cell is the mean over the seeds with the
standard deviation over the seeds after ``±``. ``log psi`` is the MaxPro
criterion of the combined set; ``log psi new`` leaves out the pairs of two
existing points (the part the new points can change); ``new min dist`` is the
smallest distance from a new point to any other point; ``cover r`` is the
covering radius. Lower is better except for ``new min dist``.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from optiseed.core.config import MaxProConfig
from optiseed.metrics.covering import covering_radius
from optiseed.metrics.maxpro import log_maxpro_augment_criterion, log_maxpro_criterion
from optiseed.strategies import maxpro
from optiseed.strategies._greedy import maxpro_greedy_augment

Points = npt.NDArray[np.float64]
Approach = Callable[[Points, int, np.random.Generator], Points]

CASES = [(2, 5, 5), (2, 10, 10), (5, 10, 10), (5, 20, 10), (10, 10, 20), (10, 20, 5)]
SEEDS = range(10)


def annealing(existing: Points, n_new: int, rng: np.random.Generator) -> Points:
    """Stages 1 and 2 started from a scrambled Latin hypercube of new points."""
    n_existing = existing.shape[0]
    start = maxpro.initial_design(n_new, existing.shape[1], rng)
    design = np.concatenate((existing, start))
    if n_new >= 2:
        design = maxpro.anneal_swaps(design, 1000, rng, n_fixed=n_existing)
    design = maxpro.refine_continuous(design, 200, n_fixed=n_existing)
    return design[n_existing:]


def greedy(existing: Points, n_new: int, rng: np.random.Generator) -> Points:
    """The sequential greedy rule of R ``MaxProAugment`` only."""
    n_dim = existing.shape[1]

    def draw(count: int) -> Points:
        return rng.random((count, n_dim))

    return maxpro_greedy_augment(existing, n_new, draw, maxpro.AUGMENT_CANDIDATE_RATIO)


def greedy_refined(existing: Points, n_new: int, rng: np.random.Generator) -> Points:
    """The greedy rule followed by stage 2."""
    new = greedy(existing, n_new, rng)
    design = maxpro.refine_continuous(
        np.concatenate((existing, new)), 200, n_fixed=existing.shape[0]
    )
    return design[existing.shape[0] :]


def chosen(existing: Points, n_new: int, rng: np.random.Generator) -> Points:
    """The implementation: greedy start, then stages 1 and 2 (defaults)."""
    return maxpro.augment_unit(existing, n_new, MaxProConfig(), rng)


APPROACHES: dict[str, Approach] = {
    "LHS+SA+L-BFGS-B": annealing,
    "greedy (MaxProAugment)": greedy,
    "greedy+L-BFGS-B": greedy_refined,
    "greedy+SA+L-BFGS-B (chosen)": chosen,
}


def score(existing: Points, new: Points) -> tuple[float, float, float, float]:
    """Return ``(log psi, log psi new, new min dist, cover r)``."""
    n_existing, n_new = existing.shape[0], new.shape[0]
    full = np.concatenate((existing, new))
    gaps = np.linalg.norm(new[:, None, :] - full[None, :, :], axis=2)
    gaps[np.arange(n_new), n_existing + np.arange(n_new)] = np.inf
    return (
        log_maxpro_criterion(full),
        log_maxpro_augment_criterion(existing, new),
        float(gaps.min()),
        covering_radius(full),
    )


def main() -> None:
    """Print the benchmark table in Markdown."""
    print(
        "| d | n_existing | n_new | approach | log psi | log psi new "
        "| new min dist | cover r | s |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for n_dim, n_existing, n_new in CASES:
        for name, approach in APPROACHES.items():
            scores = []
            elapsed = 0.0
            for seed in SEEDS:
                existing = np.random.default_rng(1000 + seed).random(
                    (n_existing, n_dim)
                )
                start = time.perf_counter()
                new = approach(existing, n_new, np.random.default_rng(seed))
                elapsed += time.perf_counter() - start
                scores.append(score(existing, new))
            mean = np.mean(scores, axis=0)
            std = np.std(scores, axis=0)
            print(
                f"| {n_dim} | {n_existing} | {n_new} | {name} | {mean[0]:.3f} | "
                f"{mean[1]:.3f} ± {std[1]:.3f} | {mean[2]:.4f} ± {std[2]:.4f} | "
                f"{mean[3]:.4f} ± {std[3]:.4f} | {elapsed / len(SEEDS):.2f} |"
            )


if __name__ == "__main__":
    main()
