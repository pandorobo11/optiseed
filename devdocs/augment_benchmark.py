"""Benchmark of MaxPro augmentation approaches (not part of the test suite).

Run from the repository root with ``uv run python devdocs/augment_benchmark.py``.
Existing points are uniform random; the combined set (existing + new) is
scored in the unit cube. ``log psi`` is the MaxPro criterion of the combined
set; ``log psi new`` leaves out the pairs of two existing points (the part the
new points can change); ``new min dist`` is the smallest distance from a new
point to any other point. Lower is better except for the distances.
"""

import time

import numpy as np

from optiseed.core.config import MaxProConfig
from optiseed.metrics.covering import covering_radius
from optiseed.metrics.distance import min_distance
from optiseed.metrics.maxpro import log_maxpro_criterion
from optiseed.strategies import maxpro
from optiseed.strategies._greedy import maxpro_greedy_select

CASES = [(2, 5, 5), (2, 10, 10), (5, 10, 10), (5, 20, 10), (10, 10, 20), (10, 20, 5)]
SEEDS = range(10)


def annealing(existing, n_new, rng):
    """Stages 1 and 2 started from a scrambled Latin hypercube of new points."""
    n_existing = existing.shape[0]
    start = maxpro.initial_design(n_new, existing.shape[1], rng)
    design = np.concatenate((existing, start))
    if n_new >= 2:
        design = maxpro.anneal_swaps(design, 1000, rng, n_fixed=n_existing)
    design = maxpro.refine_continuous(design, 200, n_fixed=n_existing)
    return design[n_existing:]


def greedy(existing, n_new, rng, ratio=100):
    candidates = rng.random((ratio * n_new, existing.shape[1]))
    return candidates[maxpro_greedy_select(candidates, n_new, existing)]


def greedy_refined(existing, n_new, rng):
    new = greedy(existing, n_new, rng)
    design = maxpro.refine_continuous(
        np.concatenate((existing, new)), 200, n_fixed=existing.shape[0]
    )
    return design[existing.shape[0] :]


def chosen(existing, n_new, rng):
    """The implementation: greedy start, then stages 1 and 2 (defaults)."""
    return maxpro.augment_unit(existing, n_new, MaxProConfig(), rng)


APPROACHES = {
    "LHS+SA+L-BFGS-B": annealing,
    "greedy": greedy,
    "greedy+L-BFGS-B": greedy_refined,
    "greedy+SA+L-BFGS-B (chosen)": chosen,
}


def main() -> None:
    print(
        "| d | n_existing | n_new | approach | log psi | log psi new | min dist "
        "| new min dist | cover r | s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n_dim, n_existing, n_new in CASES:
        for name, approach in APPROACHES.items():
            scores = []
            elapsed = 0.0
            for seed in SEEDS:
                existing = np.random.default_rng(1000 + seed).random((n_existing, n_dim))
                start = time.perf_counter()
                new = approach(existing, n_new, np.random.default_rng(seed))
                elapsed += time.perf_counter() - start
                full = np.concatenate((existing, new))
                gaps = np.linalg.norm(new[:, None, :] - full[None, :, :], axis=2)
                gaps[:, n_existing:][np.diag_indices(n_new)] = np.inf
                scores.append(
                    (
                        log_maxpro_criterion(full),
                        log_maxpro_criterion(full, n_existing),
                        min_distance(full),
                        gaps.min(),
                        covering_radius(full),
                    )
                )
            mean = np.mean(scores, axis=0)
            print(
                f"| {n_dim} | {n_existing} | {n_new} | {name} | {mean[0]:.3f} | "
                f"{mean[1]:.3f} | {mean[2]:.4f} | {mean[3]:.4f} | {mean[4]:.4f} | "
                f"{elapsed / len(SEEDS):.2f} |"
            )


if __name__ == "__main__":
    main()
