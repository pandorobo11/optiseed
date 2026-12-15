"""Experiments for devdocs/research/categorical-distance.md.

Compares greedy maximin rules for mixed spaces that differ only in how
nominal (categorical/boolean) columns enter the distance.

Usage::

    uv run python devdocs/research/categorical-distance/experiments.py geometry
    uv run python devdocs/research/categorical-distance/experiments.py gp
    uv run python devdocs/research/categorical-distance/experiments.py library
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist

import optiseed as o

Rule = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]

# (numeric columns, nominal level counts, n)
CASES = [
    (2, (2,), 20),
    (2, (3,), 30),
    (3, (2, 3), 36),
    (5, (2,), 30),
    (5, (4,), 40),
    (10, (2,), 40),
]


def kappa(levels: tuple[int, ...], p: int, n: int) -> float:
    """Expected ratio of slice and whole nearest-neighbor scales."""
    return float(min(math.prod(levels), n) ** (1 / p)) if p else math.inf


def greedy(
    x: np.ndarray, c: np.ndarray, n: int, rule: str, levels: tuple[int, ...]
) -> np.ndarray:
    """Farthest-point selection from a pool with numeric x and nominal codes c."""
    p = x.shape[1]
    w2 = np.array([lv / (6 * (lv - 1)) for lv in levels])
    factor = float(rule.split("-")[-1]) if rule.startswith("two-level-") else 1.0
    k = kappa(levels, p, n) * factor
    first = int(np.argmin(((x - 0.5) ** 2).sum(1)))
    order = [first]
    num = np.full(len(x), np.inf)
    full = np.full(len(x), np.inf)
    for _ in range(n):
        j = order[-1]
        gap = ((x - x[j]) ** 2).sum(1)
        mis = c != c[j]
        num = np.minimum(num, gap)
        if rule == "weighted":
            full = np.minimum(full, gap + (mis * w2).sum(1))
        else:
            full = np.minimum(full, gap + mis.sum(1))
        if len(order) == n:
            break
        if rule == "numeric":
            score = num.copy()
            tie = full.copy()
        elif rule.startswith("two-level"):
            score = np.minimum(full, k * k * num)
            tie = full.copy()
        else:  # current, weighted
            score = full.copy()
            tie = full.copy()
        score[order] = -1
        tie[order] = -1
        best = score.max()
        cand = np.flatnonzero(score == best)
        order.append(int(cand[np.argmax(tie[cand])]))
    return np.array(order)


RULES = ["current", "weighted", "two-level", "two-level-1.5", "two-level-2", "numeric"]


def pool(rng: np.random.Generator, p: int, levels: tuple[int, ...], size: int):
    x = rng.random((size, p))
    c = np.column_stack([rng.integers(lv, size=size) for lv in levels])
    return x, c


def geometry_stats(x: np.ndarray, c: np.ndarray, levels: tuple[int, ...]):
    """Within-slice min D, numeric-projection min, min level share, 2D proj."""
    keys = [tuple(r) for r in c]
    within = math.inf
    for key in set(keys):
        rows = [i for i, k in enumerate(keys) if k == key]
        if len(rows) > 1:
            within = min(within, pdist(x[rows]).min())
    whole = pdist(x).min()
    share = min(
        np.bincount(c[:, h], minlength=lv).min() / (len(c) / lv)
        for h, lv in enumerate(levels)
    )
    proj = min(
        pdist(x[:, [a, b]]).min()
        for a in range(x.shape[1])
        for b in range(a + 1, x.shape[1])
    )
    return within, whole, share, proj


def run_geometry() -> None:
    print("case | rule | slice min D | numeric min | numeric 2D proj | level share")
    for p, levels, n in CASES:
        for rule in RULES:
            stats = []
            for seed in range(20):
                rng = np.random.default_rng(seed)
                x, c = pool(rng, p, levels, 10 * n)
                idx = greedy(x, c, n, rule, levels)
                stats.append(geometry_stats(x[idx], c[idx], levels))
            s = np.mean(stats, axis=0)
            print(
                f"p={p} L={levels} n={n} | {rule:9s} | {s[0]:.3f} | {s[1]:.3f} "
                f"| {s[3]:.3f} | {s[2]:.2f}"
            )


# ---------------------------------------------------------------------------
# Downstream check: GP with exchangeable categorical correlation.


def features(rng: np.random.Generator, p: int, m: int = 12):
    # Frequency scaled so that a 20-40 point design can learn the function.
    omega = rng.normal(0, 3.0 * math.sqrt(2 / p), (m, p))
    phase = rng.uniform(0, 2 * math.pi, m)
    amp = rng.normal(0, 1, m) / math.sqrt(m)
    return lambda x: np.cos(x @ omega.T + phase) @ amp


def make_function(rng: np.random.Generator, p: int, lv: int, s: float):
    shared = features(rng, p)
    own = [features(rng, p) for _ in range(lv)]

    def f(x: np.ndarray, c: np.ndarray) -> np.ndarray:
        out = math.sqrt(1 - s * s) * shared(x)
        for k in range(lv):
            mask = c == k
            out[mask] += s * own[k](x[mask])
        return out

    return f


def gp_predict(x, c, y, xt, ct):
    """Isotropic Gaussian x exchangeable categorical; grid ML hyperparameters."""
    d2 = cdist(x, x, "sqeuclidean")
    same = c[:, None] == c[None, :]
    d2t = cdist(xt, x, "sqeuclidean")
    samet = ct[:, None] == c[None, :]
    best = None
    for theta in np.logspace(-0.5, 2.5, 13):
        base = np.exp(-theta * d2)
        for rho in (0.02, 0.2, 0.4, 0.6, 0.8, 0.95):
            r = base * np.where(same, 1.0, rho) + 1e-8 * np.eye(len(x))
            try:
                cf = cho_factor(r)
            except np.linalg.LinAlgError:
                continue
            one = np.ones(len(x))
            ri1 = cho_solve(cf, one)
            mu = (ri1 @ y) / (ri1 @ one)
            res = y - mu
            sig2 = res @ cho_solve(cf, res) / len(x)
            logdet = 2 * np.log(np.diag(cf[0])).sum()
            nll = len(x) * math.log(max(sig2, 1e-300)) + logdet
            if best is None or nll < best[0]:
                best = (nll, theta, rho, cf, mu, res)
    assert best is not None
    _, theta, rho, cf, mu, res = best
    rt = np.exp(-theta * d2t) * np.where(samet, 1.0, rho)
    return mu + rt @ cho_solve(cf, res)


def run_gp() -> None:
    print("case | share s | " + " | ".join(RULES + ["lhs", "maxpro"]))
    for p, lv, n in [(2, 2, 20), (2, 3, 30), (5, 2, 30), (5, 4, 40)]:
        levels = (lv,)
        space = o.Space.from_parameters(
            [o.Continuous(f"x{i}", 0.0, 1.0) for i in range(p)]
            + [o.Categorical("c", tuple(f"l{k}" for k in range(lv)))]
        )
        for s in (0.2, 0.5, 1.0):
            errs: dict[str, list[float]] = {r: [] for r in RULES + ["lhs", "maxpro"]}
            for seed in range(40):
                rng = np.random.default_rng(1000 + seed)
                f = make_function(rng, p, lv, s)
                xt = rng.random((2000, p))
                ct = rng.integers(lv, size=2000)
                yt = f(xt, ct)
                designs = {}
                xp, cp = pool(np.random.default_rng(seed), p, levels, 10 * n)
                for rule in RULES:
                    idx = greedy(xp, cp, n, rule, levels)
                    designs[rule] = (xp[idx], cp[idx, 0])
                for m in ("lhs", "maxpro"):
                    pts = o.sample(n, space, m, seed=seed).points
                    designs[m] = (pts[:, :p], pts[:, p].astype(int))
                for name, (xd, cd) in designs.items():
                    pred = gp_predict(xd, cd, f(xd, cd), xt, ct)
                    errs[name].append(
                        float(np.sqrt(np.mean((pred - yt) ** 2)) / yt.std())
                    )
            base = np.array(errs["current"])
            cells = []
            for k, v in errs.items():
                diff = np.array(v) - base
                se = diff.std(ddof=1) / math.sqrt(len(diff))
                cells.append(
                    f"{np.mean(v):.3f}"
                    + ("" if k == "current" else f" ({np.mean(diff):+.3f}±{se:.3f})")
                )
            print(f"p={p} L={lv} n={n} | {s} | " + " | ".join(cells), flush=True)


def run_library() -> None:
    """Library methods on the geometry statistics and two QualityReport fields."""
    print(
        "case | method | slice min D | numeric min | numeric 2D proj | level share"
        " | min_distance | covering_radius"
    )
    for p, levels, n in CASES:
        space = o.Space.from_parameters(
            [o.Continuous(f"x{i}", 0.0, 1.0) for i in range(p)]
            + [
                o.Categorical(f"c{h}", tuple(f"l{k}" for k in range(lv)))
                for h, lv in enumerate(levels)
            ]
        )
        for method in ("gfp", "best-candidate", "maxpro", "lhs", "sobol"):
            stats = []
            for seed in range(10):
                design = o.sample(n, space, method, seed=seed)
                pts = design.points
                report = o.evaluate(design)
                stats.append(
                    geometry_stats(pts[:, :p], pts[:, p:].astype(int), levels)
                    + (report.min_distance, report.covering_radius)
                )
            s = np.mean(stats, axis=0)
            print(
                f"p={p} L={levels} n={n} | {method:14s} | {s[0]:.3f} | {s[1]:.3f} "
                f"| {s[3]:.3f} | {s[2]:.2f} | {s[4]:.3f} | {s[5]:.3f}"
            )


if __name__ == "__main__":
    {"geometry": run_geometry, "gp": run_gp, "library": run_library}[sys.argv[1]]()
