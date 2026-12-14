"""Experiments behind ``devdocs/research/interior-criterion.md``.

Compares greedy candidate-selection criteria that try to reduce the boundary
bias of greedy maximin: pure quantization (facility location), mirror-image
maximin, and a maximin/quantization hybrid, against the existing optiseed
``select`` and ``augment`` methods.

Run from the repository root::

    uv run python devdocs/research/interior-criterion/experiments.py geometry
    uv run python devdocs/research/interior-criterion/experiments.py downstream

``geometry`` prints space-filling metrics (about 20 seconds); ``downstream``
prints RBF surrogate accuracy and optimization regret on test functions
(about 1 minute). Results depend only on the fixed seeds below.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from optiseed import api

Array = npt.NDArray[np.float64]

# --------------------------------------------------------------------------
# Prototype criteria (unit cube, squared Euclidean distances)
# --------------------------------------------------------------------------


def quantization_gains(candidates: Array, nearest: Array, chunk: int = 512) -> Array:
    """Return ``sum_r max(0, nearest[r] - |r - x|^2)`` for every candidate x.

    The reference set is the candidate set itself.
    """
    gains = np.empty(len(candidates))
    for start in range(0, len(candidates), chunk):
        block = cdist(candidates[start : start + chunk], candidates, "sqeuclidean")
        gains[start : start + chunk] = np.maximum(nearest[None, :] - block, 0).sum(1)
    return gains


def greedy(
    candidates: Array, existing: Array, n: int, kind: str, param: float = 0.0
) -> Array:
    """Select ``n`` candidates greedily.

    ``kind`` is one of:

    - ``"maximin"``: farthest point.
    - ``"quantization"``: largest quantization gain.
    - ``"mirror"``: largest ``min(nearest distance, param * distance to the
      cube boundary)``.
    - ``"hybrid"``: among candidates whose nearest distance is at least
      ``param`` times the largest one, the largest quantization gain
      (``param = 1`` is maximin, ``param = 0`` is quantization).

    Without existing points the first point is the candidate nearest the
    candidate mean (the exact one-point quantization optimum).
    """
    boundary = np.minimum(candidates, 1 - candidates).min(1)
    if len(existing):
        nearest = cdist(candidates, existing, "sqeuclidean").min(1)
    else:
        nearest = np.full(len(candidates), np.inf)
    chosen: list[int] = []
    for step in range(n):
        if step == 0 and not len(existing):
            index = int(np.argmin(((candidates - candidates.mean(0)) ** 2).sum(1)))
        elif kind == "maximin":
            index = int(np.argmax(nearest))
        elif kind == "quantization":
            index = int(np.argmax(quantization_gains(candidates, nearest)))
        elif kind == "mirror":
            index = int(np.argmax(np.minimum(np.sqrt(nearest), param * boundary)))
        elif kind == "hybrid":
            distance = np.sqrt(nearest)
            gains = quantization_gains(candidates, nearest)
            gains[distance < param * distance.max()] = -1.0
            index = int(np.argmax(gains))
        else:
            raise ValueError(f"unknown kind {kind!r}")
        chosen.append(index)
        nearest = np.minimum(nearest, ((candidates - candidates[index]) ** 2).sum(1))
    return candidates[chosen]


def design(method: str, candidates: Array, existing: Array, n: int, seed: int) -> Array:
    """Return only the new points chosen by ``method``."""
    d = candidates.shape[1]
    space = api.Space([[0.0, 1.0]] * d)
    if method in ("select:maximin", "select:maxpro"):
        criterion = method.split(":")[1]
        extra = {"existing": existing} if len(existing) else {}
        config = api.SelectConfig(criterion=criterion)  # type: ignore[arg-type]
        result = api.select(candidates, n, space=space, config=config, **extra)
        return np.asarray(result.points)
    if method.startswith("augment:"):
        points = api.augment(existing, n, space, method.split(":")[1], seed=seed)
        return np.asarray(points.points)[-n:]
    if method == "quantization":
        return greedy(candidates, existing, n, "quantization")
    if method.startswith("mirror"):
        return greedy(candidates, existing, n, "mirror", float(method[len("mirror") :]))
    if method.startswith("hybrid"):
        return greedy(candidates, existing, n, "hybrid", float(method[len("hybrid") :]))
    if method == "sobol":
        return qmc.Sobol(d, seed=seed).random(n)
    if method == "random":
        return np.random.default_rng(seed + 999).random((n, d))
    raise ValueError(f"unknown method {method!r}")


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def metrics(new: Array, existing: Array, probes: Array) -> dict[str, float]:
    """Space-filling metrics of ``existing + new`` on the unit cube."""
    points = np.vstack([existing, new]) if len(existing) else new
    probe_distance = cdist(probes, points).min(1)
    pairwise = cdist(points, points)
    np.fill_diagonal(pairwise, np.inf)
    new_pairwise = cdist(new, new)
    np.fill_diagonal(new_pairwise, np.inf)
    spacing = float(new_pairwise.min(1).mean())
    gap = float(cdist(existing, new).min(1).mean()) if len(existing) else np.nan
    return {
        "edge": float((np.minimum(new, 1 - new).min(1) < 0.05).mean()),
        "cover": float(probe_distance.max()),
        "qerr": float((probe_distance**2).mean()),
        "mind": float(pairwise.min()),
        "gap/spacing": gap / spacing,
    }


GEOMETRY_METHODS = [
    "select:maximin",
    "select:maxpro",
    "augment:gfp",
    "augment:best-candidate",
    "augment:maxpro",
    "quantization",
    "mirror4",
    "hybrid0.9",
    "hybrid0.8",
]


def existing_points(scenario: str, d: int, rng: np.random.Generator) -> Array:
    """Existing points of a scenario."""
    if scenario == "none":
        return np.empty((0, d))
    if scenario == "random3":
        return rng.random((3, d))
    if scenario == "corner5":
        return 0.3 * rng.random((5, d))
    raise ValueError(scenario)


def run_geometry() -> None:
    """Print mean metrics per dimension, size, and existing-point scenario."""
    keys = ["edge", "cover", "qerr", "mind", "gap/spacing"]
    for d in (2, 5):
        probes = qmc.Sobol(d, seed=1).random(8192)
        for n in (10, 30):
            for scenario in ("none", "random3", "corner5"):
                rows: dict[str, list[dict[str, float]]] = {}
                for seed in range(5):
                    rng = np.random.default_rng(seed)
                    candidates = rng.random((2000, d))
                    existing = existing_points(scenario, d, rng)
                    for method in GEOMETRY_METHODS:
                        if method.startswith("augment:") and not len(existing):
                            continue
                        new = design(method, candidates, existing, n, seed)
                        rows.setdefault(method, []).append(
                            metrics(new, existing, probes)
                        )
                uniform = 1 - 0.9**d
                print(
                    f"\nd={d} n={n} existing={scenario} "
                    f"(uniform edge fraction {uniform:.2f})"
                )
                print(f"  {'method':24s}" + "".join(f"{k:>13s}" for k in keys))
                for method, values in rows.items():
                    means = [np.nanmean([v[k] for v in values]) for k in keys]
                    print(f"  {method:24s}" + "".join(f"{m:13.4f}" for m in means))


# --------------------------------------------------------------------------
# Downstream: RBF surrogate accuracy and optimization regret
# --------------------------------------------------------------------------

_A3 = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
_P3 = 1e-4 * np.array(
    [[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]]
)
_A6 = np.array(
    [
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14],
    ]
)
_P6 = 1e-4 * np.array(
    [
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381],
    ]
)
_ALPHA = np.array([1, 1.2, 3, 3.2])


def _hartmann(x: Array, a: Array, p: Array) -> Array:
    return -(_ALPHA * np.exp(-((x[:, None, :] - p) ** 2 * a).sum(2))).sum(1)


def _branin(x: Array) -> Array:
    u, v = 15 * x[:, 0] - 5, 15 * x[:, 1]
    return (
        (v - 5.1 / (4 * np.pi**2) * u**2 + 5 / np.pi * u - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(u)
        + 10
    )


def _ackley(x: Array) -> Array:
    z = 4 * x - 2
    return (
        -20 * np.exp(-0.2 * np.sqrt((z**2).mean(1)))
        - np.exp(np.cos(2 * np.pi * z).mean(1))
        + 20
        + np.e
    )


def _styblinski_tang(x: Array) -> Array:
    z = 10 * x - 5
    return 0.5 * (z**4 - 16 * z**2 + 5 * z).sum(1)


def _rosenbrock(x: Array) -> Array:
    z = 4 * x - 2
    return (100 * (z[:, 1:] - z[:, :-1] ** 2) ** 2 + (1 - z[:, :-1]) ** 2).sum(1)


def _corner(x: Array) -> Array:
    return ((x - 0.98) ** 2).sum(1)


def _edge(x: Array) -> Array:
    return x.sum(1) + 0.3 * np.sin(6 * x).sum(1)


FUNCTIONS: list[tuple[str, Callable[[Array], Array], int]] = [
    ("branin", _branin, 2),
    ("hartmann3", lambda x: _hartmann(x, _A3, _P3), 3),
    ("ackley5", _ackley, 5),
    ("styblinski-tang5", _styblinski_tang, 5),
    ("rosenbrock5", _rosenbrock, 5),
    ("hartmann6", lambda x: _hartmann(x, _A6, _P6), 6),
    ("corner5 (optimum near a corner)", _corner, 5),
    ("edge5 (optimum at the origin corner)", _edge, 5),
]

DOWNSTREAM_METHODS = [
    "select:maximin",
    "select:maxpro",
    "quantization",
    "hybrid0.9",
    "hybrid0.8",
    "sobol",
    "random",
]


def run_downstream() -> None:
    """Print RBF nRMSE and regrets, then mean ranks over all cells."""
    designs: dict[tuple[int, int, str, str], Array] = {}
    for d in sorted({f[2] for f in FUNCTIONS}):
        n = min(10 * d, 50)
        for seed in range(8):
            rng = np.random.default_rng(seed)
            candidates = rng.random((2000, d))
            for scenario in ("none", "random5"):
                existing = (
                    np.empty((0, d)) if scenario == "none" else rng.random((5, d))
                )
                for method in DOWNSTREAM_METHODS:
                    new = design(method, candidates, existing, n, seed)
                    points = np.vstack([existing, new]) if len(existing) else new
                    designs[(d, seed, scenario, method)] = points
    labels = ["RBF nRMSE", "best-seed regret", "surrogate-argmin regret"]
    table: dict[tuple[str, str, str], Array] = {}
    for name, function, d in FUNCTIONS:
        test = qmc.Sobol(d, seed=12345).random(4096)
        y_test = function(test)
        span = y_test.max() - y_test.min()
        for (dd, _seed, scenario, method), points in designs.items():
            if dd != d:
                continue
            y = function(points)
            model = RBFInterpolator(
                points, y, kernel="thin_plate_spline", degree=1, smoothing=1e-10
            )
            prediction = model(test)
            values = [
                np.sqrt(((prediction - y_test) ** 2).mean()) / y_test.std(),
                (y.min() - y_test.min()) / span,
                (y_test[np.argmin(prediction)] - y_test.min()) / span,
            ]
            key = (name, scenario, method)
            table[key] = table.get(key, np.zeros(3)) + np.array(values) / 8
    for name, _function, d in FUNCTIONS:
        for scenario in ("none", "random5"):
            print(f"\n{name} d={d} existing={scenario}")
            print(f"  {'method':16s}" + "".join(f"{k:>25s}" for k in labels))
            for method in DOWNSTREAM_METHODS:
                row = table[(name, scenario, method)]
                print(f"  {method:16s}" + "".join(f"{v:25.4f}" for v in row))
    print("\nMean rank over all function x scenario cells (1 = best):")
    for k, label in enumerate(labels):
        ranks: dict[str, list[int]] = {m: [] for m in DOWNSTREAM_METHODS}
        for name, _function, _d in FUNCTIONS:
            for scenario in ("none", "random5"):
                values = [table[(name, scenario, m)][k] for m in DOWNSTREAM_METHODS]
                order = np.argsort(np.argsort(values)) + 1
                for method, rank in zip(DOWNSTREAM_METHODS, order, strict=True):
                    ranks[method].append(int(rank))
        summary = "  ".join(f"{m}={np.mean(r):.2f}" for m, r in ranks.items())
        print(f"  {label}: {summary}")


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore", message="The balance properties")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    commands = {"geometry": run_geometry, "downstream": run_downstream}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: {sys.argv[0]} {{{'|'.join(commands)}}}")
    commands[sys.argv[1]]()
