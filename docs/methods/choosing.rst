:html_theme.sidebar_secondary.remove:

Choosing a method
=================

This page helps you pick a method for your problem. The flowchart covers the
most common cases, and the tables below summarize each method's strengths,
trade-offs, and measured quality. If two methods both look suitable, generate
both and compare them on your own space with :func:`~optiseed.api.evaluate` or
the GUI's **Compare methods** tab (:doc:`../gui`).

Flowchart
---------

Answer two quick questions to choose the right workflow, then pick the column
that matches what matters most to you.

.. diagram:: choosing-flowchart

In plain words:

#. **Is part of the box not allowed?** If you have constraints (such as
   ``x0 + x1 <= 1``), generate feasible points with
   :func:`~optiseed.api.feasible_candidates` and pick a subset with
   :func:`~optiseed.api.select` (see :doc:`../constraints`). If you can only
   run points from a fixed list (such as available materials or precomputed
   simulations), call :func:`~optiseed.api.select` directly (see
   :doc:`../select`). Pass any completed experiments as ``existing``; use
   ``select`` whether you have them or not. Choose ``"maximin"`` (the default)
   for spacing or ``"maxpro"`` for projections. Check this first: ``sample``
   and ``augment`` place points anywhere in the box and ignore constraints.

   You do not need ``select`` just for integer, discrete, categorical, or
   boolean parameters. Declare them in the :class:`~optiseed.api.Space` (see
   :doc:`../parameter-types`), and ``sample`` and ``augment`` will handle them
   directly. Without constraints or a fixed candidate list, prefer ``sample``
   or ``augment``: after initialization, their ``"maxpro"`` method keeps
   improving the new points together with column swaps and, for continuous
   columns, a continuous refinement (``augment`` keeps existing points fixed).
   ``select`` only picks one point at a time greedily.
#. **Do you already have points?** If so, use :func:`~optiseed.api.augment`
   (:doc:`../augment`) to keep them and fill the space around them. It supports
   ``"maxpro"``, ``"best-candidate"``, and ``"gfp"``. Otherwise use
   :func:`~optiseed.api.sample`.
#. **What matters most?** Pick the matching group:

   - **Projections.** Optimization problems often have many parameters where
     only a few actually drive the objective. ``"maxpro"`` keeps points well
     separated across every subset of dimensions, so the design stays effective
     no matter which parameters turn out to matter. It is the slowest method—a
     few seconds for 1,000 points (see the table below).
   - **Spacing.** ``"best-candidate"`` and ``"gfp"`` give the largest minimum
     distance and smallest empty gaps, though they are less uniform and weaker
     in low-dimensional projections. Use ``"best-candidate"`` up to about 1,000
     points; its runtime grows quickly with ``n``, so switch to ``"gfp"`` for
     larger designs or when speed matters.
   - **Uniformity, or not sure yet** (``sample`` only). ``"sobol"`` and
     ``"lhs"`` are both fast and uniform. Sobol' points are best balanced when
     ``n`` is a power of two (such as 16, 32, or 64), while ``"lhs"`` covers
     every dimension evenly for any ``n``.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 16 30 30 12 12

   * - Method
     - Strengths
     - Trade-offs
     - Time (1,000 points)
     - Supports ``augment``
   * - ``"sobol"``
     - Very uniform (low discrepancy); good projections; nearly instant.
     - Best balanced when ``n`` is a power of two; smaller minimum distance.
     - < 0.01 s
     - No
   * - ``"lhs"``
     - Evenly covers every dimension for any ``n``; low discrepancy.
     - Smaller minimum distance; does not directly optimize 2-D projections.
     - 0.9 s
     - No
   * - ``"gfp"``
     - Large minimum distance and small empty gaps; fast.
     - Points tend to drift toward the boundary; higher discrepancy and weaker
       projections.
     - 0.1 s
     - Yes
   * - ``"best-candidate"``
     - Largest minimum distance and smallest empty gaps in the benchmark below.
     - Same boundary drift as ``"gfp"`` with higher discrepancy; runtime grows
       quickly with ``n``.
     - 4.6 s
     - Yes
   * - ``"maxpro"``
     - Best projection spread across all subsets of dimensions.
     - Slowest method; minimum distance and discrepancy sit between the other
       two groups.
     - 5.7 s
     - Yes

Times are for 1,000 points in six dimensions with default configs (mean of
three seeds on Apple Silicon). ``"maxpro"`` runtime varies with the seed and
machine; see :doc:`maxpro` for how to trade speed against quality.

Measured quality
~~~~~~~~~~~~~~~~

Mean over seeds 0 to 4 for 64 points in six dimensions with default configs
(see :doc:`metrics` for what each metric measures). The best value in each
column is in bold.

.. list-table::
   :header-rows: 1
   :widths: 20 16 16 16 16 16

   * - Method
     - Minimum distance (higher is better)
     - Covering radius (lower)
     - Centered discrepancy (lower)
     - 2-D projection min distance (higher)
     - MaxPro criterion (lower)
   * - ``"sobol"``
     - 0.305
     - 0.871
     - 0.00534
     - 0.0138
     - 76.0
   * - ``"lhs"``
     - 0.310
     - 0.880
     - **0.00432**
     - 0.0120
     - 75.4
   * - ``"gfp"``
     - 0.581
     - 0.848
     - 0.0641
     - 0.00208
     - 310
   * - ``"best-candidate"``
     - **0.623**
     - **0.801**
     - 0.0935
     - 0.00237
     - 335
   * - ``"maxpro"``
     - 0.383
     - 0.882
     - 0.0220
     - **0.0192**
     - **34.4**

Notice how the methods fall into three clear groups:

- ``"sobol"`` and ``"lhs"`` are the most uniform overall.
- ``"gfp"`` and ``"best-candidate"`` push points farthest apart and leave the
  smallest empty gaps, but have much higher centered discrepancy and closer
  points in 2-D projections.
- ``"maxpro"`` has the best projections and sits between the other two groups
  on minimum distance and uniformity.

No single method wins on every metric, and the gaps depend on the dimension and
number of points—for instance, with 128 points in ten dimensions, the centered
discrepancy of ``"best-candidate"`` was 26 times that of ``"sobol"``.

To reproduce the table on your own machine (exact values depend on NumPy and
SciPy versions):

.. code-block:: python

   import numpy as np
   import optiseed

   space = optiseed.Space([[0.0, 1.0]] * 6)
   for method in optiseed.list_methods():
       reports = [optiseed.evaluate(optiseed.sample(64, space, method, seed=seed))
                  for seed in range(5)]
       print(method, np.mean([r.min_distance for r in reports]),
             np.mean([r.covering_radius for r in reports]),
             np.mean([r.centered_discrepancy for r in reports]),
             np.mean([r.projection_2d_min_distance for r in reports]),
             np.mean([r.maxpro_criterion for r in reports]))

.. _choosing-mixed-spaces:

Mixed parameter spaces
----------------------

When a :class:`~optiseed.api.Space` contains any non-continuous parameter
(:doc:`../parameter-types`), all five sampling methods and all three
augmentation methods work directly on the mixed space while preserving the
following guarantees:

- **Equal-probability level mapping.** Non-continuous columns map uniform
  coordinates in ``[0, 1]`` through equal-width bins, so a uniform coordinate
  gives every level the same probability :math:`1 / m` (even when numeric
  levels are unevenly spaced). On binary grids (Sobol' and PCG64), level
  counts per bin differ by at most one for :math:`m \le 2^{20}` (relative
  bias at most :math:`2^{-10}` on the 30-bit Sobol' grid); larger integer
  ranges (:math:`m > 2^{20}`) draw extra PCG64 digits for exact equal
  probability on a uniform grid. Note that a short unscrambled Sobol' prefix
  need not have uniform level counts. This is a property of the coordinate
  mapping, not of the generated points. When every column is non-continuous,
  candidate pools and the Sobol' fallback draw uniformly from the
  combinations not used yet, so level frequencies follow the remaining
  combinations: in ``Boolean`` × ``Integer(0, 2)`` with existing rows
  ``(False, 0)`` and ``(False, 1)``, most remaining combinations have
  ``True``. Criterion-driven methods (``"gfp"``, ``"best-candidate"``, and
  ``"maxpro"``) then score candidates by their criterion, which can strongly
  favor certain levels (for example, points farther from existing points).
- **Uniqueness of new rows.** In mixed spaces, :func:`~optiseed.api.sample` and
  :func:`~optiseed.api.augment` always return distinct new rows (and new rows
  never duplicate existing rows in ``augment``). Continuous-only spaces keep
  their existing behavior unchanged.
- **Finite capacity of discrete products.** If every column is non-continuous,
  the space has :math:`M = \prod_k m_k` distinct combinations. Requesting
  :math:`n > M` in ``sample`` (or :math:`n_{\text{new}} > M - E` in ``augment``,
  where :math:`E` is the number of distinct existing rows) raises
  :class:`ValueError` before drawing any random numbers.

Method behavior in mixed spaces:

``"lhs"``
   Best choice when **marginal balance across levels** matters. For each
   non-continuous column with :math:`m` levels and :math:`n = qm + r`, ``"lhs"``
   assigns :math:`q + 1` points to :math:`r` randomly chosen levels and
   :math:`q` points to the rest, so level counts differ by at most 1 (and
   :math:`n < m` has no repeated levels). Continuous columns keep exact
   one-point-per-stratum coverage in the latent unit-cube coordinates (though
   extremely narrow floating-point bounds can collapse adjacent strata after
   scaling). ``random-cd`` runs before discretization; on
   finite discrete products, duplicate rows are repaired without losing level
   balance.
``"sobol"``
   Fast and preserves its **prefix**: calling ``sample`` with a larger ``n`` and
   the same space, config, and seed keeps the leading rows unchanged, even when
   deduplicating or falling back to unused combinations in a finite discrete
   product. Low-discrepancy balance is not guaranteed for non-power-of-two level
   counts or after deduplication/fallback.
``"gfp"`` and ``"best-candidate"``
   Score candidates in returned coordinates using the mixed Euclidean distance
   :math:`D` (normalized numeric gaps and mismatch ``1`` for nominal columns;
   see :doc:`metrics`). When the space has both numeric and nominal columns,
   :math:`D` alone would let points with different levels repeat the same
   numeric values. Each candidate is therefore scored by the smaller of its
   nearest :math:`D` and :math:`\kappa N`, where :math:`N` is its nearest
   distance over the numeric columns only and
   :math:`\kappa = 1.5 \min(T, n)^{1/p}`, with :math:`T` nominal-level
   combinations, :math:`p` numeric columns, and :math:`n` points in the final
   design (including existing points). Ties go to the larger :math:`D`. This
   keeps the numeric projection of the whole design space-filling, as in
   optimal sliced Latin hypercube designs (Ba, Myers, and Brenneman 2015), at
   the cost of a slightly smaller ``min_distance`` and a slightly larger
   ``covering_radius``, since both metrics measure :math:`D`. ``select`` with
   ``"maximin"`` uses the same scoring rule. On finite discrete products,
   candidate pools are drawn without replacement up to the remaining capacity.
``"maxpro"``
   Starts from a balanced mixed LHS (or greedy MaxPro initialization in
   ``augment``), optimizes the mixed MaxPro criterion of Joseph, Gul, and Ba
   (2020) (see :doc:`metrics`) by column swaps that reject duplicate rows, and
   runs Stage 2 L-BFGS-B refinement on continuous columns only (skipped when
   there are no continuous columns).

.. doctest::

   >>> import optiseed
   >>> mixed = optiseed.Space.from_parameters((
   ...     optiseed.Continuous("rate", 0.0, 1.0),
   ...     optiseed.Integer("depth", 1, 5),
   ...     optiseed.Categorical("solver", ("a", "b", "c")),
   ...     optiseed.Boolean("flag"),
   ... ))
   >>> lhs_design = optiseed.sample(10, mixed, "lhs", seed=0)
   >>> counts = [sum(r["solver"] == s for r in lhs_design.to_records()) for s in ("a", "b", "c")]
   >>> max(counts) - min(counts) <= 1
   True
   >>> first = optiseed.sample(4, mixed, "sobol", seed=0)
   >>> extended = optiseed.sample(8, mixed, "sobol", seed=0)
   >>> bool((extended.points[:4] == first.points).all())
   True
