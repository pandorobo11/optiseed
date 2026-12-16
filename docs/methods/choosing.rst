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

#. **Do you have constraints or a fixed list of allowed points?** If you have
   constraints (such as ``x0 + x1 <= 1``), generate feasible points with
   :func:`~optiseed.api.feasible_candidates` and pick a subset with
   :func:`~optiseed.api.select` (see :doc:`../constraints`). If only points from
   a fixed list are allowed (such as available materials or precomputed
   simulations), call :func:`~optiseed.api.select` directly (see
   :doc:`../select`). Pass any completed experiments as ``existing``, and choose
   ``"maximin"`` (default) for spacing or ``"maxpro"`` for projections.

   Otherwise, use :func:`~optiseed.api.sample` or :func:`~optiseed.api.augment`
   directly—they already handle integer, discrete, categorical, and boolean
   parameters (:doc:`../parameter-types`) and can place points anywhere in the
   search space.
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
(:doc:`../parameter-types`)—a **mixed space**—all five sampling methods and all
three augmentation methods work directly, with these guarantees:

- **Distinct new rows:** :func:`~optiseed.api.sample` and
  :func:`~optiseed.api.augment` always return distinct new rows (and new rows
  never repeat existing rows in ``augment``).
- **Capacity limit:** When every parameter is non-continuous, the space holds a
  finite number of distinct combinations—the product of the number of **levels**
  (allowed values) across all parameters. Asking for more new points than remain
  available raises :class:`ValueError`.

How each method behaves in a mixed space:

``"lhs"``
   Keeps level counts balanced in every non-continuous parameter: the counts of
   any two levels differ by at most 1 (and when ``n`` is smaller than the number
   of levels, no level is repeated).
``"sobol"``
   Fast and keeps its prefix: calling :func:`~optiseed.api.sample` again with a
   larger ``n`` and the same space, config, and seed leaves the leading rows
   unchanged. Level counts are not guaranteed to be balanced, especially after
   repeated rows are removed; use ``"lhs"`` when balanced level counts matter.
``"gfp"`` and ``"best-candidate"``
   Space points apart using both numeric differences and category or boolean
   mismatches (see :doc:`metrics`). When a space mixes numeric parameters with
   categorical or boolean parameters, they—and :func:`~optiseed.api.select` with
   ``"maximin"``—also keep the numeric parameters well spread instead of letting
   points with different labels reuse the same numeric values.
``"maxpro"``
   Optimizes the mixed MaxPro criterion across all parameters and runs
   continuous refinement on the continuous parameters only (skipped when there
   are no continuous parameters).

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
