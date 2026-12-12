Choosing a method
=================

This page helps you pick a method. The flowchart covers the usual cases; the
comparison below it shows what each method is good and bad at, with measured
values. When two methods both look suitable, generate both and compare them
on your own space with :func:`~optiseed.api.evaluate` or the GUI's
**Compare methods** tab (:doc:`../gui`).

Flowchart
---------

Start at the top and follow the first question you answer with *yes*.

.. raw:: html

   <style>
     .osf { display: flex; flex-direction: column; margin: 1rem 0 1.5rem; }
     .osf-start {
       align-self: flex-start; padding: .35rem 1rem; border-radius: 999px;
       background: var(--pst-color-surface); border: 1px solid var(--pst-color-border);
       color: var(--pst-color-text-base); font-weight: 600;
     }
     .osf-row, .osf-no, .osf-end {
       display: grid; grid-template-columns: minmax(0, 1fr) 3.5rem minmax(0, 1fr);
     }
     .osf-row { align-items: center; }
     .osf-q, .osf-r { border-radius: .375rem; padding: .6rem .9rem; line-height: 1.5; }
     .osf-q {
       border: 1px solid var(--pst-color-border); border-left: 4px solid var(--pst-color-info);
       background: var(--pst-color-surface); color: var(--pst-color-text-base);
     }
     .osf-q strong { display: block; }
     .osf-q small, .osf-r small { display: block; color: var(--pst-color-text-muted); }
     .osf-r {
       border: 1px solid var(--pst-color-success);
       background: var(--pst-color-success-bg); color: var(--pst-color-text-base);
     }
     .osf-r.osf-other { border-color: var(--pst-color-secondary); background: var(--pst-color-secondary-bg); }
     .osf-r.osf-default { border-color: var(--pst-color-primary); background: var(--pst-color-primary-bg); }
     .osf-r ul { margin: .25rem 0 0; padding-left: 1.2rem; }
     .osf-r li { margin: .1rem 0; }
     .osf-yes { position: relative; height: 1.5rem; }
     .osf-yes::before {
       content: ""; position: absolute; left: .25rem; right: .6rem; top: 50%;
       border-top: 2px solid var(--pst-color-success);
     }
     .osf-yes::after {
       content: ""; position: absolute; right: .1rem; top: calc(50% - 6px);
       border: 6px solid transparent; border-left: 9px solid var(--pst-color-success); border-right: 0;
     }
     .osf-yes span, .osf-no span { font-size: .75rem; font-weight: 600; }
     .osf-yes span {
       position: absolute; left: 0; right: 0; top: -1rem; text-align: center;
       color: var(--pst-color-success);
     }
     .osf-no { height: 2.2rem; }
     .osf-no > div { position: relative; }
     .osf-no > div:first-child::before {
       content: ""; position: absolute; left: 50%; top: 2px; bottom: 9px;
       border-left: 2px solid var(--pst-color-text-muted);
     }
     .osf-no > div:first-child::after {
       content: ""; position: absolute; left: calc(50% - 5px); bottom: 1px;
       border: 5px solid transparent; border-top: 8px solid var(--pst-color-text-muted); border-bottom: 0;
     }
     .osf-no span {
       position: absolute; left: calc(50% + .6rem); top: .5rem; white-space: nowrap;
       color: var(--pst-color-text-muted);
     }
     @media (max-width: 600px) {
       .osf-row, .osf-no, .osf-end { grid-template-columns: minmax(0, 1fr); }
       .osf-yes { height: 2rem; }
       .osf-yes::before { left: 1.5rem; right: auto; top: 2px; bottom: 9px; border-top: 0; border-left: 2px solid var(--pst-color-success); }
       .osf-yes::after { left: calc(1.5rem - 5px); right: auto; top: auto; bottom: 1px; border: 5px solid transparent; border-top: 8px solid var(--pst-color-success); border-bottom: 0; }
       .osf-yes span { left: 2.2rem; right: auto; top: .45rem; text-align: left; }
       .osf-no { margin-top: .6rem; }
       .osf-no > div:first-child::before { left: 1.5rem; }
       .osf-no > div:first-child::after { left: calc(1.5rem - 5px); }
       .osf-no span { left: 2.2rem; }
       .osf-no > div:not(:first-child) { display: none; }
     }
   </style>
   <div class="osf" role="group" aria-label="Flowchart for choosing a method">
     <div class="osf-start">Start: you need initial points for an optimizer</div>
     <div class="osf-no" aria-hidden="true"><div></div><div></div><div></div></div>

     <div class="osf-row">
       <div class="osf-q"><strong>1. Is part of the box not allowed, or do some factors take only certain values?</strong>
         <small>A constraint such as x0 + x1 &le; 1, an integer factor, a fixed pool of materials</small></div>
       <div class="osf-yes"><span>yes</span></div>
       <div class="osf-r osf-other">Choose from candidates with <a href="../select.html"><code>select</code></a>.
         <small>Pass the allowed points (for example feasible points from
         <code>feasible_candidates</code>, or a grid); it picks a well-spread subset.
         Points you already have go in <code>existing</code>.</small></div>
     </div>
     <div class="osf-no"><div><span>no: the whole box is allowed</span></div><div></div><div></div></div>

     <div class="osf-row">
       <div class="osf-q"><strong>2. Do you already have points?</strong>
         <small>Earlier experiments, hand-picked points, another tool's output</small></div>
       <div class="osf-yes"><span>yes</span></div>
       <div class="osf-r osf-other">Add points with <a href="../augment.html"><code>augment</code></a>; the existing points are kept.
         <ul>
           <li>Only some factors may matter: <code>maxpro</code></li>
           <li>Spacing first, up to about 1000 points: <code>best-candidate</code></li>
           <li>Spacing first, many points or speed matters: <code>gfp</code></li>
         </ul></div>
     </div>
     <div class="osf-no"><div><span>no: generate from scratch</span></div><div></div><div></div></div>

     <div class="osf-row">
       <div class="osf-q"><strong>3. Several factors, and only some of them may matter?</strong>
         <small>And a few seconds of computation per design is acceptable</small></div>
       <div class="osf-yes"><span>yes</span></div>
       <div class="osf-r"><a href="maxpro.html"><code>maxpro</code></a>
         <small>Spread in every projection onto a subset of factors. The slowest method.</small></div>
     </div>
     <div class="osf-no"><div><span>no</span></div><div></div><div></div></div>

     <div class="osf-row">
       <div class="osf-q"><strong>4. Is keeping points far apart the priority?</strong>
         <small>The smallest distance between two points matters most</small></div>
       <div class="osf-yes"><span>yes</span></div>
       <div class="osf-r">
         <ul style="margin-top:0">
           <li>Up to about 1000 points: <a href="best-candidate.html"><code>best-candidate</code></a></li>
           <li>More points, or speed matters: <a href="gfp.html"><code>gfp</code></a></li>
         </ul>
         <small>Both push points toward the boundary and spread worse in projections.</small></div>
     </div>
     <div class="osf-no"><div><span>no</span></div><div></div><div></div></div>

     <div class="osf-row">
       <div class="osf-q"><strong>5. Can the number of points be a power of two?</strong>
         <small>8, 16, 32, 64, &hellip;</small></div>
       <div class="osf-yes"><span>yes</span></div>
       <div class="osf-r"><a href="sobol.html"><code>sobol</code></a>
         <small>Low discrepancy and instant.</small></div>
     </div>
     <div class="osf-no"><div><span>no</span></div><div></div><div></div></div>

     <div class="osf-end">
       <div class="osf-r osf-default"><a href="lhs.html"><code>lhs</code></a>, the choice when unsure
         <small>Every factor is evenly covered on its own; the defaults work well.</small></div>
     </div>
   </div>

The questions in words:

#. **Constraints or discrete values.** :func:`~optiseed.api.select`
   (:doc:`../select`) chooses from candidates you supply, so it works for any
   region you can list points of; see :ref:`select-constraints`. Pass points
   you already have as ``existing``. Ask this first: the other methods,
   ``augment`` included, place points anywhere in the box and ignore
   constraints.
#. **Existing points.** Points you already have are kept by
   :func:`~optiseed.api.augment` (:doc:`../augment`). Use ``"maxpro"`` when
   only some factors may matter, ``"best-candidate"`` when spacing comes
   first and you add up to about 1000 points, and ``"gfp"`` for more points
   or when speed matters.
#. **Only some factors may matter.** Optimization problems often have many
   factors of which a few drive the result. ``"maxpro"`` keeps points apart in
   every projection onto a subset of factors, so the design stays useful
   whichever factors turn out to matter. It is the slowest method: a few
   seconds for 1000 points (see the times below).
#. **Spacing first.** ``"best-candidate"`` and ``"gfp"`` gave the largest
   minimum distance and the smallest covering radius in the benchmark below,
   at the cost of uniformity and projections. Use ``"best-candidate"`` up to
   about 1000 points; its cost grows quickly with ``n``, so use ``"gfp"`` for
   more points or when speed matters.
#. **Otherwise.** ``"sobol"`` and ``"lhs"`` are both fast and uniform. The
   balance properties of Sobol' points hold when ``n`` is a power of two;
   ``"lhs"`` covers every factor evenly for any ``n``.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 16 30 30 12 12

   * - Method
     - Strengths
     - Weaknesses
     - Time, 1000 points
     - ``augment``
   * - ``"sobol"``
     - Low discrepancy; good projections; practically instant.
     - Best balanced only when ``n`` is a power of two; small minimum distance.
     - < 0.01 s
     - No
   * - ``"lhs"``
     - Each factor is split into ``n`` intervals with one point in each, for
       any ``n``; low discrepancy.
     - Small minimum distance; pairs of factors are not controlled directly.
     - 0.9 s
     - No
   * - ``"gfp"``
     - Large minimum distance and small covering radius; fast.
     - Points move toward the boundary: high discrepancy and poor
       projections.
     - 0.1 s
     - Yes
   * - ``"best-candidate"``
     - Largest minimum distance and smallest covering radius in the
       benchmark below.
     - Same weaknesses as ``"gfp"``, with higher discrepancy; cost grows
       with :math:`n^3`.
     - 4.6 s
     - Yes
   * - ``"maxpro"``
     - Best MaxPro criterion in the benchmark below: spread in projections
       onto subsets of factors.
     - The slowest method; minimum distance and discrepancy between the
       other two groups.
     - 5.7 s
     - Yes

Times are for 1000 points in six dimensions with default configs, the mean of
three seeds on Apple Silicon (arm64). ``"maxpro"`` time varies with the seed
and the machine; see :doc:`maxpro` for how to trade time against quality.

Measured quality
~~~~~~~~~~~~~~~~

Mean over seeds 0 to 4 of 64 points in six dimensions with default configs
(:doc:`metrics` describes each metric). The best value in each column is in
bold.

.. list-table::
   :header-rows: 1
   :widths: 20 16 16 16 16 16

   * - Method
     - Minimum distance (higher is better)
     - Covering radius (lower)
     - Centered discrepancy (lower)
     - 2-D projection minimum distance (higher)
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

The methods fall into three groups. ``"sobol"`` and ``"lhs"`` are the most
uniform. ``"gfp"`` and ``"best-candidate"`` keep points farthest apart and
leave the smallest gaps, but their centered discrepancy is more than ten
times higher and their points come close in two-factor projections.
``"maxpro"`` has the best projections and lies between the two groups in
minimum distance and discrepancy. No method is best on every metric, and the gaps change with
the dimension and the number of points: with 128 points in ten dimensions,
the centered discrepancy of ``"best-candidate"`` was 26 times that of
``"sobol"``.

To reproduce the table (the values depend on NumPy and SciPy versions, the
times also on the machine):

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
