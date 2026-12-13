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

.. raw:: html

   <style>
     .osf-root { container-type: inline-size; margin: 1rem 0 1.5rem; }
     .osf svg { display: block; width: 100%; max-width: 760px; height: auto; }
     .osf-mobile { display: none; }
     @container (max-width: 639px) {
       .osf { display: none; }
       .osf-mobile { display: block; }
     }
     .osf .ln { fill: none; stroke: var(--pst-color-text-muted); stroke-width: 1.6; }
     .osf .ah { fill: var(--pst-color-text-muted); }
     .osf .lbl { font: 600 12px var(--pst-font-family-base); fill: var(--pst-color-text-muted); }
     .osf .lbl-yes { fill: var(--pst-color-success); }
     .osf-b {
       box-sizing: border-box; height: 100%; overflow: hidden; border-radius: .375rem;
       padding: .4rem .6rem; font-size: 13px; line-height: 1.4; color: var(--pst-color-text-base);
       border: 1px solid var(--pst-color-border); background: var(--pst-color-surface);
     }
     .osf-b strong { display: block; }
     .osf-b small { display: block; font-size: 12px; color: var(--pst-color-text-muted); }
     .osf-b code { font-size: 12px; white-space: nowrap; }
     .osf-start { border-radius: 999px; text-align: center; font-weight: 600; padding: .35rem .6rem; }
     .osf-q { border-left: 4px solid var(--pst-color-info); }
     .osf-fn { border-color: var(--pst-color-secondary); background: var(--pst-color-secondary-bg); }
     .osf-leaf { border-color: var(--pst-color-success); background: var(--pst-color-success-bg); }
     .osf-leaf .osf-pri {
       display: block; font-size: 11px; font-weight: 700; letter-spacing: .04em;
       text-transform: uppercase; color: var(--pst-color-text-muted); margin-bottom: .2rem;
     }
     .osf-leaf ul { margin: 0; padding-left: 1rem; }
     .osf-leaf li { margin: .1rem 0; }
     .osf-tree, .osf-tree ul { list-style: none; margin: 0; padding: 0; }
     .osf-tree ul { margin-left: .8rem; }
     .osf-tree li { position: relative; margin: 0; padding-top: .45rem; }
     .osf-tree ul > li { padding-left: 1.2rem; }
     .osf-tree ul > li::before {
       content: ""; position: absolute; left: 0; top: 0; bottom: 0;
       border-left: 2px solid var(--pst-color-text-muted);
     }
     .osf-tree ul > li:last-child::before { bottom: auto; height: 1.35rem; }
     .osf-tree ul > li::after {
       content: ""; position: absolute; left: 0; top: 1.35rem; width: 1rem;
       border-top: 2px solid var(--pst-color-text-muted);
     }
     .osf-tree .osf-b { height: auto; }
     .osf-edge { font-size: 12px; font-weight: 600; color: var(--pst-color-text-muted); margin-right: .3rem; }
     .osf-edge-yes { color: var(--pst-color-success); }
   </style>
   <div class="osf-root">
   <div class="osf">
   <svg viewBox="0 0 760 566" role="group" aria-label="Decision tree for choosing a method">
     <defs>
       <marker id="osf-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
         <path class="ah" d="M0,0 L10,5 L0,10 z"/>
       </marker>
     </defs>
     <g aria-hidden="true">
       <path class="ln" d="M480,34 V64" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M320,101 H254" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M480,136 V184" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M480,246 V274 M142,274 H544 M142,274 V294 M544,274 V294" />
       <path class="ln" d="M142,280 V294" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M544,280 V294" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M142,352 V378 M68,378 H216 M68,378 V398 M216,378 V398"/>
       <path class="ln" d="M68,384 V398" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M216,384 V398" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M544,352 V378 M396,378 H692 M396,378 V398 M692,378 V398"/>
       <path class="ln" d="M396,384 V398" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M544,384 V398" marker-end="url(#osf-arrow)"/>
       <path class="ln" d="M692,384 V398" marker-end="url(#osf-arrow)"/>
       <text class="lbl lbl-yes" x="287" y="94" text-anchor="middle">yes</text>
       <text class="lbl" x="490" y="166">no</text>
       <text class="lbl lbl-yes" x="300" y="268" text-anchor="middle">yes</text>
       <text class="lbl" x="512" y="268" text-anchor="middle">no</text>
     </g>

     <foreignObject x="380" y="0" width="200" height="34">
       <div class="osf-b osf-start">Start</div>
     </foreignObject>

     <foreignObject x="320" y="66" width="320" height="70">
       <div class="osf-b osf-q"><strong>Is part of the box not allowed?</strong>
         <small>A constraint such as x0 + x1 &le; 1, integer factors, or a fixed pool of candidates</small></div>
     </foreignObject>

     <foreignObject x="0" y="45" width="252" height="114">
       <div class="osf-b osf-fn"><strong><a href="../constraints.html">Constraints</a> &amp; <a href="../select.html"><code>select</code></a></strong>
         <small>Generate allowed points with <code>feasible_candidates</code> or supply a grid/pool,
         then pick a well-spread subset. Pass existing points as <code>existing</code>.</small></div>
     </foreignObject>

     <foreignObject x="320" y="186" width="320" height="60">
       <div class="osf-b osf-q"><strong>Do you already have points?</strong>
         <small>Earlier experiments or hand-picked points</small></div>
     </foreignObject>

     <foreignObject x="0" y="296" width="284" height="56">
       <div class="osf-b osf-fn"><strong><a href="../augment.html"><code>augment</code></a>: add points</strong>
         <small>Existing points are kept. What matters most?</small></div>
     </foreignObject>

     <foreignObject x="328" y="296" width="432" height="56">
       <div class="osf-b osf-fn"><strong><code>sample</code>: generate from scratch</strong>
         <small>What matters most?</small></div>
     </foreignObject>

     <foreignObject x="0" y="400" width="136" height="164">
       <div class="osf-b osf-leaf"><span class="osf-pri">Projections</span>
         <a href="maxpro.html"><code>maxpro</code></a>
         <small>Only some factors may matter</small></div>
     </foreignObject>

     <foreignObject x="148" y="400" width="136" height="164">
       <div class="osf-b osf-leaf"><span class="osf-pri">Spacing</span>
         <ul><li><a href="best-candidate.html"><code>best-candidate</code></a> up to ~1000 points</li>
           <li><a href="gfp.html"><code>gfp</code></a> beyond, faster</li></ul></div>
     </foreignObject>

     <foreignObject x="328" y="400" width="136" height="164">
       <div class="osf-b osf-leaf"><span class="osf-pri">Projections</span>
         <a href="maxpro.html"><code>maxpro</code></a>
         <small>Only some factors may matter. Slowest method.</small></div>
     </foreignObject>

     <foreignObject x="476" y="400" width="136" height="164">
       <div class="osf-b osf-leaf"><span class="osf-pri">Spacing</span>
         <ul><li><a href="best-candidate.html"><code>best-candidate</code></a> up to ~1000 points</li>
           <li><a href="gfp.html"><code>gfp</code></a> beyond, faster</li></ul>
         <small>Points drift toward the boundary.</small></div>
     </foreignObject>

     <foreignObject x="624" y="400" width="136" height="164">
       <div class="osf-b osf-leaf"><span class="osf-pri">Uniformity, or unsure</span>
         <ul><li><a href="sobol.html"><code>sobol</code></a> if n is 8, 16, 32, &hellip;</li>
           <li><a href="lhs.html"><code>lhs</code></a> for any n</li></ul></div>
     </foreignObject>
   </svg>
   </div>
   <ul class="osf-tree osf-mobile" aria-label="Decision tree for choosing a method">
     <li><div class="osf-b osf-q"><strong>Is part of the box not allowed?</strong>
       <small>A constraint such as x0 + x1 &le; 1, integer factors, or a fixed pool of candidates</small></div>
       <ul>
         <li><span class="osf-edge osf-edge-yes">yes</span>
           <div class="osf-b osf-fn"><strong><a href="../constraints.html">Constraints</a> &amp; <a href="../select.html"><code>select</code></a></strong>
             <small>Generate allowed points with <code>feasible_candidates</code> or supply a grid/pool, then pick a well-spread subset. Pass existing points as <code>existing</code>.</small></div></li>
         <li><span class="osf-edge">no</span>
           <div class="osf-b osf-q"><strong>Do you already have points?</strong>
             <small>Earlier experiments or hand-picked points</small></div>
           <ul>
             <li><span class="osf-edge osf-edge-yes">yes</span>
               <div class="osf-b osf-fn"><strong><a href="../augment.html"><code>augment</code></a>: add points</strong>
                 <small>Existing points are kept. What matters most?</small></div>
               <ul>
                 <li><div class="osf-b osf-leaf"><span class="osf-pri">Projections</span>
                   <a href="maxpro.html"><code>maxpro</code></a><small>Only some factors may matter</small></div></li>
                 <li><div class="osf-b osf-leaf"><span class="osf-pri">Spacing</span>
                   <a href="best-candidate.html"><code>best-candidate</code></a> up to ~1000 points,
                   <a href="gfp.html"><code>gfp</code></a> beyond</div></li>
               </ul></li>
             <li><span class="osf-edge">no</span>
               <div class="osf-b osf-fn"><strong><code>sample</code>: generate from scratch</strong>
                 <small>What matters most?</small></div>
               <ul>
                 <li><div class="osf-b osf-leaf"><span class="osf-pri">Projections</span>
                   <a href="maxpro.html"><code>maxpro</code></a><small>Only some factors may matter. Slowest method.</small></div></li>
                 <li><div class="osf-b osf-leaf"><span class="osf-pri">Spacing</span>
                   <a href="best-candidate.html"><code>best-candidate</code></a> up to ~1000 points,
                   <a href="gfp.html"><code>gfp</code></a> beyond<small>Points drift toward the boundary.</small></div></li>
                 <li><div class="osf-b osf-leaf"><span class="osf-pri">Uniformity, or unsure</span>
                   <a href="sobol.html"><code>sobol</code></a> if n is 8, 16, 32, &hellip;;
                   <a href="lhs.html"><code>lhs</code></a> for any n</div></li>
               </ul></li>
           </ul></li>
       </ul></li>
   </ul>
   </div>

In plain words:

#. **Is part of the box not allowed?** If you have constraints (such as
   ``x0 + x1 <= 1``), generate feasible points with
   :func:`~optiseed.api.feasible_candidates` and pick a subset with
   :func:`~optiseed.api.select` (see :doc:`../constraints`). If you already
   have a discrete grid or fixed list of candidates, call
   :func:`~optiseed.api.select` directly (see :doc:`../select`). Pass any
   completed experiments as ``existing``. Check this first: ``sample`` and
   ``augment`` place points anywhere in the box and ignore constraints.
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
