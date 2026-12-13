Maximum projection designs
==========================

Method name ``"maxpro"``, config :class:`~optiseed.api.MaxProConfig`.

Criterion
---------

For :math:`n` points :math:`x_1, \dots, x_n` in :math:`p` dimensions, the
maximum projection criterion of Joseph, Gul and Ba (2015), eq. (5), is

.. math::

   \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
       \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}.

Minimizing :math:`\psi` keeps points apart in the projections onto every
subspace, not only in the full space: if any pair of points comes close in
some coordinate, the product in the denominator becomes small. If a pair
shares a coordinate exactly, :math:`\psi` is infinite. The reported criterion uses
log-sum-exp to avoid overflow.

.. raw:: html
   :file: _diagrams/maxpro-projection.html

Algorithm
---------

The optimization follows Section 3 of the paper in two stages:

1. **Latin hypercube annealing.** Start from a scrambled Latin hypercube and
   run ``swap_iterations`` steps of simulated annealing. Each step swaps two
   entries of one randomly chosen column, which keeps the Latin hypercube
   property, and is accepted when :math:`\log \psi` does not increase, or
   otherwise with probability :math:`\exp(-\Delta / T)`. The temperature
   :math:`T` decreases geometrically from ``5e-2`` to ``5e-4`` (in units of
   :math:`\log \psi`). Because worse swaps can be accepted, the best design
   seen, including the initial one, is the result of the stage.
2. **Continuous refinement** (``continuous=True``). Starting from the stage 1
   result, minimize :math:`\log \psi` over all coordinates with
   :func:`scipy.optimize.minimize` (``method="L-BFGS-B"``,
   bounds :math:`[0, 1]` for every coordinate, at most ``max_iterations``
   iterations). The refined design is used only when it improves
   :math:`\psi`; non-convergence is not an error.

.. raw:: html
   :file: _diagrams/maxpro-stages.html

The result is therefore never worse than the initial Latin hypercube. With
``n = 1``, :math:`\psi` is undefined (there are no pairs) and nothing can be
swapped, so the single point of the initial Latin hypercube is returned and
both stages are skipped.

For thousands of points, try ``continuous=False`` first. Annealing uses
:math:`O(n p)` memory plus bounded blocks and normally takes :math:`O(n p)`
time per swap. Initialization, checks for numerical drift and the final
comparison each take :math:`O(n^2 p)` time, as does each evaluation during
continuous refinement. Limit ``max_iterations`` if refinement is expensive.

Each swap reuses the log differences for both affected rows by exchanging
the contributions of the chosen column. Continuous refinement computes
the objective and gradient together in bounded blocks, using direct products
of coordinate differences. If a product is too small for safe division, the
evaluation runs again in the log domain. The final comparison always uses
the log domain. Rounding differences can change the optimizer's path and
the points returned for a fixed seed across versions.

Choosing the swap budget
------------------------

By default, ``swap_iterations=None`` sets the annealing budget to
``min(max(10 * n_free * n_dim, 1000), 60000)``. Here ``n_free`` is the
number of points to generate or add and ``n_dim`` is the number of
dimensions. In augmentation, existing points contribute to the cost of a
swap and only the new points count toward the budget. The design and its
saved JSON record the resolved integer. When a design JSON contains
``"swap_iterations": null``, loading it resolves the budget by the same rule.

More swap attempts take longer and generally give a lower MaxPro criterion.
With continuous refinement enabled, the automatic budget took about 0.3 s
for 200 points, 1.3 s for 500 points and 4.7 s for 1000 points in
six-dimensional sampling benchmarks on Apple Silicon.

Augmentation starts with a greedy placement. If that placement is already
strong, extra swaps can increase runtime while returning the same points.
In benchmarks with 100 existing points and 100 new points in six dimensions,
1,000 swaps, the automatic budget, and ``25 * n_free * n_dim`` gave the same
:math:`\psi`. With fewer new points in higher dimensions, extra swaps helped.
Across those same three budgets, :math:`\psi` went from 23.38 to 23.25 to
22.28 for 10 existing and 20 new points in eight dimensions, and from 15.34
to 14.88 to 14.66 for 5 existing and 12 new points in twelve dimensions.
These values are means over 5 seeds of :math:`\psi` computed over the pairs
that include at least one new point. Over all pairs, as
:func:`~optiseed.api.evaluate` reports it, the eight-dimensional case gives
23.09, 22.96 and 22.02.

For a higher-quality design when runtime allows, try an explicit budget of
25 to 50 times ``n_free * n_dim`` and set ``max_iterations=600`` for
continuous refinement. Explicit budgets can exceed the automatic cap. To
reproduce the previous default with the same seed, other settings and
software versions, set ``swap_iterations=1000``.

Example
-------

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
   >>> config = optiseed.MaxProConfig(swap_iterations=200, max_iterations=50)
   >>> design = optiseed.sample(8, space, "maxpro", config=config, seed=0)
   >>> start = optiseed.sample(
   ...     8, space, "lhs", config=optiseed.LHSConfig(optimization=None), seed=0)
   >>> bool(optiseed.evaluate(design).maxpro_criterion
   ...      < optiseed.evaluate(start).maxpro_criterion)
   True

Reference
---------

Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371–380.
