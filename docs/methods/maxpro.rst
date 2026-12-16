Maximum projection designs
==========================

MaxPro keeps points well spread out not only across all parameters together,
but also in every **projection** (when you look at only two parameters, or any
smaller group of parameters, at a time). Use it when you have several
parameters and suspect that only a few of them strongly affect your objective,
so every 1-D, 2-D, and higher projection matters.

Method name: ``"maxpro"``, config: :class:`~optiseed.api.MaxProConfig`.

What it optimizes
-----------------

For :math:`n` points :math:`x_1, \dots, x_n` in :math:`p` dimensions, the
**MaxPro criterion** of Joseph, Gul, and Ba (2015)—a measure of how well points
stay spread out across every combination of parameters (lower is better)—is

.. math::

   \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
       \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}.

Minimizing :math:`\psi` keeps points well separated not only in the full space
but also when projected onto any subset of dimensions: if two points get close
in even one coordinate, the product in the denominator shrinks and :math:`\psi`
rises sharply. If two points share an exact coordinate in a continuous
parameter, :math:`\psi` is infinite.

.. diagram:: maxpro-projection

How it works
------------

``"maxpro"`` optimizes the points in two stages:

1. **Latin hypercube annealing.** Starting from a scrambled Latin hypercube,
   the algorithm runs ``swap_iterations`` simulated-annealing steps. Each step
   swaps two values within a randomly chosen column—keeping one point per
   interval along every dimension—and tracks the best result seen.
2. **Continuous refinement** (when ``continuous=True``, the default). Starting
   from the Stage 1 result, SciPy's L-BFGS-B optimizer refines all continuous
   coordinates within :math:`[0, 1]` for up to ``max_iterations`` iterations.
   The refined result is kept only if it lowers :math:`\psi`.

.. diagram:: maxpro-stages

Because each stage keeps only improvements over the best result found so far,
the returned points are never worse than the initial Latin hypercube. For
``n = 1``, there are no point pairs to compare, so both stages are skipped and
a single point is returned.

Options and tuning
------------------

``swap_iterations`` (default ``None``)
   Number of simulated-annealing swaps in Stage 1. When left as ``None``,
   ``optiseed`` chooses an automatic budget based on the problem size:
   ``min(max(10 * n_free * n_dim, 1000), 60000)``, where ``n_free`` is the
   number of points being generated (or added with
   :func:`~optiseed.api.augment`) and ``n_dim`` is the number of dimensions.
   The chosen integer is recorded in ``design.config``.
``continuous`` (default ``True``)
   Whether to run Stage 2 continuous refinement.
``max_iterations`` (default ``200``)
   Maximum number of L-BFGS-B iterations in Stage 2.

**Trading speed for quality:**

- **Faster runs on large point sets:** For thousands of points, Stage 2
  continuous refinement can become slow. Try setting ``continuous=False``
  first, or lower ``max_iterations``.
- **Higher quality when runtime allows:** Increase ``swap_iterations`` to
  roughly ``25``–``50 * n_free * n_dim`` (explicit values may exceed the
  automatic cap of ``60000``) and raise ``max_iterations`` (for example,
  ``600``).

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
