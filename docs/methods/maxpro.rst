Maximum projection designs
==========================

Method name ``"maxpro"``, config :class:`~optiseed.api.MaxProConfig`.

What it optimizes
-----------------

For :math:`n` points :math:`x_1, \dots, x_n` in :math:`p` dimensions, the
maximum projection (MaxPro) criterion of Joseph, Gul, and Ba (2015) is

.. math::

   \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
       \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}.

Minimizing :math:`\psi` keeps points well separated not only in the full space
but also when projected onto any subset of dimensions: if two points get close
in even one coordinate, the product in the denominator shrinks and the score
rises sharply. If two points share an exact coordinate, :math:`\psi` is
infinite.

Use ``"maxpro"`` when you have several parameters and suspect only a subset of
them strongly affect your objective, so every 1-D, 2-D, and higher projection
matters.

.. raw:: html
   :file: _diagrams/maxpro-projection.html

How it works
------------

``"maxpro"`` optimizes the design in two stages:

1. **Latin hypercube annealing.** Starting from a scrambled Latin hypercube,
   the algorithm runs ``swap_iterations`` simulated-annealing steps. Each step
   swaps two values within a randomly chosen column—preserving the Latin
   hypercube structure—and keeps track of the best design seen.
2. **Continuous refinement** (when ``continuous=True``, the default). Starting
   from the Stage 1 result, SciPy's L-BFGS-B optimizer refines all coordinates
   within :math:`[0, 1]` for up to ``max_iterations`` iterations. The refined
   result is kept only if it improves :math:`\psi`.

.. raw:: html
   :file: _diagrams/maxpro-stages.html

Because each stage keeps only improvements over the best design found so far,
the returned design is never worse than the initial Latin hypercube. For
``n = 1``, there are no point pairs to compare, so both stages are skipped and
a single point is returned.

Options and tuning
------------------

``swap_iterations`` (default ``None``)
   Number of simulated-annealing swaps in Stage 1. When left as ``None``,
   ``optiseed`` chooses an automatic budget based on the design size:
   ``min(max(10 * n_free * n_dim, 1000), 60000)``, where ``n_free`` is the
   number of points being generated (or added during augmentation) and
   ``n_dim`` is the number of dimensions. The resolved integer is recorded in
   ``design.config``.
``continuous`` (default ``True``)
   Whether to run Stage 2 continuous refinement.
``max_iterations`` (default ``200``)
   Maximum number of L-BFGS-B iterations in Stage 2.

**Trading speed for quality:**

- **Faster runs on large designs:** For thousands of points, Stage 2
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
