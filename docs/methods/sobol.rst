Sobol' sequence
===============

Method name ``"sobol"``, config :class:`~optiseed.api.SobolConfig`.

How it works
------------

The Sobol' sequence is a low-discrepancy sequence that fills the search space
more evenly than plain random sampling. ``optiseed`` takes the first ``n``
points from :class:`scipy.stats.qmc.Sobol` and scales them to your space.

Use ``"sobol"`` when you want a very fast, uniform design—especially when the
number of points ``n`` is a power of two (such as 8, 16, 32, or 64) or when
you plan to extend the design later by calling :func:`~optiseed.api.sample`
again with the same seed and a larger ``n`` (see :doc:`../augment`).

.. raw:: html
   :file: _diagrams/sobol.html

Options and trade-offs
----------------------

``scramble`` (default ``True``)
   Randomizes the sequence using the effective seed while preserving its
   low-discrepancy balance. With ``scramble=False``, the sequence is completely
   deterministic and starts at the lower corner (the origin in the unit cube),
   so ``seed`` has no effect.

**Power-of-two sample sizes.** Sobol' sequences achieve their best balance when
``n`` is a power of two. Non-power-of-two sample sizes are supported (up to
SciPy's ``2**30`` sequence limit), though they are slightly less evenly
balanced. If you need an arbitrary sample size with
even coverage along every dimension, consider :doc:`lhs`.

Example
-------

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [0.0, 1.0]])
   >>> design = optiseed.sample(4, space, "sobol",
   ...                          config=optiseed.SobolConfig(scramble=False), seed=0)
   >>> design.points.tolist()
   [[0.0, 0.0], [0.5, 0.5], [0.75, 0.25], [0.25, 0.75]]

Reference
---------

Sobol', I. M. (1967). On the distribution of points in a cube and the
approximate evaluation of integrals. *USSR Computational Mathematics and
Mathematical Physics*, 7(4), 86–112.
