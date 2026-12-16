Sobol' sequence
===============

Sobol' is a very fast method that spreads points uniformly across the whole
search space. Use it when you want uniform coverage—especially when the number
of points ``n`` is a power of two (such as 8, 16, 32, or 64) or when you plan
to add more points later by calling :func:`~optiseed.api.sample` again with the
same **seed** (the starting value of the random number generator) and a larger
``n`` (see :doc:`../augment`).

Method name: ``"sobol"``, config: :class:`~optiseed.api.SobolConfig`.

How it works
------------

The Sobol' sequence is a low-discrepancy sequence—a structured sequence built
to fill the search space much more evenly than plain random draws. ``optiseed``
takes the first ``n`` points from :class:`scipy.stats.qmc.Sobol` and scales
them to your space.

.. diagram:: sobol

Options and trade-offs
----------------------

``scramble`` (default ``True``)
   Randomizes the sequence (scrambling) with the seed while keeping its even
   balance. With ``scramble=False``, the sequence is completely deterministic
   and starts at the lower corner (``0`` on every axis in 0–1 normalized
   coordinates), so in a space of only continuous parameters ``seed`` has no
   effect (in a mixed space the seed can still change some points).

**Power-of-two sample sizes.** Sobol' sequences achieve their best balance when
``n`` is a power of two. Other sizes are also supported (up to SciPy's
``2**30`` limit), though they are slightly less evenly balanced. If you need an
arbitrary number of points with even coverage along every dimension, consider
:doc:`lhs`.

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
