Sobol' sequence
===============

Method name ``"sobol"``, config :class:`~optiseed.api.SobolConfig`.

Algorithm
---------

The Sobol' sequence is a low-discrepancy sequence built from binary generator
matrices, one per dimension. ``optiseed`` takes the first ``n`` points of the
sequence from :class:`scipy.stats.qmc.Sobol`.

With ``scramble=True`` (the default), SciPy applies a random linear matrix
scramble (LMS) and a digital random shift, both drawn from the generator of
the effective seed. With ``scramble=False`` the sequence is deterministic and
starts at the origin, so the seed has no effect.

The balance properties of Sobol' points hold for prefixes whose length is a
power of two. Other values of ``n`` are allowed, but the prefix is then less
evenly balanced. SciPy's warning about this is suppressed and documented here
instead.

.. raw:: html
   :file: _diagrams/sobol.html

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
