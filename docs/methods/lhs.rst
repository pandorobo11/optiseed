Latin hypercube sampling
========================

Latin hypercube sampling (LHS) is a fast, reliable default that covers every
parameter evenly for any number of points. Use it when you want uniform
coverage without being tied to powers of two.

Method name: ``"lhs"``, config: :class:`~optiseed.api.LHSConfig`.

How it works
------------

Latin hypercube sampling divides each dimension into ``n`` equal intervals and
places exactly one point in each interval along every dimension, pairing the
intervals at random across dimensions. This guarantees that every individual
parameter is covered evenly for any number of points ``n``. ``optiseed``
generates the points with :class:`scipy.stats.qmc.LatinHypercube` using the
seed used (the starting value of the random number generator).

.. diagram:: lhs

Options and trade-offs
----------------------

``optimization`` (default ``"random-cd"``)
   Improves the initial Latin hypercube by swapping values within columns and
   keeping swaps that lower the **centered discrepancy**—how far the points are
   from perfectly uniform (see :doc:`metrics`)—while keeping one point per
   interval. Set ``optimization=None`` for a faster, unoptimized Latin
   hypercube.
``scramble`` (default ``True``)
   Places each point randomly inside its interval. With ``scramble=False``,
   every point is placed at the exact center of its interval.

Example
-------

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [0.0, 1.0]])
   >>> config = optiseed.LHSConfig(optimization=None, scramble=False)
   >>> design = optiseed.sample(4, space, "lhs", config=config, seed=0)
   >>> [sorted(column) for column in design.points.T.tolist()]
   [[0.125, 0.375, 0.625, 0.875], [0.125, 0.375, 0.625, 0.875]]

References
----------

McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). Comparison of three
methods for selecting values of input variables in the analysis of output from
a computer code. *Technometrics*, 21(2), 239–245.

Damblin, G., Couplet, M., & Iooss, B. (2013). Numerical studies of
space-filling designs: optimization of Latin Hypercube Samples and
subprojection properties. *Journal of Simulation*, 7(4), 276–289.
