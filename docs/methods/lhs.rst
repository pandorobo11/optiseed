Latin hypercube sampling
========================

Method name ``"lhs"``, config :class:`~optiseed.api.LHSConfig`.

How it works
------------

Latin hypercube sampling divides each dimension into ``n`` equal intervals and
places exactly one point in each interval along every dimension, pairing the
intervals randomly across dimensions. This guarantees that every individual
dimension is covered evenly for any sample size ``n``.

Use ``"lhs"`` as a reliable, fast default when you want uniform coverage for
any number of points (not only powers of two). ``optiseed`` generates the
design using :class:`scipy.stats.qmc.LatinHypercube` with the generator built
from the effective seed.

.. raw:: html
   :file: _diagrams/lhs.html

Options and trade-offs
----------------------

``optimization`` (default ``"random-cd"``)
   Improves the initial Latin hypercube by swapping values within columns and
   keeping swaps that lower the centered discrepancy (see :doc:`metrics`),
   while preserving the one-point-per-interval property. Set
   ``optimization=None`` for a faster, unoptimized Latin hypercube.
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
