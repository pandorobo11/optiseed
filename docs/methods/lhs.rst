Latin hypercube sampling
========================

Method name ``"lhs"``, config :class:`~optiseed.api.LHSConfig`.

Algorithm
---------

Each dimension is divided into ``n`` intervals of equal probability, and the
design places exactly one point in each interval of every dimension; the
pairing of intervals across dimensions is a random permutation per dimension.
With ``scramble=True`` (the default) each point is placed uniformly within its
cell; with ``scramble=False`` it is placed at the cell center.

With ``optimization="random-cd"`` (the default), the sample is improved with
SciPy's ``random-cd`` scheme: two entries of the same column are swapped, and
the swap is kept when it lowers the centered discrepancy (see
:doc:`metrics`). Swapping within a column keeps the Latin hypercube property.
The procedure stops once a fixed number of consecutive swaps bring no
improvement; that limit is internal to SciPy and has no public parameter.
``optimization=None`` returns the unoptimized Latin hypercube.

.. raw:: html
   :file: _diagrams/lhs.html

``optiseed`` delegates to :class:`scipy.stats.qmc.LatinHypercube` with the
generator of the effective seed.

Example
-------

.. doctest::

   >>> import numpy as np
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
