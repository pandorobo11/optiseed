Quality metrics
===============

:func:`~optiseed.api.evaluate` and :func:`~optiseed.api.evaluate_points`
return a :class:`~optiseed.api.QualityReport`. Every metric is computed on the
points mapped to the unit cube with :meth:`Space.to_unit_cube
<optiseed.api.Space.to_unit_cube>`, so the values do not depend on the units
of the search space.

Centered discrepancy (``centered_discrepancy``)
   Measures how far the empirical distribution of the points deviates from
   the uniform distribution, taking all subspaces into account (Hickernell,
   1998). Lower is better. The value is
   ``scipy.stats.qmc.discrepancy(points, method="CD")``.

   .. note::

      SciPy's ``"CD"`` is the *squared* centered L2 discrepancy (no square
      root is taken), and its value depends on the dimension: even the best
      possible designs have different values in different dimensions. Only
      compare it between point sets of the same dimension.

Minimum distance (``min_distance``)
   The smallest Euclidean distance between two points. Higher is better;
   ``0`` when two points coincide and ``None`` for a single point.

Minimum distance over 2-D projections (``projection_2d_min_distance``)
   The smallest pairwise distance over the projections onto every pair of
   dimensions. Higher is better. It reveals points that are far apart in the
   full space but nearly coincide in some pair of coordinates. ``None`` when
   ``n_dim < 2`` or for a single point.

MaxPro criterion (``maxpro_criterion``)
   :math:`\psi` of eq. (5) in :doc:`maxpro`. Lower is better; ``inf`` when two
   points share a coordinate and ``None`` for a single point.

Example
-------

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [0.0, 10.0]])
   >>> report = optiseed.evaluate_points([[0.0, 0.0], [5.0, 10.0], [10.0, 5.0]],
   ...                                   space=space)
   >>> report.min_distance
   0.7071067811865476
   >>> report.min_distance == report.projection_2d_min_distance
   True
   >>> optiseed.evaluate_points([[0.0, 0.0], [5.0, 0.0]], space=space).maxpro_criterion
   inf

References
----------

Hickernell, F. J. (1998). A generalized discrepancy and quadrature error bound.
*Mathematics of Computation*, 67(221), 299–322.

Fang, K. T., Lin, D. K. J., Winker, P., & Zhang, Y. (2000). Uniform design:
Theory and application. *Technometrics*, 42(3), 237–248.

Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371–380.
