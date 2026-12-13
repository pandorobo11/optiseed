Quality metrics
===============

:func:`~optiseed.api.evaluate` and :func:`~optiseed.api.evaluate_points`
return a :class:`~optiseed.api.QualityReport` with five space-filling metrics.
Before computing any metric, ``optiseed`` scales each dimension from its bounds
to ``[0, 1]`` (the unit cube) using :meth:`Space.to_unit_cube
<optiseed.api.Space.to_unit_cube>`, so the results do not depend on the units
or scales of your parameters.

Centered discrepancy (``centered_discrepancy``)
   Measures how evenly the points are spread compared to a perfectly uniform
   distribution across all dimensions and subspaces (Hickernell, 1998).
   **Lower is better.** Computed with
   ``scipy.stats.qmc.discrepancy(points, method="CD")``.

   .. note::

      SciPy's ``"CD"`` returns the *squared* centered L2 discrepancy, and its
      scale depends on the number of dimensions. Only compare
      ``centered_discrepancy`` between designs with the same dimension.

   .. raw:: html
      :file: _diagrams/metric-cd.html

Minimum distance (``min_distance``)
   The smallest Euclidean distance between any two points in the design.
   **Higher is better.** It is ``0.0`` if two points coincide and ``None`` when
   there is only a single point. Larger values mean no two experiments waste
   budget right next to each other.

   .. raw:: html
      :file: _diagrams/metric-min-distance.html

Covering radius (``covering_radius``)
   Measures the largest empty gap left unexplored in the unit cube (also called
   the fill distance or minimax-distance criterion):

   .. math::

      h(D) = \max_{x \in [0, 1]^d} \min_{1 \le i \le n} \lVert x - p_i \rVert_2.

   Intuitively, it is the radius of the largest empty ball centered inside the
   unit cube that contains no design point. **Lower is better.** Unlike
   ``min_distance`` (which rewards keeping points apart), ``covering_radius``
   penalizes big unexplored holes—which matters when seeding an optimizer. It
   is defined even for a single point.

   .. raw:: html
      :file: _diagrams/metric-covering-radius.html

   ``optiseed`` computes a deterministic lower-bound estimate of the covering
   radius by checking distances from a fixed set of probe points in the unit
   cube. The estimate is accurate in low dimensions (and exact whenever the
   farthest point is a corner in low dimensions), but becomes less accurate as
   the number of dimensions grows because any finite probe set covers a
   high-dimensional cube more sparsely. Only compare ``covering_radius``
   between designs of the same dimension.

   .. note::

      Because the estimate is a deterministic lower bound based on fixed probe
      points, the true covering radius is always at least the reported value.

Minimum distance over 2-D projections (``projection_2d_min_distance``)
   The smallest distance between any two points after projecting the design
   onto every pair of dimensions. **Higher is better.** It catches points that
   look far apart in the full space but nearly overlap when you look at just
   two parameters. Returns ``None`` when ``n_dim < 2`` or for a single point.

   .. raw:: html
      :file: _diagrams/metric-projection.html

MaxPro criterion (``maxpro_criterion``)
   The maximum projection score :math:`\psi` from :doc:`maxpro`, measuring
   how well points stay separated across *every* subset of dimensions.
   **Lower is better.** Returns ``inf`` if any two points share an exact
   coordinate in any dimension, and ``None`` for a single point.

   .. raw:: html
      :file: _diagrams/metric-maxpro.html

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
   >>> optiseed.evaluate_points([[5.0, 5.0]], space=space).covering_radius
   0.7071067811865476
   >>> optiseed.evaluate_points([[0.0, 0.0], [5.0, 0.0]], space=space).maxpro_criterion
   inf

References
----------

Hickernell, F. J. (1998). A generalized discrepancy and quadrature error bound.
*Mathematics of Computation*, 67(221), 299–322.

Fang, K. T., Lin, D. K. J., Winker, P., & Zhang, Y. (2000). Uniform design:
Theory and application. *Technometrics*, 42(3), 237–248.

Johnson, M. E., Moore, L. M., & Ylvisaker, D. (1990). Minimax and maximin
distance designs. *Journal of Statistical Planning and Inference*, 26(2),
131–148.

Pronzato, L., & Müller, W. G. (2012). Design of computer experiments: space
filling and beyond. *Statistics and Computing*, 22(3), 681–701.

Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
computer experiments. *Biometrika*, 102(2), 371–380.
