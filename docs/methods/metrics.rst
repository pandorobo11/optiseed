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

   .. raw:: html
      :file: _diagrams/metric-cd.html

Minimum distance (``min_distance``)
   The smallest Euclidean distance between two points. Higher is better;
   ``0`` when two points coincide and ``None`` for a single point.

   .. raw:: html
      :file: _diagrams/metric-min-distance.html

Covering radius (``covering_radius``)
   The covering radius, also called the fill distance or the minimax-distance
   criterion (Johnson, Moore & Ylvisaker, 1990; Pronzato & Müller, 2012):

   .. math::

      h(D) = \max_{x \in [0, 1]^d} \min_{1 \le i \le n} \lVert x - p_i \rVert_2,

   the distance from the point of the cube farthest from the design to its
   nearest design point, that is, the radius of the largest empty ball
   centred in the cube. Lower is better. It is defined for a single point.
   ``min_distance`` rewards points that are far apart; the covering radius
   instead penalizes large regions that no point explores, which matters
   when the design seeds an optimizer.

   .. raw:: html
      :file: _diagrams/metric-covering-radius.html

   The maximum over the cube is estimated deterministically: the
   nearest-design-point distance is evaluated with a
   :class:`scipy.spatial.KDTree` at a fixed probe set and the largest
   distance is reported. The probes are the first :math:`2^{14} = 16384`
   points of a *scrambled* Sobol' sequence, plus the :math:`2^d` corners of
   the cube when :math:`d \le 10`. The scrambling uses a PCG64 generator
   seeded with a fixed 128-bit ``SeedSequence`` entropy (at least
   :math:`2^{64}`), which no optiseed seed (an integer in :math:`[0, 2^{63})`)
   can reproduce. This avoids the systematic collapse to zero that a probe
   set equal to an optiseed design (such as an unscrambled Sobol' design)
   would cause; isolated coordinates may still coincide by chance, which
   does not affect the estimate materially. Above SciPy's Sobol'
   dimension limit (21201) the Sobol' points are replaced by
   :math:`2^{14}` uniform points from the same fixed generator. Probes are
   generated and queried in batches of at most 1024 rows, so memory stays
   bounded in high dimensions. The probe set depends only on the dimension
   and is fixed for given NumPy and SciPy versions, the same reproducibility
   guarantee as the samplers.

   .. note::

      The reported value is a *lower bound* of the true covering radius (up
      to floating-point rounding), because every probe lies in the cube. In
      one and two dimensions it is close to the true value (exact whenever
      the farthest point is a corner), but a fixed number of probes covers a
      high-dimensional cube ever more sparsely, so the estimate can degrade
      as the dimension grows. Compare it only between point sets of the same
      dimension.

Minimum distance over 2-D projections (``projection_2d_min_distance``)
   The smallest pairwise distance over the projections onto every pair of
   dimensions. Higher is better. It reveals points that are far apart in the
   full space but nearly coincide in some pair of coordinates. ``None`` when
   ``n_dim < 2`` or for a single point.

   .. raw:: html
      :file: _diagrams/metric-projection.html

MaxPro criterion (``maxpro_criterion``)
   :math:`\psi` of eq. (5) in :doc:`maxpro`. Lower is better; ``inf`` when two
   points share a coordinate and ``None`` for a single point.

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
