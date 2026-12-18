Quality metrics
===============

:func:`~optiseed.api.evaluate` and :func:`~optiseed.api.evaluate_points`
return a :class:`~optiseed.api.QualityReport` with five space-filling metrics.
For continuous-only spaces, before computing any metric ``optiseed`` scales
each dimension from its bounds to 0–1 normalized coordinates (called the unit
cube in :meth:`Space.to_unit_cube <optiseed.api.Space.to_unit_cube>`), so the
results do not depend on the units of your parameters (a log-scale parameter is
normalized on its log scale; see :doc:`../parameter-types`). Mixed spaces
use per-column normalized differences instead (see
:ref:`metrics-mixed-spaces` below).

Centered discrepancy (``centered_discrepancy``)
   Measures how far the points are from perfectly uniform across all dimensions
   and subspaces (Hickernell, 1998). **Lower is better.** Computed with
   ``scipy.stats.qmc.discrepancy(points, method="CD")``. Returns ``None`` for
   mixed spaces (shown as **not applicable** in the GUI), because categorical
   and boolean columns have no numeric order and discrete columns are not
   compared against a continuous uniform distribution.

   .. note::

      SciPy's ``"CD"`` returns the *squared* centered L2 discrepancy, and its
      scale depends on the number of dimensions. Only compare
      ``centered_discrepancy`` between point sets with the same dimension.

   .. diagram:: metric-cd

Minimum distance (``min_distance``)
   The smallest Euclidean distance between any two points. **Higher is
   better.** It is ``0.0`` if two points coincide and ``None`` when there is
   only a single point. Larger values mean no two experiments waste budget
   right next to each other.

   .. diagram:: metric-min-distance

Covering radius (``covering_radius``)
   The size of the largest empty gap: how far the spot farthest from every
   point is from its nearest point in 0–1 normalized coordinates (also called
   the fill distance or minimax-distance criterion):

   .. math::

      h(D) = \max_{x \in [0, 1]^d} \min_{1 \le i \le n} \lVert x - p_i \rVert_2.

   Intuitively, it is the radius of the largest empty ball whose center lies
   inside the normalized search space (the ball itself may extend beyond it).
   **Lower is better.** Unlike ``min_distance`` (which rewards keeping points
   apart), ``covering_radius`` penalizes big unexplored gaps—which matters when
   seeding an optimizer. It is defined even for a single point.

   .. diagram:: metric-covering-radius

   ``optiseed`` computes a deterministic lower-bound estimate of the covering
   radius by checking distances from a fixed set of probe points in 0–1
   normalized coordinates. The estimate is accurate in low dimensions (and
   exact whenever the farthest spot is a corner in low dimensions), but becomes
   less accurate as the number of dimensions grows because any finite probe set
   covers a high-dimensional space more sparsely. Only compare
   ``covering_radius`` between point sets of the same dimension.

   .. note::

      Because the estimate is a deterministic lower bound based on fixed probe
      points, the true covering radius is always at least the reported value.

Minimum distance over 2-D projections (``projection_2d_min_distance``)
   The smallest distance between any two points when looking at only two
   parameters at a time (a **projection**), taken over every pair of
   dimensions. **Higher is better.** It catches points that look far apart in
   the full space but nearly overlap when you look at just two parameters.
   Returns ``None`` when ``n_dim < 2`` or for a single point.

   .. diagram:: metric-projection

MaxPro criterion (``maxpro_criterion``)
   A measure of how well points stay spread out across every combination of
   parameters (the criterion :math:`\psi` from :doc:`maxpro`). **Lower is
   better.** In continuous-only spaces, returns ``inf`` if any two points share
   an exact coordinate in any dimension (in mixed spaces, only shared
   continuous coordinates produce ``inf``; see :ref:`metrics-mixed-spaces`
   below), and ``None`` for a single point.

   .. diagram:: metric-maxpro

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

.. _metrics-mixed-spaces:

Mixed parameter spaces
----------------------

When a :class:`~optiseed.api.Space` contains any non-continuous parameter
(:doc:`../parameter-types`), metrics are computed directly from per-column
normalized differences :math:`\delta_{ijk}`:

- **Numeric columns** (:class:`~optiseed.api.Continuous`,
  :class:`~optiseed.api.Integer`, :class:`~optiseed.api.Discrete`): the
  absolute difference divided by the declared range (``upper - lower``, or
  ``levels[-1] - levels[0]`` for ``Discrete``), so :math:`\delta_{ijk} \in [0, 1]`. For
  example, in ``Discrete("step", (0.1, 0.2, 1.0))``, the gap between ``0.1``
  and ``0.2`` is :math:`1 / 9`. For a log-scale ``Continuous``, the
  difference of the logarithms is divided by ``log(upper) - log(lower)``
  instead: in ``Continuous("x", 1, 100, scale="log")``, the gap between ``1``
  and ``10`` is :math:`1 / 2`.
- **Categorical and boolean columns** (:class:`~optiseed.api.Categorical`,
  :class:`~optiseed.api.Boolean`): ``0`` when two points have the same value
  and ``1`` when they differ. Because these differences depend only on
  equality, reordering category labels never changes ``min_distance``,
  ``projection_2d_min_distance``, ``maxpro_criterion``, or an exact
  ``covering_radius`` (an estimated probe-based ``covering_radius`` can vary
  with label order).

The mixed distance between points :math:`i` and :math:`j` is
:math:`D_{ij} = \sqrt{\sum_{k=1}^{p} \delta_{ijk}^2}`, so every column has the
same maximum contribution of ``1``:

- ``centered_discrepancy`` is always ``None`` (shown as **not applicable** in
  the GUI).
- ``min_distance`` and ``projection_2d_min_distance`` use :math:`D_{ij}` (over
  all columns and over every column pair, respectively).
- ``covering_radius`` is the largest nearest-neighbor mixed distance :math:`D`
  from the probe points. When every column is non-continuous and there are at
  most ``16384`` total combinations, ``optiseed`` checks every combination for
  an exact covering radius; otherwise it uses 16,384 probe points (a
  deterministic lower bound).
- ``maxpro_criterion`` uses equation (9) of Joseph, Gul, and Ba (2020):

  .. math::

     \psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j}
         \prod_{k=1}^{p} (\delta_{ijk} + a_k)^{-2} \right]^{1/p},

  with :math:`a_k = 0` for :class:`~optiseed.api.Continuous`,
  :math:`a_k = 1 / m_k` for :class:`~optiseed.api.Integer` and
  :class:`~optiseed.api.Discrete` (:math:`m_k` declared levels), and
  :math:`a_k = 1 / L_k` for :class:`~optiseed.api.Categorical` (:math:`L_k`
  declared labels) and :class:`~optiseed.api.Boolean` (:math:`L_k = 2`).
  Sharing a continuous coordinate still produces ``inf``, whereas sharing an
  integer, discrete, categorical, or boolean level incurs a finite penalty
  based on the number of levels.

.. doctest::

   >>> mixed = optiseed.Space.from_parameters((
   ...     optiseed.Continuous("rate", 0.0, 1.0),
   ...     optiseed.Categorical("solver", ("a", "b", "c")),
   ...     optiseed.Boolean("flag"),
   ... ))
   >>> pts = mixed.from_records([
   ...     {"rate": 0.0, "solver": "a", "flag": False},
   ...     {"rate": 1.0, "solver": "b", "flag": True},
   ... ])
   >>> mixed_report = optiseed.evaluate_points(pts, space=mixed)
   >>> mixed_report.centered_discrepancy is None
   True
   >>> round(mixed_report.min_distance, 6)
   1.732051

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

Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments with
multiple types of factors: the MaxPro approach. *Journal of Quality
Technology*, 52(4), 343–354.
