.. _select-constraints:
.. _constraints:

Generating points under constraints
===================================

When parts of your search space are not allowed—for example, due to safety
limits, physical rules, or budget trade-offs like ``x1 + 10*x2 <= 100``—combine
:func:`~optiseed.api.feasible_candidates` with :func:`~optiseed.api.select`
(:doc:`select`):

1. Generate a pool of feasible candidates in the original values of your space
   with :func:`~optiseed.api.feasible_candidates`.
2. Pick a well-spaced subset from that pool with :func:`~optiseed.api.select`.

Generating constrained points
-----------------------------

Write constraints using the parameter names and original values of your
:class:`~optiseed.api.Space` and pass them to
:func:`~optiseed.api.feasible_candidates`:

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[20.0, 80.0], [1.0, 5.0]], ("x1", "x2"))
   >>> n = 8
   >>> pool = optiseed.feasible_candidates(space, "x1 + 10*x2 <= 100", 10 * n, seed=0)
   >>> initial = optiseed.select(pool.points, n, space=space)
   >>> initial.points.shape
   (8, 2)
   >>> bool((initial.points[:, 0] + 10 * initial.points[:, 1] <= 100.0).all())
   True

To add new points around completed experiments inside the constrained region,
pass those points as ``existing`` to :func:`~optiseed.api.select`. Only the
newly selected points are returned; ``existing`` points guide placement and are
not filtered by the constraint:

.. doctest::

   >>> extra = optiseed.select(pool.points, 4, space=space, existing=initial.points)
   >>> extra.points.shape
   (4, 2)

Pool size and search limit
--------------------------

- **Pool size:** Start with about ``10 * n`` feasible candidates when selecting
  ``n`` points. Much larger pools can push ``"maximin"`` selections toward the
  boundary of the feasible region and reduce uniformity.
- **Linear inequalities narrow the search:** For text constraints,
  :func:`~optiseed.api.feasible_candidates` reads linear inequality lines (such
  as ``x1 + 10*x2 <= 100`` or ``0 <= x1 - x2 <= 3``) and automatically narrows
  the search range of continuous parameters before generating and filtering
  candidates. The pool stays uniform over the feasible region in 0–1
  normalized coordinates (so log-scale parameters stay spread evenly over
  orders of magnitude). Non-linear lines (functions, powers, products of
  parameters, ``or``, categorical or boolean conditions) and Python callables do
  not narrow the range and are filtered by testing candidates as usual. If the linear inequalities appear to have no
  solution inside the bounds, the search range is not narrowed; when the search
  limit is then used up without any point satisfying the constraint, the error
  message says that the linear lines appear to have no solution.
- **Tested points and feasible fraction:** ``pool.n_evaluated``,
  ``pool.n_accepted``, and ``pool.feasible_fraction`` count only the candidates
  actually tested (across both phases when ``"auto"`` uses both rejection and
  hit-and-run). When linear inequalities narrow the search range,
  ``feasible_fraction`` is the accepted share of those tested candidates rather
  than of the whole search space.
- **Too few feasible points:** By default,
  :func:`~optiseed.api.feasible_candidates` tests up to ``2**20`` candidates
  per phase before raising :class:`ValueError`. For text constraints in a space
  where every parameter is a linear-scale :class:`~optiseed.api.Continuous`
  parameter, the default ``sampler="auto"`` switches to ``"hit-and-run"`` if
  rejection uses up its limit. If it still cannot collect enough points, write
  restrictions as linear inequalities or equalities where possible, try
  ``FeasibleConfig(sampler="hit-and-run")`` directly on narrow linear regions,
  raise ``max_candidates`` (for example,
  ``config=optiseed.FeasibleConfig(max_candidates=2**22)``), lower the pool
  size, or relax the constraint.
- **All non-continuous parameters:** When every parameter is non-continuous, the
  space has a finite number of combinations. Once all combinations have been
  tried, raising ``max_candidates`` does not help—lower the requested count or
  relax the constraint instead.
- **Reproducibility:** The returned :class:`~optiseed.api.FeasibleCandidates`
  records the seed used in ``pool.seed``. Passing that seed back with the same
  inputs reproduces the same candidate pool (see :doc:`reproducibility`).

.. _sampling-method:

Sampling method and linear equalities
-------------------------------------

:class:`~optiseed.api.FeasibleConfig` accepts a ``sampler`` option
(``"auto"``, ``"rejection"``, or ``"hit-and-run"``) that controls how
:func:`~optiseed.api.feasible_candidates` generates candidates:

- ``"auto"`` (default): tries ``"rejection"`` first, so fixed-seed pools stay
  unchanged whenever rejection collects enough points. If rejection uses up
  ``max_candidates`` on a supported space and text
  constraint, the accepted points are kept and ``"hit-and-run"`` fills the rest
  with its own ``max_candidates`` limit (so up to twice ``max_candidates``
  points may be tested). When the constraint includes any numeric linear
  equality, ``"auto"`` goes straight to ``"hit-and-run"``.
- ``"rejection"``: tests Sobol' points in the narrowed box and keeps those that
  pass. It never switches to hit-and-run and does not accept numeric
  equalities.
- ``"hit-and-run"``: walks chains inside the linear inequalities and
  equalities—rescaling the region and starting chains from different interior
  points so narrow, elongated, and tilted regions are covered evenly—then
  filters each step by any remaining non-linear lines.

**Scope and uniformity:** ``"hit-and-run"``, numeric linear equalities, and the
``"auto"`` fallback require a text constraint (or
:class:`~optiseed.api.ConstraintExpression`) in a space where every parameter
is a linear-scale :class:`~optiseed.api.Continuous` parameter. Log-scale
``Continuous`` parameters, non-continuous parameters (``Integer``,
``Discrete``, ``Categorical``, ``Boolean``), and Python callables are not
supported: in those cases ``"auto"`` only tests random points (rejection), and
requesting ``"hit-and-run"`` or numeric linear equalities raises
:class:`ValueError`. Because the chains are finite, a hit-and-run pool is
approximately uniform rather than strictly uniform; this is fine for picking
well-spaced points with :func:`~optiseed.api.select`.

``pool.sampler`` records which method produced the pool: ``"rejection"``,
``"hit-and-run"``, or ``"both"`` (when ``"auto"`` used both phases).

Linear equalities are useful for mixture designs where components sum to a
fixed total:

.. doctest::

   >>> import numpy as np
   >>> mixture = optiseed.Space([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], ("a", "b", "c"))
   >>> mix_pool = optiseed.feasible_candidates(mixture, "a + b + c == 1", 60, seed=0)
   >>> mix_pool.sampler
   'hit-and-run'
   >>> bool(np.allclose(mix_pool.points.sum(axis=1), 1.0))
   True
   >>> optiseed.select(mix_pool.points, 6, space=mixture).points.shape
   (6, 3)

Mixed parameter constraints
---------------------------

In a mixed space (see :doc:`parameter-types`), categorical label checks and
boolean logic combine freely with numeric inequalities:

.. doctest::

   >>> mixed = optiseed.Space.from_parameters((
   ...     optiseed.Continuous("rate", 0.0, 1.0),
   ...     optiseed.Integer("depth", 1, 5),
   ...     optiseed.Categorical("solver", ("a", "b", "c")),
   ...     optiseed.Boolean("flag"),
   ... ))
   >>> rule = '(solver == "a" and flag) or (solver != "c" and depth <= 3)'
   >>> mixed_pool = optiseed.feasible_candidates(mixed, rule, 20, seed=0)
   >>> all(
   ...     (r["solver"] == "a" and r["flag"])
   ...     or (r["solver"] != "c" and r["depth"] <= 3)
   ...     for r in mixed.to_records(mixed_pool.points)
   ... )
   True
   >>> optiseed.parse_constraint("flag + 1 > 0", mixed)
   Traceback (most recent call last):
   ...
   ValueError: line 1, column 1: expected numeric column, got nominal column

In mixed spaces, :func:`~optiseed.api.feasible_candidates` skips repeated
feasible rows so every candidate in the pool is distinct.

Using a custom Python function
------------------------------

For rules that are easier to write in Python than as text expressions—such as
calling a simulation helper or checking complex geometry—pass a vectorized
callable to :func:`~optiseed.api.feasible_candidates`. The callable receives a
read-only NumPy array of shape ``(m, n_dim)`` in original values (with numeric
codes for categorical and boolean columns, as in ``design.points``; see
:doc:`parameter-types`) and must return a 1-D boolean NumPy array of shape
``(m,)``:

.. doctest::

   >>> import numpy as np
   >>> def in_ring(points):
   ...     r2 = (points[:, 0] - 50.0) ** 2 + (10.0 * (points[:, 1] - 3.0)) ** 2
   ...     return (r2 >= 100.0) & (r2 <= 400.0)
   >>> ring_pool = optiseed.feasible_candidates(space, in_ring, 60, seed=0)
   >>> optiseed.select(ring_pool.points, 6, space=space).points.shape
   (6, 2)

Filtering your own candidates
-----------------------------

If you already have a candidate set (for example, a fixed grid or a CSV of
available experiments), compile a text constraint with
:func:`~optiseed.api.parse_constraint` and call it on your array to get a
boolean mask:

.. doctest::

   >>> test = optiseed.parse_constraint("x1 + 10*x2 <= 100", space)
   >>> candidates = np.array([[20.0, 1.0], [80.0, 5.0], [60.0, 3.0]])
   >>> allowed = candidates[test(candidates)]
   >>> allowed.tolist()
   [[20.0, 1.0], [60.0, 3.0]]
   >>> chosen = optiseed.select(allowed, 1, space=space)

.. _evaluating-constrained-points:

Evaluating constrained points
-----------------------------

Evaluating constrained points over the whole search space is misleading:
``covering_radius`` is dominated by the disallowed part of the space, and a
design that ignores the constraint can look better. Pass either ``constraint``
or ``reference_points`` to :func:`~optiseed.api.evaluate_points` (or
:func:`~optiseed.api.evaluate`)—the two options are mutually exclusive:

- **Pass** ``constraint`` (a text expression,
  :class:`~optiseed.api.ConstraintExpression`, or callable, as in
  :func:`~optiseed.api.feasible_candidates`) when points may lie anywhere in a
  feasible region with positive volume. ``covering_radius`` is estimated only
  inside that region, ``region_fraction`` reports the estimated share of the
  search space that satisfies the constraint, and ``n_infeasible`` counts how
  many evaluated points violate it (for example, existing points measured before
  the constraint was known). Text or parsed constraints that include a numeric
  equality define a lower-dimensional set with zero volume and raise
  :class:`ValueError`; pass the candidate pool as ``reference_points`` instead.
- **Pass** ``reference_points`` when only a finite list of experiments is
  possible (such as a fixed grid, a supplier catalog, or a candidate pool—for
  example ``mix_pool.points`` from a numeric equality constraint).
  ``covering_radius`` is then the exact largest distance from any reference
  point to its nearest evaluated point.

With either option, ``centered_discrepancy`` is ``None`` because it compares the
points with the whole search space. ``min_distance``,
``projection_2d_min_distance``, ``maxpro_criterion``, and
``numeric_min_distance`` are unchanged (see :doc:`methods/metrics`).

.. doctest::

   >>> report = optiseed.evaluate_points(
   ...     initial.points, space=space, constraint="x1 + 10*x2 <= 100"
   ... )
   >>> report.centered_discrepancy is None
   True
   >>> report.n_infeasible, round(report.region_fraction, 3)
   (0, 0.812)
   >>> round(report.covering_radius, 3)
   0.324
   >>> ref_report = optiseed.evaluate_points(
   ...     initial.points, space=space, reference_points=pool.points
   ... )
   >>> round(ref_report.covering_radius, 3)
   0.279

GUI
---

The **Constraints & Select** tab in the GUI (:doc:`gui`) lets you enter
constraints directly using the syntax below, generate feasible candidates,
select points with or without existing points, and inspect the selected points
overlaid on the candidate pool in the plots.

.. _constraint-syntax:

Expression syntax
-----------------

Write one condition per line—every condition must be satisfied for a point to be
feasible. Blank lines and comments starting with ``#`` are ignored. Expressions
follow standard Python operator precedence.

.. list-table::
   :header-rows: 1

   * - Construct
     - Examples
   * - Dimension names and zero-based positions
     - ``x1``, :code:`\`temperature [K]\``, ``x[0]``
   * - Numbers and constants
     - ``2``, ``1.5e-3``, ``pi``, ``e``
   * - Arithmetic and unary signs (numeric columns only)
     - ``-x1 + 2*x2``, ``(+x1 - x2)**2 / 4``
   * - Numeric comparisons (including chains)
     - ``0 <= x1 - x2 <= 3``, ``x1 > 0``, ``x2 < 5``, ``x2 >= 1``
   * - Linear numeric equality (whole line)
     - ``a + b + c == 1``, ``x1 - 2*x2 == 0``
   * - Categorical label equality and inequality
     - ``solver == "a"``, ``solver != "c"``
   * - Boolean columns and literals
     - ``flag``, ``not flag``, ``flag == True``, ``flag != False``
   * - Boolean operators
     - ``x1 < 60 and (x2 > 2 or not x1 > 40)``
   * - Single-argument math functions (numeric columns only)
     - ``abs``, ``sqrt``, ``exp``, ``log``, ``sin``, ``cos``, ``tan``
   * - Elementwise minimum and maximum (two or more arguments)
     - ``min(x1, x2)``, ``max(x1, x2, 0)``

- **Naming dimensions:** Use Python-style dimension names directly. Wrap names
  that contain spaces, punctuation, or clash with keywords, constants, or
  functions in backticks (double any literal backtick inside). For example,
  ``pi`` is the mathematical constant, while :code:`\`pi\`` refers to a
  dimension named ``pi``. Positional ``x[i]`` always selects dimension ``i``
  (using an integer literal), while bare ``x`` refers to a dimension named
  ``x``.
- **Numeric comparisons:** The operators ``<=``, ``>=``, and ``==`` allow a
  small floating-point tolerance based on the magnitudes of both sides and,
  for affine expressions, the parameter ranges. This also accommodates
  roundoff in uploaded CSV candidates. The operators ``<`` and ``>`` are
  exact. To preserve the candidate sequence, rejection sampling also requires
  comparisons to pass without the tolerance.
  For a narrow range far from zero, the tolerance can span the entire range.
  Use elapsed time in place of absolute timestamps in such cases.
- **Equality constraints on numeric columns:** A whole line may be a linear
  equality between numeric columns, such as ``a + b + c == 1`` or
  ``x1 == 2*x2 + 1``. Equalities are checked within a small floating-point
  tolerance; generating candidates with numeric equalities requires every
  parameter to be a linear-scale :class:`~optiseed.api.Continuous` parameter
  (see :ref:`sampling-method`). Non-linear
  equalities (such as ``x1**2 + x2**2 == 1``) and equalities combined with
  ``and``, ``or``, or ``not`` raise :class:`ValueError`—write a tolerance band
  such as ``abs(x1**2 + x2**2 - 1) <= 0.05`` instead.
- **Categorical and boolean columns:** Compare a
  :class:`~optiseed.api.Categorical` column against one of its declared string
  labels with ``==`` or ``!=``. Use a :class:`~optiseed.api.Boolean` column
  directly in boolean logic (``flag``, ``not flag``) or compare it with ``True``
  / ``False`` using ``==`` or ``!=``. Arithmetic and ordering comparisons on
  categorical or boolean columns (such as ``solver < "b"``, ``flag + 1``,
  ``flag == 1``), unknown labels, and comparisons between two categorical or
  boolean columns raise :class:`ValueError`.
- **No short-circuiting and NaN handling:** Every sub-expression is evaluated
  for every candidate point (unlike Python's short-circuiting ``and`` / ``or``).
  If any intermediate result is ``NaN`` (for example ``sqrt`` or ``log`` of a
  negative number), that point is rejected as infeasible even when another
  branch is true—for instance, ``x0 < 0 or sqrt(x0) > 0`` rejects ``x0 = -1``.
