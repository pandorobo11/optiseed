.. _select-constraints:
.. _constraints:

Constrained designs
===================

When parts of your search box are not allowed—for example, due to safety
limits, physical rules, or budget trade-offs like ``x1 + 10*x2 <= 100``—use a
two-step workflow:

1. Generate a pool of feasible candidates in original units with
   :func:`~optiseed.api.feasible_candidates`.
2. Pick a well-spaced subset from that pool with :func:`~optiseed.api.select`
   (see :doc:`select`).

Generating an initial constrained design
----------------------------------------

Write constraints in the real units of your :class:`~optiseed.api.Space` and
pass them directly to :func:`~optiseed.api.feasible_candidates`:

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
newly selected points are returned; ``existing`` points guide placement and
are not filtered by the constraint:

.. doctest::

   >>> extra = optiseed.select(pool.points, 4, space=space, existing=initial.points)
   >>> extra.points.shape
   (4, 2)

Using a custom Python function
------------------------------

For rules that are easier to write in Python than as text expressions—such as
calling a simulation helper or checking complex geometry—pass a vectorized
callable to :func:`~optiseed.api.feasible_candidates`. The callable receives a
read-only NumPy array of shape ``(m, n_dim)`` in original units and must
return a 1-D boolean NumPy array of shape ``(m,)``:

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

If you already have a candidate set (for example, a discrete grid or a CSV of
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

.. _constraint-syntax:

Expression syntax
-----------------

Write one condition per line—every condition must be satisfied for a point to
be feasible. Blank lines and comments starting with ``#`` are ignored.
Expressions follow standard Python operator precedence.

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
  that contain spaces, punctuation, or clash with keywords/constants/functions
  in backticks (double any literal backtick inside). For example, ``pi`` is
  the mathematical constant, while :code:`\`pi\`` refers to a dimension named
  ``pi``. Positional ``x[i]`` always selects dimension ``i`` (using an integer
  literal), while bare ``x`` refers to a dimension named ``x``.
- **Equality constraints on numeric columns:** Exact equality (``==``) is not
  supported on numeric columns (``Continuous``, ``Integer``, ``Discrete``)
  because continuous samples almost never hit an exact number. Instead, write a
  meaningful tolerance band such as ``abs(x1 - 10*x2) <= 0.5`` (or use
  inequalities such as ``depth <= 3``).
- **Categorical and boolean columns:** Compare a :class:`~optiseed.api.Categorical`
  column against one of its declared string labels with ``==`` or ``!=``. Use a
  :class:`~optiseed.api.Boolean` column directly in boolean logic (``flag``,
  ``not flag``) or compare it with ``True`` / ``False`` using ``==`` or ``!=``.
  Arithmetic and ordering comparisons on nominal columns (such as
  ``solver < "b"``, ``flag + 1``, ``flag == 1``), unknown labels, and
  comparisons between two nominal columns are rejected with :class:`ValueError`.
- **No short-circuiting and NaN handling:** Every sub-expression is evaluated
  for every candidate point (unlike Python's short-circuiting ``and``/``or``).
  If any intermediate result is ``NaN`` (for example ``sqrt`` or ``log`` of a
  negative number), that point is rejected as infeasible even when another
  branch is true—for instance, ``x0 < 0 or sqrt(x0) > 0`` rejects
  ``x0 = -1``.

Mixed parameter constraints
---------------------------

Categorical label checks and boolean logic combine freely with numeric
inequalities:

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
feasible rows. If every column is non-continuous (a finite discrete product),
it samples distinct combinations without replacement up to
``min(M, max_candidates)`` and reports whether the finite space or the
evaluation budget was exhausted when too few feasible points exist.

Pool size and evaluation budget
-------------------------------

- **Pool size:** Start with about ``10 * n`` feasible candidates for selecting
  ``n`` points (matching ``gfp``'s default ``candidate_ratio=10``). Much
  larger pools can push ``"maximin"`` selections toward the boundary of the
  region and reduce uniformity.
- **Small feasible regions and finite spaces:** When the space has any
  continuous dimension, :func:`~optiseed.api.feasible_candidates` filters
  points from a scrambled Sobol' sequence up to a default budget of ``2**20``
  evaluated points; if your feasible region occupies a tiny fraction of the
  box, raise the budget with
  ``config=optiseed.FeasibleConfig(max_candidates=2**22)``. On finite discrete
  products, distinct combinations are sampled without replacement up to
  ``min(M, max_candidates)``; once the finite space is exhausted, raising
  ``max_candidates`` does not help. If any feasible combinations were found,
  the error message gives the largest request that can succeed; when the
  constraint rejected some combinations, it also says whether relaxing it
  helps (and if none are feasible, it asks you to relax the constraint). In the GUI, the request is
  **Candidates per selected point** times **Number of points to select**.
  When too few feasible points are found,
  ``ValueError`` is raised: continuous-only spaces report the count and
  observed feasible fraction, whereas mixed spaces report counts
  (``evaluated``, ``accepted``, and ``unique``) and whether the finite space or
  the evaluation budget was exhausted.
- **Reproducibility:** The returned :class:`~optiseed.api.FeasibleCandidates`
  records the effective seed in ``pool.seed``. Passing that seed back to
  :func:`~optiseed.api.feasible_candidates` reproduces the same candidate pool
  (see :doc:`reproducibility`).

Graphical interface
-------------------

The **Select** tab in the GUI (:doc:`gui`) lets you enter constraints directly
using the syntax above, generate feasible candidates, select initial or
augmented points, and inspect the selected points overlaid on the feasible
candidates in the plots.
