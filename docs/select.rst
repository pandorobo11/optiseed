Selecting points from a candidate set
=====================================

:func:`~optiseed.api.select` chooses ``n_samples`` space-filling points from a
finite set of candidates that you supply. Use it when not every point of the
box is allowed or available:

- **Constraints.** Sample many points, keep the feasible ones (for example
  those satisfying ``x0 + x1 <= 1``), and select a well-spread subset of them.
  The selection needs no description of the constraint, only the feasible
  points.
- **Discrete grids.** Factors that take only some values (a number of
  layers, a nominal setting coded as a number) give a grid of candidates.
- **Pools of experiments.** Choose which of the available samples, stored
  materials or precomputed simulations to use first.

Points already chosen, such as experiments that were run before, are passed
as ``existing``: they steer the selection away from themselves but are not
returned.

.. doctest::

   >>> import numpy as np
   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [0.0, 1.0]], ("x0", "x1"))
   >>> pool = optiseed.sample(512, space, "sobol", seed=0).points
   >>> feasible = pool[pool.sum(axis=1) <= 1.0]
   >>> selection = optiseed.select(feasible, 8, space=space)
   >>> selection.points.shape, bool((selection.points.sum(axis=1) <= 1.0).all())
   ((8, 2), True)
   >>> bool((selection.points == feasible[selection.indices]).all())
   True

The candidates must have shape ``(n_candidates, n_dim)``, be finite and lie
within the bounds of the space; the same holds for ``existing``, whose points
need not be candidates. Otherwise :class:`ValueError` is raised. Candidates
from a CSV file are read with :func:`~optiseed.api.load_points`.

The returned :class:`~optiseed.api.Selection` holds the selected row indices
into ``candidates`` in selection order (``indices``), the selected points
(``points``, a read-only ``float64`` copy of ``candidates[indices]``), the
space, the config and ``n_existing``. To evaluate the selected points
together with the existing ones, stack them:

.. doctest::

   >>> existing = np.array([[0.1, 0.1], [0.4, 0.5]])
   >>> after = optiseed.select(feasible, 6, space=space, existing=existing)
   >>> after.n_existing
   2
   >>> report = optiseed.evaluate_points(
   ...     np.vstack([existing, after.points]), space=space)
   >>> report.n_samples
   8

Criteria
--------

The criterion is set with :class:`~optiseed.api.SelectConfig`. Both criteria
measure distances in the unit cube of the space, so dimensions with very
different ranges count equally.

``"maximin"`` (the default)
   Farthest-first traversal (Gonzalez, 1985): each step selects the
   candidate whose Euclidean distance to its nearest existing or already
   selected point is largest. This greedily maximizes the smallest distance
   between points, and it is the rule of the ``gfp`` method
   (:doc:`methods/gfp`) applied to your candidates.
``"maxpro"``
   Each step selects the candidate that adds the least to the maximum
   projection (MaxPro) criterion of the existing and selected points, the
   sequential rule of ``MaxProAugment`` in the R package ``MaxPro`` (Joseph,
   Gul & Ba, 2015). It spreads the points in every projection onto subsets
   of the dimensions, not only in the full space (:doc:`methods/maxpro`).

.. doctest::

   >>> grid = [[x, y] for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)]
   >>> optiseed.select(grid, 5, space=space).points.tolist()
   [[0.5, 0.5], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
   >>> maxpro = optiseed.SelectConfig(criterion="maxpro")
   >>> optiseed.select(grid, 3, space=space, config=maxpro).points.tolist()
   [[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]]

MaxPro on grids
~~~~~~~~~~~~~~~

The original MaxPro criterion,

.. math::

   \sum_{i<j} \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2},

is infinite as soon as two points share a coordinate. On a grid, a candidate
that shares a row or column (more generally, a level in some dimension)
with a point chosen so far would get an infinite score. The candidates in
unused levels keep finite scores only while such levels are left in every
dimension; after that, every remaining candidate is infinite and the
criterion can no longer tell them apart. ``select`` therefore uses the
extension of MaxPro to discrete numeric factors by Joseph, Gul & Ba (2020),
eq. (9): a dimension ``k`` treated as discrete contributes
``(|x_{ik} - x_{jk}| + 1/m_k)^2`` instead of ``(x_{ik} - x_{jk})^2``, where
``m_k`` is its number of levels. Sharing a level is then penalized but
finite, and as ``m_k`` grows the term approaches the continuous one.

The penalty for a shared level is finite, so it can be outweighed by the
distances in the other dimensions: the selected points do **not** always use
distinct levels, even when enough unused levels are left. On a 5 x 5 grid,
five selected points happen to use all five levels of each dimension:

.. doctest::

   >>> levels = np.linspace(0.0, 1.0, 5)
   >>> grid5 = np.array([[x, y] for x in levels for y in levels])
   >>> chosen = optiseed.select(grid5, 5, space=space, config=maxpro).points
   >>> [len(set(chosen[:, k])) for k in range(2)]
   [5, 5]

On a 7 x 7 grid, however, seven selected points use only six levels of each
dimension (the levels 0 and 6 of ``0, ..., 6`` twice, level 4 not at all),
and on a 4 x 4 x 4 grid the third selected point already repeats a level of
an earlier one. ``select`` does not enforce distinct levels.

Which dimensions are discrete is inferred, not declared. A dimension is
treated as discrete when its unit-cube values repeat among the distinct rows
of the candidates *and* the existing points; ``m_k`` is its number of
distinct values there, so existing points off the candidate grid add levels.
Otherwise it is continuous and keeps the original term, so for candidates
without repeated coordinates (for example a uniform random pool) the
criterion is exactly the original one, as in the greedy start of
:func:`~optiseed.api.augment` with ``"maxpro"``. This is a heuristic and it is
discontinuous: a single incidental repeated value switches the whole
dimension from continuous to discrete. An explicit per-dimension override
may be added in the future.

Determinism and ties
--------------------

Selection uses no random numbers and takes no seed: the same candidates,
``n_samples``, existing points, space and config always give the same
selection (with the same NumPy and SciPy versions). It does not depend on the
memory layout of the arrays.

- Without existing points, the first selected point is the candidate nearest
  to the centre of the unit cube.
- Ties go to the smallest candidate index. Scores within a tolerance of
  ``1e-9`` count as ties, so that rounding (for example of ``2/3 - 0.5``
  versus ``0.5 - 1/3``, or of the mapping of the bounds to the unit cube)
  does not decide between candidates that are mathematically equally good.
  For the centre and for ``"maximin"`` the tolerance is relative and applies
  to *squared* distances; ``"maxpro"`` compares the logarithms of its scores,
  so there it is an absolute tolerance on the log score (a relative one on
  the score). Comparisons that fall right at the tolerance can come out
  differently on other platforms or library versions.
- Duplicate candidates (equal in the coordinates of the space) and candidates
  equal to an existing point are never selected; of equal candidates, only
  the first can be selected. If fewer than ``n_samples`` distinct candidates
  differ from every existing point, :class:`ValueError` is raised.

Cost
----

Let ``N`` be the number of candidates, ``E`` the number of existing points,
``n`` the number of selected points and ``d`` the dimension. Both criteria
keep one score per candidate and update it after each selection, so they take
``O(N * (E + n) * d)`` time; no matrix of pairwise distances is formed.
Removing duplicates sorts the candidates and existing points together once
(``O((N + E) log(N + E) * d)`` time and ``O((N + E) * d)`` memory). The
memory is therefore ``O((N + E) * d)``; ``"maximin"`` also computes the
distances to the existing points in blocks of at most 4096 candidates by
1024 existing points (32 MiB). For example, selecting from 100,000
candidates in ten dimensions needs a few tens of megabytes.

.. _select-constraints:

Constraints
-----------

For an initial design, generate feasible candidates in the original units
and choose a spread-out subset with :func:`~optiseed.api.select`.

.. doctest::

   >>> from optiseed import api
   >>> space = api.Space([[20, 80], [1, 5]], ("x1", "x2"))
   >>> n = 8
   >>> pool = api.feasible_candidates(space, "x1 + 10*x2 <= 100", 10 * n, seed=0)
   >>> initial = api.select(pool.points, n, space=space)
   >>> initial.points.shape
   (8, 2)

For augmentation, pass the completed experiments as ``existing``. Only
the new points are returned. Existing points guide the selection and are
not filtered by the constraint.

.. doctest::

   >>> extra = api.select(pool.points, 4, space=space, existing=initial.points)
   >>> extra.points.shape
   (4, 2)

To filter your own candidates, call the parsed expression on the whole
array. The result is a boolean mask with one entry per row.

.. doctest::

   >>> import numpy as np
   >>> test = api.parse_constraint("x1 + 10*x2 <= 100", space)
   >>> candidates = np.array([[20, 1], [80, 5], [60, 3]])
   >>> allowed = candidates[test(candidates)]
   >>> allowed.tolist()
   [[20, 1], [60, 3]]
   >>> chosen = api.select(allowed, 1, space=space)

Expression syntax
~~~~~~~~~~~~~~~~~

Write one condition per line. Every condition must hold. Blank lines and
comments starting with ``#`` are ignored. Expressions use Python precedence.

.. list-table::
   :header-rows: 1

   * - Construct
     - Examples
   * - Dimension names and zero-based positions
     - ``x1``, :code:`\`temperature [K]\``, ``x[0]``
   * - Numbers and constants
     - ``2``, ``1.5e-3``, ``pi``, ``e``
   * - Arithmetic and unary signs
     - ``-x1 + 2*x2``, ``(+x1 - x2)**2 / 4``
   * - Comparisons, including chains
     - ``0 <= x1 - x2 <= 3``, ``x1 > 0``, ``x2 < 5``, ``x2 >= 1``
   * - Boolean combinations
     - ``x1 < 60 and (x2 > 2 or not x1 > 40)``
   * - Single-argument functions
     - ``abs``, ``sqrt``, ``exp``, ``log``, ``sin``, ``cos``, ``tan``
   * - Elementwise extrema of two or more arguments
     - ``min(x1, x2)``, ``max(x1, x2, 0)``

Use Python identifiers directly. Quote keywords, function names, constants
and names containing spaces or punctuation in backticks. Double an embedded
backtick. For example, ``pi`` is the constant and :code:`\`pi\`` is a column.
A name that contains a line break cannot be quoted, because every line is a
separate condition; select that column with ``x[i]``.
Bare ``x`` names a dimension called ``x``. Positional ``x[i]`` always selects
column ``i``, regardless of names. Use an integer literal for the index.
Input is limited to 4,096 characters and 48 levels of nesting.

All branches are evaluated with NumPy floating-point arithmetic. A NaN in
the input row or any intermediate result makes the row infeasible, even
under ``not`` or in an alternative of ``or``. Infinities follow NumPy
comparison rules. Equality constraints are unsupported because a continuous
sample is unlikely to hit an exact equality. Use a meaningful tolerance
such as ``abs(x1 - 10*x2) <= 0.5`` when appropriate.

Pool size and limitations
~~~~~~~~~~~~~~~~~~~~~~~~~

Start with about ten feasible candidates per point to select, matching
GFP's default ``candidate_ratio=10``. Larger pools can push maximin
selections toward the boundary and worsen uniformity. Filtering and
selection do not preserve Sobol balance or Latin hypercube stratification.

:func:`~optiseed.api.feasible_candidates` keeps the first passing rows of
one scrambled Sobol sequence. You can also pass a parsed expression for the
same space or a callable that accepts a read-only ``(m, n_dim)`` array and
returns a boolean NumPy array of shape ``(m,)``. Use the recorded ``pool.seed``
to repeat a draw. ``pool.n_evaluated`` and ``pool.feasible_fraction`` include
all rows of the final batch, even when some feasible rows were discarded.
For a tiny feasible fraction, increase the default budget of ``2**20`` rows
with ``config=api.FeasibleConfig(max_candidates=2**22)``. If too few rows
pass, the error reports the count and observed fraction.


Command line
------------

.. code-block:: console

   $ optiseed select feasible.csv --space space.json --n 10 --existing done.csv --out next.csv --indices-out next-rows.csv
   selected 10 of 5000 candidates (3 existing; maximin, n_dim=2) to next.csv

``--out`` is a points CSV file, and ``--indices-out`` holds the 0-based row
numbers of the selected candidates. See :doc:`cli` for the options.

Graphical interface
-------------------

The **Select** tab of the GUI generates the candidates in the space with
:func:`~optiseed.api.feasible_candidates`, optionally inside the region given
by constraints in the syntax above, or uploads them (a points CSV or a design
JSON), optionally keeping only those that satisfy the constraints. It takes
optional existing points, and shows the selected points with their candidate
indices, charts with the unselected candidates drawn faintly, and the
quality report; its downloads are the same files as ``--out`` and
``--indices-out``, and the generated pool. See :doc:`gui`.

References
----------

- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments
  with multiple types of factors: the MaxPro approach. *Journal of Quality
  Technology*, 52(4), 343–354.
