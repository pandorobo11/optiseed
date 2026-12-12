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

Command line
------------

.. code-block:: console

   $ optiseed select feasible.csv --space space.json --n 10 --existing done.csv --out next.csv --indices-out next-rows.csv
   selected 10 of 5000 candidates (3 existing; maximin, n_dim=2) to next.csv

``--out`` is a points CSV file, and ``--indices-out`` holds the 0-based row
numbers of the selected candidates. See :doc:`cli` for the options.

Graphical interface
-------------------

The **Select** tab of the GUI uploads the candidates (a points CSV or a
design JSON), takes optional existing points, and shows the selected points
with their candidate indices, charts with the unselected candidates drawn
faintly, and the quality report; its downloads are the same files as
``--out`` and ``--indices-out``. See :doc:`gui`.

References
----------

- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments
  with multiple types of factors: the MaxPro approach. *Journal of Quality
  Technology*, 52(4), 343–354.
