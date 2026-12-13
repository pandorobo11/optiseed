Adding points to an existing set
================================

:func:`~optiseed.api.augment` adds ``n_new`` space-filling points around
points you already have—such as completed experiments, hand-picked settings,
results from another tool, or an earlier ``optiseed`` design. Your existing
points stay unchanged, and the new points fill the open gaps around them.

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [-1.0, 1.0]], ("width", "angle"))
   >>> existing = [[2.0, 0.5], [8.0, -0.5], [5.0, 0.0]]
   >>> design = optiseed.augment(existing, 5, space, "maxpro", seed=0)
   >>> design.points.shape, design.n_existing
   ((8, 2), 3)
   >>> design.points[:3].tolist()
   [[2.0, 0.5], [8.0, -0.5], [5.0, 0.0]]

Pass at least one finite existing point inside the bounds of ``space``, with
shape ``(n_existing, n_dim)``; duplicate existing points are allowed. You can
load existing points from a CSV file with :func:`~optiseed.api.load_points`
(its header must match the dimension names of ``space``).

The returned :class:`~optiseed.api.Design` contains all points—the existing
ones first (unchanged as ``float64``), followed by the newly generated ones—
and records ``n_existing``. Calling :func:`~optiseed.api.evaluate` scores the
combined point set.

Supported methods
-----------------

``augment`` supports ``"gfp"``, ``"best-candidate"``, and ``"maxpro"``
(:func:`~optiseed.api.list_augment_methods`), using the same config types and
defaults as :func:`~optiseed.api.sample`. All three scale existing points to
the unit cube first so every dimension counts equally.

``"gfp"``
   Draws a pool of ``candidate_ratio * n_new`` random candidates and
   repeatedly picks the candidate farthest from its nearest existing or
   already added point.
``"best-candidate"``
   Places each new point by drawing fresh random candidates (scaling with the
   number of points placed so far) and keeping the one farthest from its
   nearest existing or added point.
``"maxpro"``
   Minimizes the MaxPro criterion over the new points while holding the
   existing points fixed. Pairs of two existing points do not affect the
   objective, so existing points on a grid (sharing coordinates) work cleanly.
   It starts with a greedy placement of the new points, then runs Stage 1
   simulated-annealing swaps (``swap_iterations``) and optional Stage 2
   continuous refinement (``continuous``, ``max_iterations``), keeping each
   stage only when it improves the score (see :doc:`methods/maxpro`).

New points never duplicate existing points or each other (and for ``"maxpro"``,
never share a coordinate with them). If ``optiseed`` cannot find enough
distinct points after extra draws—for example, when bounds are so narrow that
very few floating-point coordinates exist—``augment`` raises
:class:`ValueError`.

Why not Sobol' or Latin hypercube?
----------------------------------

``augment`` rejects ``"sobol"`` and ``"lhs"`` with :class:`ValueError`. Both
methods get their quality from global structure across the entire design: a
Sobol' sequence balances the whole sequence from the start, and a Latin
hypercube places exactly one point in each of ``n`` equal intervals per
dimension. Points added around an arbitrary existing set cannot preserve
either structure, so ``"gfp"``, ``"best-candidate"``, and ``"maxpro"`` are the
right choices instead.

Extending a Sobol' design from optiseed
---------------------------------------

If your existing points came from :func:`~optiseed.api.sample` with
``"sobol"``, you do not need ``augment``. Call :func:`~optiseed.api.sample`
again with ``n + m`` points using the exact same space, config, and seed.
Because the sequence prefix does not change, the first ``n`` points remain
identical (whether ``scramble`` is ``True`` or ``False``):

.. doctest::

   >>> first = optiseed.sample(8, space, "sobol", seed=7)
   >>> extended = optiseed.sample(16, space, "sobol", seed=7)
   >>> bool((extended.points[:8] == first.points).all())
   True

Sobol' balance is strongest when the total number of points is a power of two
(see :doc:`methods/sobol`).

Reproducibility
---------------

All randomness comes from one PCG64 generator built from the effective seed,
recorded in ``design.seed``. Calling ``augment`` again with the same existing
points, count of new points, method, config, and seed reproduces the design
under the same ``optiseed``, NumPy, and SciPy versions and environment (see
:doc:`reproducibility`):

.. doctest::

   >>> again = optiseed.augment(
   ...     design.points[:design.n_existing],
   ...     design.n_samples - design.n_existing,
   ...     design.space,
   ...     design.method,
   ...     config=design.config,
   ...     seed=design.seed,
   ... )
   >>> again == design
   True

Command line
------------

.. code-block:: console

   $ optiseed augment --existing points.csv --space space.json --method gfp --n 10 --seed 1 --out augmented.json
   wrote 30 points (20 existing + 10 new; gfp, n_dim=2, seed=1) to augmented.json

See :doc:`cli` for all command-line options.

References
----------

- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray
  tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157–164.
