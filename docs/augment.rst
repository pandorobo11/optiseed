Adding points to an existing set
================================

:func:`~optiseed.api.augment` adds ``n_new`` space-filling points to points you
already have: earlier experiments, points chosen by hand, the output of
another tool, or a previous optiseed design. The existing points are kept
exactly as they are; the new points fill the space around them.

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [-1.0, 1.0]], ("width", "angle"))
   >>> existing = [[2.0, 0.5], [8.0, -0.5], [5.0, 0.0]]
   >>> design = optiseed.augment(existing, 5, space, "maxpro", seed=0)
   >>> design.points.shape, design.n_existing
   ((8, 2), 3)
   >>> design.points[:3].tolist()
   [[2.0, 0.5], [8.0, -0.5], [5.0, 0.0]]

The existing points must have shape ``(n_existing, n_dim)`` with
``n_existing >= 1``, be finite and lie within the bounds of the space;
otherwise :class:`ValueError` is raised. Duplicate points are allowed. Points
from a CSV file are read with :func:`~optiseed.api.load_points`, whose header
must equal the dimension names of the space.

The returned :class:`~optiseed.api.Design` holds all points, the existing ones
first (unchanged, as ``float64``), followed by the new ones, and records
``n_existing``. :func:`~optiseed.api.evaluate` reports the quality of the
combined set.

Methods
-------

``augment`` accepts ``"gfp"``, ``"best-candidate"`` and ``"maxpro"``
(:func:`~optiseed.api.list_augment_methods`) with the same config types and
defaults as :func:`~optiseed.api.sample`. All work in the unit cube, with the
existing points normalized by :meth:`~optiseed.api.Space.to_unit_cube`.

``gfp``
   Draws ``candidate_ratio * n_new`` uniform candidates and selects ``n_new``
   of them by farthest-first traversal, with the nearest distances starting
   from the existing points. The first new point is the candidate farthest
   from the existing points, so no random first point is drawn. A candidate
   that coincides with an existing or added point is never selected.
``best-candidate``
   The k-th new point is the best of
   ``candidates_per_point * (n_existing + k - 1)`` fresh uniform candidates:
   the one farthest from its nearest point among the existing points and the
   points added before it. This is exactly the rule of :func:`sample
   <optiseed.api.sample>` with the existing points in place of the first
   points. When every candidate coincides with an existing or
   added point, the candidates are drawn again.
``maxpro``
   Minimizes the MaxPro criterion of the combined set over the new points
   only. Pairs of two existing points are left out of the objective, because
   they do not depend on the new points; existing points that share a
   coordinate (a grid, for example) therefore do not make the objective
   infinite. The new points start from a greedy selection: ``100 * n_new``
   uniform candidates are added one by one, each minimizing the criterion
   terms it adds, as ``MaxProAugment`` in the R package ``MaxPro`` does
   (Joseph, Gul & Ba, 2015). A candidate that shares a coordinate with an
   existing or added point (and so makes the criterion infinite) is never
   selected. The multiplier 100 is fixed, not a config field; the greedy
   selection costs ``O(100 * n_new * (n_existing + n_new) * n_dim)`` time and
   ``O(100 * n_new * n_dim)`` memory, so with many new points it can dominate
   the run time. Stage 1 then runs ``swap_iterations``
   annealing swaps of coordinates between new points, and stage 2 (when
   ``continuous`` is true) refines the new points with L-BFGS-B for at most
   ``max_iterations`` iterations, used only when it improves the criterion
   (:doc:`methods/maxpro`). With ``n = n_existing + n_new``, stage 1 uses
   ``O(n * n_dim)`` memory plus bounded blocks and normally takes
   ``O(n * n_dim)`` time per swap. Stage 2 uses the same memory order
   and takes ``O(n_new * n * n_dim)`` time per evaluation.
   In a benchmark on random existing sets (``d = 2, 5, 10``), this gave
   a lower mean criterion over the pairs involving new points than the
   greedy selection alone, the greedy selection followed by stage 2, and the
   two stages started from a Latin hypercube of new points.

When the seed is reused so that the uniform candidates repeat existing points
(for example, existing points drawn from the same seed), more candidates are
drawn from the same generator; the new points never coincide with an existing
point or with each other (``maxpro``: never share a coordinate with one). This
is checked in the coordinates of the space, as returned, so the rounding of
the mapping to and from the unit cube cannot turn a distinct candidate into a
copy of an existing point. If enough distinct candidates cannot be found
after ten additional draws (for example, when the bounds are so narrow that
few distinct coordinates are representable, or when the same seed is reused
over and over), ``augment`` raises :class:`ValueError`.

Why not Sobol' or Latin hypercube?
----------------------------------

``augment`` rejects ``"sobol"`` and ``"lhs"`` with :class:`ValueError`. The
quality of these designs comes from a global structure: a Sobol' design is a
digital net whose balance holds for the whole sequence prefix, and a Latin
hypercube has exactly one point in each of ``n`` strata per dimension. Points
added around an arbitrary set cannot keep either structure, so the result
would not be a Sobol' or Latin hypercube design; the distance- and
projection-based methods above are the meaningful choices.

Extending a Sobol' design from optiseed
---------------------------------------

A Sobol' design generated by :func:`~optiseed.api.sample` can be extended
without ``augment``: call ``sample`` again with ``n + m`` points and the same
space, config and seed. The scrambling depends only on the seed, and the
design is the first points of the sequence, so the first ``n`` points are
unchanged (for scrambled and unscrambled designs alike):

.. doctest::

   >>> first = optiseed.sample(8, space, "sobol", seed=7)
   >>> extended = optiseed.sample(16, space, "sobol", seed=7)
   >>> bool((extended.points[:8] == first.points).all())
   True

The balance properties are best when the total is a power of two
(:doc:`methods/sobol`).

Reproducibility
---------------

All randomness of one call comes from a single PCG64 generator seeded with
the effective seed, recorded in ``Design.seed`` as for ``sample``. Calling
``augment`` again with the recorded existing points, number of new points,
method, config and seed reproduces the design, with the same optiseed, NumPy
and SciPy versions and environment (:doc:`reproducibility`):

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

See :doc:`cli` for the options.

References
----------

- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray
  tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157–164.
