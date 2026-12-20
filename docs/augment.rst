Adding points
=============

:func:`~optiseed.api.augment` adds ``n_new`` space-filling points around points
you already have—such as completed experiments, hand-picked settings, results
from another tool, or an earlier ``optiseed`` design. Your existing points stay
unchanged, and the new points fill the open gaps around them.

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
load existing points from a CSV file with :func:`~optiseed.api.load_points` (its
header must match the dimension names of ``space``).

The returned :class:`~optiseed.api.Design` contains all points—the existing ones
first (unchanged as ``float64``), followed by the newly generated ones—and
records ``n_existing``. Calling :func:`~optiseed.api.evaluate` scores the
combined points.

Supported methods
-----------------

:func:`~optiseed.api.augment` supports ``"gfp"``, ``"best-candidate"``, and
``"maxpro"`` (:func:`~optiseed.api.list_augment_methods`), using the same config
types and defaults as :func:`~optiseed.api.sample`. All three scale existing
points to 0–1 normalized coordinates first so every dimension counts equally.

``"gfp"``
   Draws a random pool of ``candidate_ratio * n_new`` candidates (fewer when a
   finite space has fewer unused combinations left) and repeatedly picks the
   one farthest from its nearest existing or already added point.
``"best-candidate"``
   Places each new point by drawing fresh random candidates (more as the number
   of placed points grows) and keeping the one farthest from its nearest
   existing or added point. For both ``"gfp"`` and ``"best-candidate"``,
   "farthest" in a space that mixes numeric and categorical or boolean
   parameters also takes the numeric parameters alone into account (see
   :ref:`choosing-mixed-spaces`).
``"maxpro"``
   Places the new points and keeps improving them together while existing points
   stay fixed, keeping points spread out across every combination of parameters
   (see :doc:`methods/maxpro`). Existing points on a grid (sharing coordinates)
   work cleanly.

New points never duplicate existing points or each other (and in continuous-only
spaces, ``"maxpro"`` also avoids sharing a coordinate with them).

Why not Sobol' or Latin hypercube?
----------------------------------

:func:`~optiseed.api.augment` rejects ``"sobol"`` and ``"lhs"`` with
:class:`ValueError`. Both methods get their quality from global structure across
the entire set of points: a Sobol' sequence balances the whole sequence from the
start, and a Latin hypercube places exactly one point in each of ``n`` equal
intervals per dimension. Points added around an arbitrary existing set cannot
preserve either structure, so ``"gfp"``, ``"best-candidate"``, and ``"maxpro"``
are the right choices instead.

References
----------

- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray
  tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157–164.
