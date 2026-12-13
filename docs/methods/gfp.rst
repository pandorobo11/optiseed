Greedy farthest point
=====================

Method name ``"gfp"``, config :class:`~optiseed.api.GFPConfig`.

How it works
------------

Greedy farthest point builds a design by selecting well-separated points from
a pool of random candidates in the unit cube:

1. Draw ``candidate_ratio * n`` random candidate points uniformly in the unit
   cube.
2. Pick the first point uniformly at random from the pool.
3. Repeatedly add the candidate that is farthest from its nearest already
   selected point (ties go to the earlier candidate).

Each chosen candidate is removed from further consideration, so distinct
candidates are selected (in typical bounds this avoids duplicate points, though
extremely narrow bounds can still round distinct unit-cube points to the same
coordinates). Use ``"gfp"`` when you want large spacing
between points and fast runtime—especially for large designs (above about
1,000 points) or when adding points to an existing set with
:func:`~optiseed.api.augment`.

.. raw:: html
   :file: _diagrams/gfp.html

Options and trade-offs
----------------------

``candidate_ratio`` (default ``10``)
   Number of random candidates generated per requested point. The default of
   ``10`` gives a practical balance between spacing and uniformity. Increasing
   ``candidate_ratio`` takes linearly more time and can increase the minimum
   distance, though larger candidate pools also push more points toward the
   boundaries of the space and increase centered discrepancy.

Example
-------

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [0.0, 1.0]])
   >>> design = optiseed.sample(10, space, "gfp",
   ...                          config=optiseed.GFPConfig(candidate_ratio=20), seed=0)
   >>> design.points.shape, len({tuple(point) for point in design.points.tolist()})
   ((10, 2), 10)

Reference
---------

Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
distance. *Theoretical Computer Science*, 38, 293–306.
