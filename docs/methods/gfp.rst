Greedy farthest point
=====================

Greedy farthest point (GFP) keeps points well separated while staying fast,
even for large point sets. Use it when you want wide spacing between
points—especially above about 1,000 points or when adding points to an existing
set with :func:`~optiseed.api.augment`.

Method name: ``"gfp"``, config: :class:`~optiseed.api.GFPConfig`.

How it works
------------

Greedy farthest point picks well-separated points from a pool of random
candidates in 0–1 normalized coordinates:

1. Draw ``candidate_ratio * n`` random candidate points uniformly in 0–1
   normalized coordinates.
2. Pick the first point uniformly at random from the candidate pool.
3. Repeatedly add the candidate that is farthest from its nearest already
   selected point.

Each chosen candidate is removed from the pool, so distinct candidates are
selected.

.. diagram:: gfp

Options and trade-offs
----------------------

``candidate_ratio`` (default ``10``)
   Number of random candidates generated per requested point. The default of
   ``10`` gives a practical balance between spacing and uniformity. Increasing
   ``candidate_ratio`` takes linearly more time and can increase the
   **minimum distance** (the smallest distance between any two points), though
   larger candidate pools also push more points toward the boundaries of the
   space and raise the **centered discrepancy** (how far the points are from
   perfectly uniform).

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
