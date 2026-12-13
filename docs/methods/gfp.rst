Greedy farthest point
=====================

Method name ``"gfp"``, config :class:`~optiseed.api.GFPConfig`.

Algorithm
---------

1. Draw exactly ``candidate_ratio * n`` uniform candidates in the unit cube.
2. Choose the first point uniformly at random among the candidates.
3. Repeatedly choose the candidate whose distance to its nearest already
   selected point is largest. Ties go to the candidate with the smallest
   index.

.. raw:: html
   :file: _diagrams/gfp.html

The nearest-point distance of every candidate is stored and updated after
each selection, so the cost is :math:`O(m \, n \, d)` for :math:`m`
candidates, :math:`n` points and :math:`d` dimensions. This is the
farthest-first traversal of Gonzalez (1985) restricted to a finite candidate
pool; the selected points are distinct candidates, so the design has no
duplicates. A larger ``candidate_ratio`` can improve the spacing, at a linear
cost; it does not guarantee a larger minimum distance for a given seed.

The default ``candidate_ratio=10`` balances spacing and uniformity. Larger
candidate pools tend to move points toward the boundary, increasing
centered discrepancy. In a benchmark of 200 points in six dimensions, a
ratio of 30 increased minimum distance by 6.6% and centered discrepancy by
58% relative to 10. The change in estimated covering radius was within
seed-to-seed variation.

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
