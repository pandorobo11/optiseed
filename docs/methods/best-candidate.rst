Best candidate
==============

Method name ``"best-candidate"``, config
:class:`~optiseed.api.BestCandidateConfig`.

Algorithm
---------

1. Choose the first point uniformly at random.
2. For the :math:`k`-th point (:math:`k \ge 2`), draw
   ``candidates_per_point * (k - 1)`` fresh uniform candidates and keep the
   one whose distance to its nearest existing point is largest. Ties go to
   the candidate with the smallest index.

Unlike :doc:`gfp`, the candidates are drawn anew for every point, and their
number grows with the number of points already placed, so that later points
still find gaps. This is Mitchell's best-candidate algorithm.

.. raw:: html
   :file: _diagrams/best-candidate.html

Start with the default ``candidates_per_point=10``. For small designs, try
20 to 30 when maximizing the minimum distance matters. Larger candidate
pools tend to move points toward the boundary. For designs above about
1000 points, try 3 to 5 to manage runtime. The distance calculations for
sampling cost :math:`O(k n^3 d)` for ``candidates_per_point`` :math:`k`,
:math:`n` points and :math:`d` dimensions.

Example
-------

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[-1.0, 1.0], [-1.0, 1.0]])
   >>> design = optiseed.sample(8, space, "best-candidate", seed=0)
   >>> design.config
   BestCandidateConfig(candidates_per_point=10)
   >>> optiseed.evaluate(design).min_distance > 0
   True

Reference
---------

Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray
tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157–164.
