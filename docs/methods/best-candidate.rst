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
