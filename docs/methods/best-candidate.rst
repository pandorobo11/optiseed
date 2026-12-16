Best candidate
==============

Best Candidate places points as far apart as possible. In the benchmark on
:doc:`choosing`, it gave the largest **minimum distance** (the smallest
distance between any two points) and the smallest empty gaps of the five
methods. Use it when maximizing spacing between points is your top priority and
you need up to about 1,000 points.

Method name: ``"best-candidate"``, config:
:class:`~optiseed.api.BestCandidateConfig`.

How it works
------------

Mitchell's best-candidate algorithm places points one at a time, drawing a
fresh batch of random candidates for every point:

1. Place the first point uniformly at random in 0–1 normalized coordinates.
2. For each subsequent point :math:`k` (:math:`k \ge 2`), draw
   ``candidates_per_point * (k - 1)`` fresh uniform candidates and keep the
   one farthest from its nearest already-placed point.

Unlike :doc:`gfp`, candidates are regenerated at every step and the batch size
grows as more points are placed, helping later points find remaining gaps.

.. diagram:: best-candidate

Options and trade-offs
----------------------

``candidates_per_point`` (default ``10``)
   Controls how many fresh candidates are tested per already-placed point at
   each step. Start with the default ``10``. For small point sets where
   maximizing the minimum distance matters most, try ``20`` to ``30``—keeping
   in mind that larger pools tend to push points toward the boundary and raise
   the **centered discrepancy** (how far the points are from perfectly
   uniform).

**Runtime.** Because the candidate batch grows with every added point, Best
Candidate gets noticeably slower as the number of points increases—especially
above five dimensions. To reduce runtime, lower ``candidates_per_point`` to
``3``–``5`` or switch to :doc:`gfp`.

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
