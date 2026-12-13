Best candidate
==============

Method name ``"best-candidate"``, config
:class:`~optiseed.api.BestCandidateConfig`.

How it works
------------

Mitchell's best-candidate algorithm places points one at a time, drawing a
fresh batch of random candidates for every point:

1. Place the first point uniformly at random in the unit cube.
2. For each subsequent point :math:`k` (:math:`k \ge 2`), draw
   ``candidates_per_point * (k - 1)`` fresh uniform candidates and keep the
   one farthest from its nearest already-placed point (ties go to the earlier
   candidate).

Unlike :doc:`gfp`, candidates are regenerated at every step and the batch size
grows as more points are placed, helping later points find remaining gaps. Use
``"best-candidate"`` when maximizing spacing between points is your top
priority and your design has up to about 1,000 points.

.. diagram:: best-candidate

Options and trade-offs
----------------------

``candidates_per_point`` (default ``10``)
   Controls how many fresh candidates are tested per existing point at each
   step. Start with the default ``10``. For small designs where maximizing the
   minimum distance matters most, try ``20`` to ``30``—keeping in mind that
   larger pools tend to push points toward the boundary and raise centered
   discrepancy.

**Runtime scaling.** In up to five dimensions, Best Candidate uses a KDTree
for nearest-neighbor searches once 512 points have been placed, including
any existing points. For large designs in these dimensions, runtime typically
grows roughly as :math:`n^2 \log n`. In higher dimensions, checking every
candidate against every placed point costs about :math:`n^3` overall.
To reduce runtime, lower ``candidates_per_point`` to ``3``–``5`` or switch to
:doc:`gfp`.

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
