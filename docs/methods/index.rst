Methods and metrics
===================

Every method generates points in the unit cube :math:`[0, 1]^d` and maps them
to the search space with :meth:`Space.from_unit_cube
<optiseed.api.Space.from_unit_cube>` at the end. Distances are Euclidean, and
all randomness comes from one PCG64 generator seeded with the effective seed
(see :doc:`../reproducibility`). :doc:`choosing` has a flowchart and a
measured comparison to help you pick one.

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Method
     - Config
     - Character
   * - ``"sobol"``
     - :class:`~optiseed.api.SobolConfig`
     - Low-discrepancy sequence; best balance when ``n`` is a power of two.
   * - ``"lhs"``
     - :class:`~optiseed.api.LHSConfig`
     - One point per stratum in every dimension; optionally optimized for
       centered discrepancy (``random-cd``).
   * - ``"gfp"``
     - :class:`~optiseed.api.GFPConfig`
     - Greedy farthest point selection from a fixed uniform candidate pool;
       large minimum distance.
   * - ``"best-candidate"``
     - :class:`~optiseed.api.BestCandidateConfig`
     - Mitchell's best candidate with fresh candidates for every point.
   * - ``"maxpro"``
     - :class:`~optiseed.api.MaxProConfig`
     - Maximum projection design: good spread in every subspace projection.
       The most expensive method.

.. toctree::
   :maxdepth: 1

   choosing
   sobol
   lhs
   gfp
   best-candidate
   maxpro
   metrics
