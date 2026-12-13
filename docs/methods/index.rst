Sampling methods
================

Every sampling method generates points in the unit cube :math:`[0, 1]^d` and
then scales them to your search space with :meth:`Space.from_unit_cube
<optiseed.api.Space.from_unit_cube>`. Distances are Euclidean, and all
randomness in a call comes from one PCG64 generator built from the effective
seed (see :doc:`../reproducibility`).

Not sure which method to use? Start with :doc:`choosing` for a flowchart and a
side-by-side comparison, or read :doc:`metrics` to see how designs are scored.

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Method
     - Config
     - Summary
   * - ``"sobol"``
     - :class:`~optiseed.api.SobolConfig`
     - Fast low-discrepancy sequence; best balanced when ``n`` is a power of
       two (8, 16, 32, ...).
   * - ``"lhs"``
     - :class:`~optiseed.api.LHSConfig`
     - Places one point in each of ``n`` equal intervals along every dimension;
       optionally optimized for low centered discrepancy (``random-cd``).
   * - ``"gfp"``
     - :class:`~optiseed.api.GFPConfig`
     - Picks points greedily from a random candidate pool to maximize spacing;
       fast with large minimum distance.
   * - ``"best-candidate"``
     - :class:`~optiseed.api.BestCandidateConfig`
     - Mitchell's best-candidate algorithm using fresh random candidates for
       each point; very large minimum distance.
   * - ``"maxpro"``
     - :class:`~optiseed.api.MaxProConfig`
     - Maximum projection design that keeps points well spread across every
       subset of dimensions; slowest method, strongest projections.

.. toctree::
   :maxdepth: 1

   sobol
   lhs
   gfp
   best-candidate
   maxpro
