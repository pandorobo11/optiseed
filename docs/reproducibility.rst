Reproducibility
===============

Seeds
-----

Every randomized call accepts an integer ``seed`` with
:math:`0 \le \text{seed} < 2^{63}` (``0`` is valid; booleans, negative values,
and larger integers raise :class:`ValueError`). When you pass ``seed=None``,
``optiseed`` draws a fresh 63-bit integer from operating-system entropy
(:class:`numpy.random.SeedSequence`) and records that *effective seed* on the
returned result.

All randomness within a single call—scrambling, candidate generation, and
annealing—comes from one :class:`numpy.random.Generator` (PCG64) initialized
with the effective seed.

How reproducibility works across workflows
------------------------------------------

- :func:`~optiseed.api.sample`: records the effective seed in ``design.seed``.
  Calling ``sample`` again with the same ``n_samples``, ``space``, ``method``,
  ``config``, and ``seed`` reproduces the design:

  .. doctest::

     >>> import optiseed
     >>> space = optiseed.Space([[0.0, 1.0], [-5.0, 5.0]])
     >>> design = optiseed.sample(6, space, "best-candidate")
     >>> 0 <= design.seed < 2**63
     True
     >>> optiseed.sample(design.n_samples, design.space, design.method,
     ...                 config=design.config, seed=design.seed) == design
     True

- :func:`~optiseed.api.augment`: records ``design.seed`` and
  ``design.n_existing``. Pass the first ``design.n_existing`` points, the
  count of new points, and the recorded method, config, and seed to reproduce
  the augmented design (see :doc:`augment`).
- :func:`~optiseed.api.feasible_candidates`: records the effective seed in
  ``pool.seed``. Reusing that seed with the same space, constraint, count, and
  config reproduces the candidate pool (see :doc:`constraints`).
- :func:`~optiseed.api.select`: completely deterministic and takes no seed;
  the same candidates, existing points, space, and config always produce the
  same selection (see :doc:`select`).

The command line and the GUI call the exact same Python API functions, so
entering the same seed gives identical results across all three interfaces.

What is guaranteed
------------------

**Loading saved files is always exact.** Points loaded with
:func:`~optiseed.api.load_design` or :func:`~optiseed.api.load_points` match
the saved floating-point coordinates bit for bit on any platform.

**Regenerating from settings matches within the same environment.** Re-running
with the recorded method, config, and seed reproduces the exact same points
when using the same ``optiseed``, NumPy, and SciPy versions on the same
platform. Exact bitwise agreement across different library versions or
operating systems is not guaranteed, because NumPy's random stream policy and
SciPy's optimizers (such as L-BFGS-B in :doc:`methods/maxpro` or ``random-cd``
in :doc:`methods/lhs`) can vary slightly across versions and platforms. Every
:class:`~optiseed.api.Design` stores the ``optiseed``, NumPy, and SciPy
versions in ``design.versions`` so you can check whether environments match.

When exact coordinates matter—for example, for a published experiment or
shared benchmark—keep the saved JSON or CSV file rather than relying solely on
regeneration.

Saved file formats
------------------

``optiseed`` supports three plain-text file formats:

- **Design JSON** (:func:`~optiseed.api.save_design` /
  :func:`~optiseed.api.load_design`): stores the full design—points, search
  space, method, config, effective seed, ``n_existing`` (``0`` for
  :func:`~optiseed.api.sample`, positive for :func:`~optiseed.api.augment`),
  and package versions.
- **Points CSV** (:func:`~optiseed.api.save_points` /
  :func:`~optiseed.api.load_points`): stores coordinates with a header row
  matching ``space.names`` at full floating-point precision.
- **Space JSON** (:func:`~optiseed.api.save_space` /
  :func:`~optiseed.api.load_space`): stores ``"bounds"`` and optional
  ``"names"``, reusable across Python, the CLI ``--space`` flag, and the GUI.

Working with external CSV files
-------------------------------

A plain CSV file holds only coordinates (no method or seed), so it cannot be
loaded as a :class:`~optiseed.api.Design`. Instead, load it with
:func:`~optiseed.api.load_points` to score it with
:func:`~optiseed.api.evaluate_points`, pass it to :func:`~optiseed.api.select`
as candidates or existing points, or expand it with
:func:`~optiseed.api.augment` (which returns a full
:class:`~optiseed.api.Design` recording ``n_existing`` and the seed used for
the new points).
