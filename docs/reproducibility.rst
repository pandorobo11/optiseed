Reproducibility
===============

Seeds
-----

Every randomized call accepts an integer ``seed`` with
:math:`0 \le \text{seed} < 2^{63}` (``0`` is valid; booleans, negative values,
and larger integers raise :class:`ValueError`). If you pass ``seed=None``,
``optiseed`` picks a fresh random integer in that range and records it as the
**seed used** on the returned result.

All randomness within a single call comes from one NumPy PCG64 generator
initialized with the seed used.

How reproducibility works across workflows
------------------------------------------

- :func:`~optiseed.api.sample`: records the seed used in ``design.seed``.
  Calling ``sample`` again with the same ``n_samples``, ``space``, ``method``,
  ``config``, and ``seed`` reproduces the same design:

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
  the same result (see :doc:`augment`):

  .. doctest::

     >>> import optiseed
     >>> aug_space = optiseed.Space([[0.0, 10.0], [-1.0, 1.0]], ("width", "angle"))
     >>> existing = [[2.0, 0.5], [8.0, -0.5], [5.0, 0.0]]
     >>> augmented = optiseed.augment(existing, 5, aug_space, "maxpro", seed=0)
     >>> again = optiseed.augment(
     ...     augmented.points[:augmented.n_existing],
     ...     augmented.n_samples - augmented.n_existing,
     ...     augmented.space,
     ...     augmented.method,
     ...     config=augmented.config,
     ...     seed=augmented.seed,
     ... )
     >>> again == augmented
     True
- :func:`~optiseed.api.feasible_candidates`: records the seed used in
  ``pool.seed``. Reusing that seed with the same space, constraint, count, and
  config reproduces the same candidate pool (see :doc:`constraints`).
- :func:`~optiseed.api.select`: completely deterministic and takes no seed;
  the same candidates, existing points, space, and config always produce the
  same selection (see :doc:`select`).

The GUI calls the exact same Python API functions, so entering the same seed
gives identical results in both interfaces.

What is guaranteed
------------------

- **Loading saved files is always exact.** Points loaded with
  :func:`~optiseed.api.load_design` or :func:`~optiseed.api.load_points` match
  the saved coordinates bit for bit on any platform.
- **Regenerating from settings matches in the same environment.** Re-running
  with the recorded method, config, and seed reproduces the exact same points
  when using the same ``optiseed``, NumPy, and SciPy versions on the same
  platform.
- **Cross-version or cross-OS regeneration may differ slightly.** NumPy's
  random stream policy and SciPy's optimizers (such as L-BFGS-B in
  :doc:`methods/maxpro` or ``random-cd`` in :doc:`methods/lhs`) can vary
  slightly across versions and operating systems. Every
  :class:`~optiseed.api.Design` stores the ``optiseed``, NumPy, and SciPy
  versions in ``design.versions`` so you can check whether environments match.

When exact coordinates matter—for example, for a published experiment or
shared benchmark—keep the saved JSON or CSV file rather than relying only on
regeneration.

Saved file formats
------------------

``optiseed`` supports three plain-text file formats:

.. list-table::
   :header-rows: 1
   :widths: 20 28 52

   * - Format
     - Functions
     - What it stores
   * - **Design JSON**
     - :func:`~optiseed.api.save_design` / :func:`~optiseed.api.load_design`
     - Everything needed to inspect or reload a design: points, search space,
       method, config, seed used, ``n_existing`` (``0`` for
       :func:`~optiseed.api.sample`, positive for
       :func:`~optiseed.api.augment`), and package versions.
   * - **Points CSV**
     - :func:`~optiseed.api.save_points` / :func:`~optiseed.api.load_points`
     - Coordinates only, with a header row matching ``space.names``: full
       floating-point precision for continuous and discrete columns, decimal
       integers for integer columns, exact labels for categorical columns, and
       lowercase ``true`` / ``false`` for boolean columns.
   * - **Space JSON**
     - :func:`~optiseed.api.save_space` / :func:`~optiseed.api.load_space`
     - Search space definition only, reusable across Python and the GUI.

Design JSON and space JSON use schema version 2 for every space, with typed
parameter definitions. Design JSON also holds typed point values. Log-scale
continuous parameters (see :doc:`parameter-types`) write ``"scale": "log"``
while linear parameters omit ``"scale"``.

Files in the older format for linear continuous-only spaces (design JSON with
schema version 1 and space JSON with only ``bounds`` and ``names``) still load,
and saving them again writes version 2. The ``bounds`` and ``names`` form is also
a short way to write a space file by hand. ``optiseed`` 0.2.0 and earlier cannot
read version 2 files. Versions 0.3.0 to 0.4.1 can, except that they refuse files
that contain a log-scale parameter rather than misreading them as linear.

Working with external CSV files
-------------------------------

A plain CSV file holds only coordinates (no method or seed), so it cannot be
loaded as a :class:`~optiseed.api.Design`. Instead, load it with
:func:`~optiseed.api.load_points` to score it with
:func:`~optiseed.api.evaluate_points`, pass it to :func:`~optiseed.api.select`
as candidates or existing points, or add points around it with
:func:`~optiseed.api.augment` (which returns a full
:class:`~optiseed.api.Design` recording ``n_existing`` and the seed used for
the new points).
