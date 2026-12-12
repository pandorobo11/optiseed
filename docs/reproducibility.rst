Reproducibility
===============

Seeds
-----

``seed`` must be an ``int`` with :math:`0 \le \text{seed} < 2^{63}`; ``bool``,
negative values and larger values raise :class:`ValueError`. ``0`` is a valid
seed. With ``seed=None``, one 63-bit integer is drawn once from fresh
operating-system entropy (:class:`numpy.random.SeedSequence`) and becomes the
*effective seed*.

All randomness of one :func:`~optiseed.api.sample` call — scrambling,
candidate draws, annealing — is derived from a single
:class:`numpy.random.Generator` backed by PCG64 and seeded with the effective
seed. ``Design.seed`` always records the
effective seed, also when the seed was drawn, so every design can be
regenerated:

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [-5.0, 5.0]])
   >>> design = optiseed.sample(6, space, "best-candidate")
   >>> 0 <= design.seed < 2**63
   True
   >>> optiseed.sample(design.n_samples, design.space, design.method,
   ...                 config=design.config, seed=design.seed) == design
   True

What is guaranteed
------------------

**Restoring saved coordinates** is always guaranteed. The points read by
:func:`~optiseed.api.load_design` are bit-for-bit identical to the saved ones
(Python's :mod:`json` writes floats in a form that round-trips exactly), and
the same holds for :func:`~optiseed.api.save_points` and
:func:`~optiseed.api.load_points`, which write ``repr(float)``.

**Regenerating from the settings** — calling :func:`~optiseed.api.sample`
again with the recorded ``method``, ``config``, ``seed`` and ``n_samples``
(the number of saved points) — reproduces the same points only with the same
optiseed, NumPy and SciPy versions and the same environment. Exact agreement
across environments is not guaranteed, because of NumPy's random stream
compatibility policy and because the results of SciPy's optimizers
(L-BFGS-B in :doc:`methods/maxpro`, the ``random-cd`` optimization in
:doc:`methods/lhs`) can depend on the platform. Each saved design records the
three versions in ``Design.versions`` to
support this judgement.

Consequently, when exact coordinates matter (for example, the initial
population of a published experiment), keep the saved JSON or CSV file rather
than relying on regeneration.

The command line and the GUI call the same :func:`~optiseed.api.sample`, so a
seed entered there gives the same points as the Python API.

Points from elsewhere
---------------------

A CSV file of points does not record a method or seed, so it cannot be turned
into a :class:`~optiseed.api.Design`. Evaluate such files with
:func:`~optiseed.api.load_points` and :func:`~optiseed.api.evaluate_points`.
