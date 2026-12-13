Selecting from candidates
=========================

:func:`~optiseed.api.select` picks ``n_samples`` space-filling points from a
finite list of candidates that you provide. Use it whenever only specific
points are allowed or available:

- **Constrained regions:** Generate feasible points inside a constraint with
  :func:`~optiseed.api.feasible_candidates` and pick a well-spaced subset (see
  :doc:`constraints`).
- **Discrete grids:** Parameters limited to discrete values (such as layer
  counts or standard component sizes) naturally form a grid of candidates.
- **Candidate pools:** Pick which precomputed simulations, stored materials,
  or available test setups to evaluate first.

If you already have completed experiments, pass them as ``existing``. They
steer new picks away from already-covered areas and are not included in the
returned selection.

.. doctest::

   >>> import numpy as np
   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [0.0, 1.0]], ("x0", "x1"))
   >>> pool = optiseed.sample(512, space, "sobol", seed=0).points
   >>> feasible = pool[pool.sum(axis=1) <= 1.0]
   >>> selection = optiseed.select(feasible, 8, space=space)
   >>> selection.points.shape, bool((selection.points.sum(axis=1) <= 1.0).all())
   ((8, 2), True)
   >>> bool((selection.points == feasible[selection.indices]).all())
   True

Both ``candidates`` and ``existing`` must be finite 2-D arrays inside the
bounds of ``space`` (``existing`` points do not need to appear in
``candidates``). You can load candidates from a CSV file with
:func:`~optiseed.api.load_points`.

The returned :class:`~optiseed.api.Selection` stores:

- ``indices``: the 0-based row indices into ``candidates`` in selection order,
- ``points``: the selected coordinates (``candidates[indices]``),
- ``space``, ``config``, and ``n_existing``.

To evaluate the quality of existing and selected points together, stack them
and call :func:`~optiseed.api.evaluate_points`:

.. doctest::

   >>> existing = np.array([[0.1, 0.1], [0.4, 0.5]])
   >>> after = optiseed.select(feasible, 6, space=space, existing=existing)
   >>> after.n_existing
   2
   >>> report = optiseed.evaluate_points(
   ...     np.vstack([existing, after.points]), space=space)
   >>> report.n_samples
   8

Selection criteria
------------------

Choose the criterion with :class:`~optiseed.api.SelectConfig`. Both criteria
scale all dimensions to the unit cube first so parameters with different
ranges count equally.

``"maximin"`` (default)
   At each step, picks the candidate farthest (in Euclidean distance) from its
   nearest existing or already-selected point. This greedily maximizes the
   minimum spacing between points—the same rule as :doc:`methods/gfp` applied
   to your candidate set.
``"maxpro"``
   At each step, picks the candidate that adds the least to the MaxPro
   criterion of the existing and selected points. This keeps points well
   separated across every subset of dimensions, not only in the full space
   (see :doc:`methods/maxpro`).

.. doctest::

   >>> grid = [[x, y] for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)]
   >>> optiseed.select(grid, 5, space=space).points.tolist()
   [[0.5, 0.5], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
   >>> maxpro = optiseed.SelectConfig(criterion="maxpro")
   >>> optiseed.select(grid, 3, space=space, config=maxpro).points.tolist()
   [[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]]

MaxPro on grids
~~~~~~~~~~~~~~~

Standard MaxPro becomes infinite whenever two points share an exact
coordinate, which happens constantly on discrete grids. To handle grids
cleanly, ``select`` automatically detects dimensions that have repeated
coordinate values among the distinct rows of your candidates and any existing
points, and applies the discrete-factor MaxPro extension of Joseph, Gul, and Ba
(2020). Sharing a
level is still penalized—pushing selections to spread across levels—without
scoring as infinite or forcing every level to be distinct. Dimensions without
repeated values use the standard continuous MaxPro formula.

Determinism and duplicates
--------------------------

Selection is completely deterministic and uses no random numbers or seed: the
same inputs always produce the same result (under the same NumPy and SciPy
versions).

- When no ``existing`` points are provided, the first selected point is the
  candidate closest to the center of the unit cube.
- Ties go to the candidate with the earlier row index.
- Duplicate candidates and candidates equal to an ``existing`` point are
  skipped automatically (for duplicate candidates, only the first occurrence
  can be chosen). If fewer than ``n_samples`` distinct selectable candidates
  remain, :class:`ValueError` is raised.

Performance
-----------

Both criteria maintain a running score per candidate rather than building a
full pairwise distance matrix, so memory usage stays modest even for large
candidate pools—for example, selecting from 100,000 candidates in ten
dimensions uses only a few tens of megabytes.

Command line
------------

.. code-block:: console

   $ optiseed select feasible.csv --space space.json --n 10 --existing done.csv --out next.csv --indices-out next-rows.csv
   selected 10 of 5000 candidates (3 existing; maximin, n_dim=2) to next.csv

``--out`` writes the selected points as CSV, and ``--indices-out`` writes
their 0-based row indices from the input CSV. See :doc:`cli` for all options.

Graphical interface
-------------------

The **Select** tab of the GUI (:doc:`gui`) lets you either generate candidates
in the space (with optional constraints from :doc:`constraints`) or upload a
CSV or design JSON, pass optional existing points, inspect plots and quality
metrics, and download the selected points, indices, and candidate pool.

References
----------

- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments
  with multiple types of factors: the MaxPro approach. *Journal of Quality
  Technology*, 52(4), 343–354.
