Selecting from candidates
=========================

:func:`~optiseed.api.select` picks ``n_samples`` space-filling points from a
finite list of candidates that you provide. Use it whenever only specific
points are allowed or available:

- **A fixed list of allowed points:** such as the settings on a test rig or the
  configurations a supplier offers.
- **Candidates from a constrained region:** generate feasible points inside a
  constraint with :func:`~optiseed.api.feasible_candidates` and pick a
  well-spaced subset (see :doc:`constraints`).
- **Available experiments:** decide which precomputed simulations, stored
  materials, or available setups to evaluate first.

When every point in the search space is allowed—including spaces with integer,
discrete, categorical, or boolean parameters (:doc:`parameter-types`)—use
:func:`~optiseed.api.sample` (or :func:`~optiseed.api.augment` if you already
have points) instead. Those functions can place points anywhere in the space and
usually give better points than picking from a fixed pool.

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

Both ``candidates`` and ``existing`` must be finite 2-D arrays inside ``space``
(you can load candidates from a CSV file with :func:`~optiseed.api.load_points`).
The returned :class:`~optiseed.api.Selection` stores:

- ``indices``: the 0-based row indices into ``candidates`` in selection order,
- ``points``: the selected coordinates (``candidates[indices]``),
- ``space``, ``config``, and ``n_existing``.

Accounting for existing points
------------------------------

If you already have completed experiments, pass them as ``existing``. They steer
new picks away from already-covered areas and are not included in the returned
selection (``existing`` points do not need to appear in ``candidates``). To
score existing and selected points together, stack them and call
:func:`~optiseed.api.evaluate_points`:

.. doctest::

   >>> existing = np.array([[0.1, 0.1], [0.4, 0.5]])
   >>> after = optiseed.select(feasible, 6, space=space, existing=existing)
   >>> after.n_existing
   2
   >>> report = optiseed.evaluate_points(
   ...     np.vstack([existing, after.points]), space=space)
   >>> report.n_samples
   8

When only a finite candidate list or a constrained region is allowed, pass
``reference_points=feasible`` (for an exact covering radius over those
candidates) or ``constraint=...`` (to measure coverage only inside the feasible
region; for a linear equality involving a continuous parameter, pass the
candidate pool as ``reference_points`` instead); see
:ref:`evaluating-constrained-points`.

Selection criteria
------------------

Choose the criterion with :class:`~optiseed.api.SelectConfig`. Both criteria
scale parameters to 0–1 normalized coordinates first so parameters with
different ranges count equally.

``"maximin"``
   Spaces the points far apart: at each step, it picks the candidate farthest
   from its nearest existing or already-selected point. When numeric
   parameters are mixed with categorical or boolean ones, "farthest" also
   takes the distance in the numeric parameters alone into account. This
   discourages repeating the same numeric values with a different label (see
   :ref:`choosing-mixed-spaces`).
``"maxpro"`` (default)
   Keeps points spread out across every subset of parameters, picking at each
   step the candidate that best improves the **MaxPro criterion** (see
   :doc:`methods/maxpro` and :doc:`methods/metrics`). Grids and candidate lists
   with repeated coordinate values are handled automatically.

The default suits problems where only some of the parameters may matter. Its
points tend to sit closer together in the full space than those of
``"maximin"``, so choose ``"maximin"`` when even spacing matters most, for
example with only two parameters that both matter.

.. doctest::

   >>> grid = [[x, y] for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)]
   >>> optiseed.select(grid, 3, space=space).points.tolist()
   [[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]]
   >>> maximin = optiseed.SelectConfig(criterion="maximin")
   >>> optiseed.select(grid, 5, space=space, config=maximin).points.tolist()
   [[0.5, 0.5], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

Determinism and duplicates
--------------------------

:func:`~optiseed.api.select` is completely deterministic and uses no seed: the
same inputs always give the same result (under the same NumPy and SciPy
versions).

Duplicate candidates and candidates equal to an ``existing`` point are skipped
automatically. If fewer than ``n_samples`` distinct selectable candidates
remain, :class:`ValueError` is raised.

Performance
-----------

Both criteria keep one running score per candidate rather than building a full
pairwise distance matrix, so memory usage stays modest even for large candidate
pools—selecting from 100,000 candidates in ten dimensions uses only a few tens
of megabytes.

GUI
---

The **Constraints & Select** tab of the GUI (:doc:`gui`) lets you either
generate candidates in the space (with optional constraints from
:doc:`constraints`) or upload a CSV or design JSON file, pass optional existing
points, inspect plots and quality metrics, and download the selected points,
indices, and candidate pool.

References
----------

- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster
  distance. *Theoretical Computer Science*, 38, 293–306.
- Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for
  computer experiments. *Biometrika*, 102(2), 371–380.
- Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments with
  multiple types of factors: the MaxPro approach. *Journal of Quality
  Technology*, 52(4), 343–354.
