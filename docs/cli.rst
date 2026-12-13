Command line
============

Installing ``optiseed`` provides the ``optiseed`` command. It needs no extras.

Synopsis
--------

.. code-block:: text

   optiseed sample --method METHOD --n N (--bounds JSON | --space FILE)
                   [--seed SEED] [--config JSON] --out PATH
   optiseed augment --existing POINTS.csv --space FILE --method METHOD --n N
                    [--seed SEED] [--config JSON] --out PATH
   optiseed select CANDIDATES.csv --space FILE --n N [--existing POINTS.csv]
                   [--criterion {maximin,maxpro}] --out OUT.csv
                   [--indices-out INDICES.csv]
   optiseed evaluate DESIGN.json
   optiseed evaluate POINTS.csv --space FILE
   optiseed methods

``optiseed --help`` and ``optiseed COMMAND --help`` print the full usage.

``sample``
----------

Generates a design and writes it to ``--out``:

``--method METHOD``
   One of ``sobol``, ``lhs``, ``gfp``, ``best-candidate``, ``maxpro``.
``--n N``
   Number of points.
``--bounds JSON``
   A JSON list of ``[lower, upper]`` pairs, one per dimension, for example
   ``'[[0, 1], [-5, 5]]'``. Dimension names default to ``x0, x1, ...``.
``--space FILE``
   Instead of ``--bounds``: a JSON file with ``"bounds"`` (as for
   ``--bounds``) and optionally ``"names"``, for example
   ``{"bounds": [[0, 1], [-5, 5]], "names": ["width", "angle"]}``. You can read
   and write this format in Python with :func:`~optiseed.api.load_space` and
   :func:`~optiseed.api.save_space`.
``--seed SEED``
   Seed with ``0 <= SEED < 2**63``. Omitted: a fresh seed is drawn and
   printed.
``--config JSON``
   A JSON object with fields of the method's config, for example
   ``'{"candidate_ratio": 20}'`` for ``gfp``. Omitted fields keep their
   defaults; unknown fields are an error. See :doc:`api` for the fields.
``--out PATH``
   ``*.json`` writes the full design (points, space, method, config, seed, and
   package versions); ``*.csv`` writes only the points with a header row of
   dimension names. Any other suffix is an error.

The command prints one summary line with the effective seed, so a CSV output
can be regenerated with ``--seed``:

.. code-block:: console

   $ optiseed sample --method lhs --n 20 --bounds '[[0, 1], [-5, 5]]' --seed 42 --out design.json
   wrote 20 points (lhs, n_dim=2, seed=42) to design.json

``augment``
-----------

Adds ``N`` points to the points of a CSV file (:doc:`augment`) and writes all
points to ``--out``, the existing ones first:

``--existing CSV``
   Points to keep, with a header row equal to the dimension names of
   ``--space`` (for example the output of ``sample --out points.csv``).
``--space FILE``
   The space JSON file, as for ``sample``. It is required, because the CSV
   header must match its names.
``--method METHOD``
   One of ``gfp``, ``best-candidate``, ``maxpro``. ``sobol`` and ``lhs`` exit
   with status 1 and explain why they cannot augment.
``--n N``
   Number of points to add.
``--seed``, ``--config``, ``--out``
   As for ``sample``. A ``*.json`` output records ``n_existing``; a
   ``*.csv`` output holds all points.

.. code-block:: console

   $ optiseed augment --existing points.csv --space space.json --method maxpro --n 10 --seed 1 --out augmented.json
   wrote 30 points (20 existing + 10 new; maxpro, n_dim=2, seed=1) to augmented.json

``select``
----------

Selects ``N`` points from the candidates of a CSV file (:doc:`select`). The
selection is deterministic, so there is no ``--seed``:

``CANDIDATES``
   CSV file of candidates with a header row equal to the dimension names of
   ``--space``, read by :func:`~optiseed.api.load_points`.
``--space FILE``
   The space JSON file, as for ``sample``.
``--n N``
   Number of points to select.
``--existing CSV``
   Optional points already chosen, in the same CSV format. They are taken
   into account but not written to ``--out``.
``--criterion {maximin,maxpro}``
   Selection criterion; default ``maximin``.
``--out PATH``
   A ``*.csv`` file of the selected points in selection order, with a header
   row of dimension names, so :func:`~optiseed.api.load_points` and
   ``optiseed evaluate`` read it like any points file. Other suffixes are an
   error (there is no JSON format for selections).
``--indices-out PATH``
   Optional ``*.csv`` file with a single ``index`` column containing the
   0-based row number of each selected point in ``CANDIDATES`` (data rows only,
   excluding the header), in selection order. Keeping indices in a separate
   file lets ``--out`` stay a plain points file. ``--indices-out`` must be a
   different file from ``--out``.

.. code-block:: console

   $ optiseed select feasible.csv --space space.json --n 10 --existing done.csv --criterion maxpro --out next.csv --indices-out next-rows.csv
   selected 10 of 5000 candidates (3 existing; maxpro, n_dim=2) to next.csv

.. note::

   For constrained regions, generate a pool of feasible candidates in Python
   (:doc:`constraints`) and save it with :func:`~optiseed.api.save_points` for
   ``optiseed select``, or enter constraints directly in the GUI's **Select**
   tab (:doc:`gui`).

``evaluate``
------------

Prints the quality metrics (:doc:`methods/metrics`) of a design JSON file, or
of a points CSV file together with ``--space``, one ``name: value`` line per
metric. Floats are printed with ``repr``; metrics that are undefined for the
input are printed as ``None``.

.. code-block:: console

   $ optiseed evaluate design.json
   n_samples: 20
   n_dim: 2
   centered_discrepancy: ...
   min_distance: ...
   covering_radius: ...
   projection_2d_min_distance: ...
   maxpro_criterion: ...

``methods``
-----------

Lists the sampling methods, one per line.

Exit status
-----------

``0``
   Success.
``1``
   Invalid input values (for example invalid bounds, an unknown config field,
   or an out-of-range seed) or unreadable files. A message starting with
   ``optiseed: error:`` is printed on standard error.
``2``
   Command-line usage errors reported by :mod:`argparse`, such as a missing
   required option or an unknown method name.
