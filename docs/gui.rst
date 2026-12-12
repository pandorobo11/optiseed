Graphical interface
===================

The optional GUI is a Streamlit app. Install the ``gui`` extra (see
:doc:`getting-started`) and start it:

.. code-block:: console

   optiseed-gui

Arguments after ``optiseed-gui`` are passed on to ``streamlit run``, for
example ``optiseed-gui --server.port 8502``. Without the extra,
``optiseed-gui`` fails with a :class:`RuntimeError` that explains how to
install it; the library and the ``optiseed`` command work without Streamlit,
and ``import optiseed`` never imports it.

Inputs
------

The sidebar holds the inputs; nothing is generated until **Generate** is
pressed.

Method
   One of the methods in :doc:`methods/index`.
Number of points
   A positive integer.
Bounds
   The search space, entered in one of two modes chosen above the input. Only
   the selected mode is used when **Generate** is pressed.

   **Table** (the default)
      One row per dimension with the columns ``name``, ``lower`` and
      ``upper``. Add rows at the bottom of the table and delete them by
      selecting them. Rows whose cells are all empty are ignored. Give a name
      on every row or on none; without names, ``x0, x1, ...`` are used.
      Names are used exactly as entered, including leading or trailing
      spaces. Errors name the row, counting from 1 (for duplicate names,
      every row that repeats the name).
   **Text**
      One dimension per line, either ``lower, upper`` or
      ``name, lower, upper``, for example::

         width, -5, 5
         height, 100, 200

      Give a name on every line or on none. This mode is convenient for
      pasting many dimensions.

   Switching modes keeps the content of both. Under **Fill or load the
   table**:

   - **Fill table** replaces the table with **Dimensions** rows named
     ``x0, x1, ...``, all with the same **Lower** and **Upper** bounds;
   - **Load space or design JSON** replaces the table with the space of an
     uploaded file: either a space file as read by
     :func:`~optiseed.api.load_space` (the same format as the ``--space``
     option of the command line, for example
     ``{"bounds": [[0, 1], [-5, 5]], "names": ["width", "angle"]}``) or a
     design JSON written by :func:`~optiseed.api.save_design`. An invalid
     file is reported with its name and leaves the table unchanged.

   Both switch to table mode, where the rows can be edited further.
Seed
   A decimal integer with ``0 <= seed < 2**63``, or blank to draw a fresh
   seed. The seed is a text field rather than a number field because a
   browser cannot represent integers above ``2**53 - 1`` exactly, and
   effective seeds go up to ``2**63 - 1``.
Config
   One widget per field of the method's config dataclass, initialized with its
   defaults: a checkbox for ``bool`` fields, a number input for positive
   integers, and a selection for fields such as ``LHSConfig.optimization``.

Invalid input is reported as an error message on the page.

Results
-------

After generation, the page shows

- the points as a table (one column per dimension);
- a scatter-plot matrix of the dimensions: the lower triangle holds a
  scatter plot of every pair, and the diagonal a histogram of each dimension
  over its bounds. While every bin can be at least two pixels wide, the
  histogram has as many equal-width bins as there are points (the strata), so
  a Latin hypercube design shows exactly one point per bin. With more points
  it has half as many bins as the cell is wide, and a table below the matrix
  counts, for each shown dimension, how many of the ``n_samples`` equal strata
  hold exactly one point, none, or several. Bins are computed exactly, before
  plotting. With one dimension only the histogram is shown. Up to six
  dimensions are shown; with more, a **Dimensions** selection chooses up to
  six of them (the first six by default). The **Coordinates** switch shows
  real coordinates or unit-cube coordinates (each dimension scaled from its
  bounds to ``[0, 1]``). To keep the page responsive, the scatter plots draw
  about 30,000 points in total: above that they show a fixed pseudorandom
  subset of the points (evenly spaced indices would alias with Sobol'
  designs), and a caption says "showing m of n points". The histograms,
  the strata table and the quality report always use all points;
- for two or more points, a histogram of nearest-neighbour distances: the
  Euclidean distance, in unit-cube coordinates, from each point to its
  nearest other point. A narrow distribution means similar local spacing; a
  tail towards zero shows points that are close together. A narrow
  distribution does not mean that the points cover the space (evenly spaced
  clusters can leave large holes): the covering radius
  (``covering_radius``) in the quality report measures that;
- the effective seed, which regenerates the same points in the GUI, the
  command line or Python (see :doc:`reproducibility`);
- the quality report of :func:`~optiseed.api.evaluate`;
- download buttons for the design JSON (as written by
  :func:`~optiseed.api.save_design`) and the points CSV (as written by
  :func:`~optiseed.api.save_points`).

The GUI calls :func:`~optiseed.api.sample` with exactly the values entered, so
its points equal those of the Python API and the command line for the same
inputs.

Documentation
-------------

This manual is available inside the GUI. ``optiseed-gui`` looks for the
rendered HTML manual, in this order,

1. in the directory named by the ``OPTISEED_DOCS_DIR`` environment variable;
2. in ``docs/_build/html`` of a source checkout (for editable installs);
3. in the copy bundled in the installed wheel,

and serves the first one that contains an ``index.html`` on ``127.0.0.1``, on
a free port, while the app runs. When a manual is served,

- **Manual** at the top of the sidebar opens its home page in a new tab;
- **About** *method*, below the method selection, opens the page of the
  selected method;
- **Show documentation** replaces the result area with the manual: choose a
  topic to show it in the page, or open it in a new tab. Switching it off
  shows the last result again.

Without a manual (for example in a source checkout where it has not been
built), the links are not shown and **Show documentation** explains how to
build it from the repository root:

.. code-block:: console

   uv run --group docs sphinx-build -W -b html docs docs/_build/html

The page reads the manual's base URL from the ``OPTISEED_DOCS_URL``
environment variable, which ``optiseed-gui`` sets; only ``http`` and
``https`` URLs are used. Set it yourself before starting ``optiseed-gui`` to
point the links at a manual hosted elsewhere when no local manual is found.

.. note::

   The manual is served on the loopback address of the machine running
   ``optiseed-gui``. When the GUI is opened from another machine (for
   example with ``--server.address 0.0.0.0``), the documentation links point
   to that other machine's ``127.0.0.1`` and do not work; read the manual
   on the server machine or build it locally instead.

Entry point
-----------

.. autofunction:: optiseed.gui.main
