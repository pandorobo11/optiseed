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

.. figure:: _static/gui/generate.png
   :alt: The optiseed GUI: the sidebar with the number of points, a bounds table with the dimensions temperature, pressure and time, and the seed; the Generate tab with a 30-point MaxPro design, its points table and its scatter-plot matrix.
   :width: 100%

   The **Generate** tab after sampling 30 MaxPro points with seed 42 in a three-dimensional space entered in the sidebar's bounds table.

Inputs
------

The main area has four tabs, **Generate** (one design), **Compare
methods** (several methods side by side), **Augment** (new points around
existing ones) and **Select** (points chosen from a candidate set). The
sidebar holds the inputs that the tabs share: the number of points, the
bounds and the seed (the **Augment** tab uses the bounds and the seed, and
asks for its own number of new points; the **Select** tab uses the bounds,
and the seed when it generates its candidates). Each tab has its own inputs; nothing is sampled or selected until
its button (**Generate**, **Compare**, **Augment** or **Select**) is
pressed.

Number of points
   A positive integer.
Bounds
   The search space, entered in one of two modes chosen above the input. Only
   the selected mode is used when **Generate** or **Compare** is pressed.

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

Invalid input is reported as an error message on the page.

Generate
--------

The **Generate** tab samples one design.

Method
   One of the methods in :doc:`methods/index`.
Config
   One widget per field of the method's config dataclass, initialized with its
   defaults: a checkbox for ``bool`` fields, a number input for positive
   integers, and a selection for fields such as ``LHSConfig.optimization``.

MaxPro runtime warning
   MaxPro's continuous refinement grows with the square of the number of
   points, so a large MaxPro design can take many seconds. When ``maxpro`` is
   selected and its rough runtime estimate exceeds 5 s, a warning above the
   run button gives the estimated time (it varies by machine) and suggests
   turning off ``continuous`` or reducing the number of points. The
   **Compare methods** and **Augment** tabs show the same warning for their
   MaxPro runs. In **Compare methods**, the estimate is multiplied by
   **Repeats**; for augmentation, it also counts the existing points.

After generation, the tab shows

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
  designs), and a caption says "showing m of n points". Each scatter cell
  then draws 30,000 divided by the number of scatter cells (2,000 with six
  dimensions). New points (**Augment**) and selected points (**Select**)
  come first and are all drawn when they fit in that limit; the existing
  points share the rest. The histograms, the strata table and the quality
  report always use all points;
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

Compare methods
---------------

The **Compare methods** tab helps to choose a method for a given space and
number of points. Select the methods (all by default), adjust the config of
each under **Config:** *method* (these widgets are separate from those of the
**Generate** tab), and press **Compare**. Every method is sampled with the
sidebar's number of points, space and seed, with a progress bar while the
methods run (MaxPro can take a while for many points; see the MaxPro
runtime warning above).

All methods use one seed, so the comparison is fair and reproducible. With a
blank seed, the first method is sampled with a fresh seed drawn by the library,
and that effective seed is reused for the others; the tab shows it. Entering it
as the seed reproduces the comparison, and with the same method and config the
**Generate** tab, the command line and Python give the same points.

Repeats
   A number from 1 to 10 (default 1). The metrics of one design depend on
   the seed, so a single comparison can favour a method by chance. With
   several repeats, every method is sampled again with further seeds and the
   table shows the mean of each metric over the repeats. Repeat 1 uses the
   effective seed itself, so one repeat gives exactly the results of a
   comparison without repeats. The seed of repeat *r* (2 to 10) is word
   *r* - 2 of ``numpy.random.SeedSequence(seed).generate_state(repeats - 1,
   dtype=numpy.uint64)`` shifted right by one bit (so that ``0 <= seed <
   2**63``), where ``seed`` is the effective seed; the words do not depend on
   the number of repeats, so increasing it keeps the earlier repeats. Every
   method uses the same seed within a repeat, and the tab lists the derived
   seeds. Entering one of them as the seed reproduces that repeat's designs.

.. figure:: _static/gui/compare.png
   :alt: The Compare methods tab: the Repeats input, the Focus selection, a table of quality metrics for sobol, lhs, gfp, best-candidate and maxpro with their mean rank, Pareto marks and the best values starred, and one scatter plot per method with temperature on the x-axis and pressure on the y-axis.
   :width: 100%

   Five methods compared with 30 points and seed 42 (one repeat): the metric table marks the best value of each metric, every method is on the Pareto front of all metrics and maxpro has the best mean rank, and the plots share their scales.

The results are:

- a **Focus** selection and a table with one row per method, the overall
  assessment (see below) and a column for each metric of
  :func:`~optiseed.api.evaluate` (see :doc:`methods/metrics`). With more than
  one repeat, each metric is the mean over the repeats followed by ``±`` its
  sample standard deviation (with ``n - 1`` in the denominator); a metric
  that is undefined in some repeats of a method is undefined (``None``) for
  that method, and a caption names it. An infinite value (for example the
  ``maxpro_criterion`` of points that share a coordinate) is kept: the mean
  of values that include ``inf`` (or ``-inf``) is that infinity and has no
  standard deviation, and it compares as usual (``inf`` is the worst value of
  a lower-is-better metric); when both ``inf`` and ``-inf`` occur, the metric
  is undefined for the method. The arrow in
  each header gives the better direction: lower (↓) for
  ``centered_discrepancy``, ``covering_radius`` and ``maxpro_criterion``,
  higher (↑) for ``min_distance`` and ``projection_2d_min_distance``. A ★
  marks the best value of each metric (all tied values, within a relative
  tolerance of ``1e-12``); a metric that is undefined for a design is shown
  as ``None`` and is never marked, and nothing is marked unless at least two
  methods have a value; with repeats, the means are marked. The last column
  is the wall-clock sampling time in seconds (the mean over the repeats),
  for orientation only: it depends on the machine and is not marked;
- one plot per method side by side, on the same scales: a scatter plot of the
  dimensions chosen as **x** and **y** (the first two by default), in real or
  unit-cube **Coordinates**. Choosing the same dimension for both, or a
  one-dimensional space, shows a histogram of that dimension per method; the
  histograms share one count axis, from zero to the largest bin count of any
  method. The scatter plots share the display budget of the scatter-plot matrix (about
  30,000 points in total) and say so when they show a subset. With repeats,
  the plots show the designs of repeat 1;
- downloads: **Metrics (CSV)**, the metrics with raw numbers
  (``metrics.csv``: one row per method and repeat, the repeats of each method
  together, with the columns ``method``, ``repeat`` (from 1), ``n_samples``,
  ``seed``, each metric under its plain name and ``time_s``);
  **Summary (CSV)** (``summary.csv``: one row per method with ``method``,
  ``repeats``, ``<metric>_mean`` and ``<metric>_sd`` for each metric,
  ``time_s_mean``, ``mean_rank``, ``pareto`` (``true`` or ``false``) and the
  ``focus`` used). Values are written at full precision, so they read back
  exactly; infinite values are written as ``inf`` or ``-inf``, and an
  undefined value (including NaN and the standard deviation of a single
  repeat) is an empty cell. **All (ZIP)** is an archive
  (``comparison.zip``) with ``metrics.csv``, ``summary.csv`` and the design
  JSON and points CSV of every method; and for each method its design JSON
  (``design-<method>.json``) and points CSV (``points-<method>.csv``, the same
  format as the **Generate** tab's points CSV and
  :func:`~optiseed.api.save_points`). The archive's members have a fixed time,
  permissions and "made by" system, so the same comparison gives the same ZIP
  bytes on every platform (with the same zlib). The designs and points
  CSVs, separately and in the archive, are those of repeat 1.

Overall assessment
   The **Focus** chooses the metrics that the assessment uses: **All
   metrics** (the default), **Coverage** (``min_distance`` and
   ``covering_radius``), **Projection** (``projection_2d_min_distance`` and
   ``maxpro_criterion``) or **Uniformity** (``centered_discrepancy``). It
   uses the mean values of these metrics, never the time; a metric of the
   focus that is undefined for any compared method (for example
   ``projection_2d_min_distance`` of a one-dimensional space) is left out,
   and a caption names it.

   Each metric of the focus ranks the methods from 1 (best), each in its
   better direction. Ties are decided once per metric: sorted from best to
   worst, a value ties with the one before it when the two are within a
   relative tolerance of ``1e-12``, so a chain of close values forms one
   group, and tied methods share the average of their ranks. **Pareto** (✓)
   marks the methods that no other compared method dominates, that is, no
   other method is at least as good on every metric of the focus and better
   on at least one (by these ranks, so dominance has no cycles and at least
   one method is always marked). **mean rank** averages each method's ranks
   over the metrics; ★ marks the lowest mean rank, which is always on the
   Pareto front.

   The assessment is relative to the compared methods only: adding or
   removing a method can change it. No method is best for every purpose, so
   choose the focus that matches what the design is for, and look at the
   individual metrics and the plots as well. The chosen focus is kept while
   the results are hidden and comes back with them.

Results are kept in the session, keyed by all their inputs (space, number of
points, method, config and effective seed): changing the plotted dimensions or
coordinates never samples again, and pressing **Compare** again with an
explicit seed reuses the results already computed (with their original time)
while they are among the 60 most recently used method results kept in the
session (enough for five methods with ten repeats).
A blank seed draws a new seed on every press.

The results belong to the inputs they were computed from. When the number of
points, the space, the seed, the selected methods, a config or the number of
repeats changes, or a **Compare** fails, the previous results and their downloads are hidden and
the tab asks to press **Compare** again.

Augment
-------

The **Augment** tab adds space-filling points to points you already have,
with :func:`~optiseed.api.augment` (see :doc:`augment`). It uses the sidebar's
bounds and seed; the sidebar's number of points is not used here, because it
would be ambiguous whether it counts the new points or all of them.

Existing points
   A table with one column per dimension of the sidebar space, labelled with
   the dimension names. Type or paste points into it, add rows at the bottom
   and delete rows by selecting them; rows whose cells are all empty are
   ignored, and a partly empty row is reported with its row number. The
   number of existing points is shown below the table, and **Clear** empties
   it. **Load points CSV or design JSON** replaces the table with

   - the points of a CSV file whose header row equals the dimension names of
     the sidebar space (as written by :func:`~optiseed.api.save_points` or
     the **Download points (CSV)** buttons), read with
     :func:`~optiseed.api.load_points`; or
   - all points of a design JSON written by
     :func:`~optiseed.api.save_design` (including an augmented design, whose
     points then all count as existing). The design's space must equal the
     sidebar space. Otherwise the tab shows both spaces and offers a button
     that loads the design's space into the sidebar bounds table; once the
     sidebar space matches (by that button or by editing the bounds), the
     points are loaded.

   An invalid file is reported with its name and leaves the table unchanged.
   While an invalid file, or a design whose space differs from the sidebar
   space, stays selected in the uploader, the tab reports it, hides the
   previous result and its downloads, and does not run, so the table the
   file was meant to replace is not used by mistake. The block ends when the
   file is removed from the uploader or replaced, when the design's space is
   loaded into (or entered in) the sidebar, or when **Keep the current table** is pressed to dismiss
   the file and run with the table as it is.
   The table columns follow the dimensions by position: renaming a dimension
   in the sidebar keeps the points. When the number of dimensions changes
   while the table holds points, the table is hidden with a warning until
   the space is restored or the points are cleared.
Number of new points
   A positive integer.
Method and config
   ``gfp``, ``best-candidate`` or ``maxpro``
   (:func:`~optiseed.api.list_augment_methods`), with the same config widgets
   as the **Generate** tab (but separate values). Sobol' and Latin hypercube
   designs are not offered: their structure holds only for the design as a
   whole.

.. figure:: _static/gui/augment.png
   :alt: The Augment tab: six existing points loaded from a CSV file, 14 new MaxPro points, and the scatter-plot matrix with existing points as blue squares and new points as red circles.
   :width: 100%

   Fourteen MaxPro points added to six existing points (blue squares) that cluster at low temperature and pressure; the new points (red circles) fill the rest of the space.

**Augment** shows the combined design, the existing points first:

- the points table with a ``role`` column (``existing`` or ``new``);
- the scatter-plot matrix, strata table and nearest-neighbour histogram of
  the **Generate** tab, with existing points in blue and new points in red
  (with one legend for colour and shape); in the scatter plots the existing
  points are slightly larger squares and the new points circles; histogram bars are stacked by role, and the strata table
  adds, for each role, the number of strata that hold a point of that role;
- the effective seed (drawn when the seed is blank);
- the quality report of the combined design;
- download buttons for the design JSON (schema version 2, with
  ``n_existing``), all points as CSV, and the new points only as CSV.

The design equals that of :func:`~optiseed.api.augment` for the same inputs.
To regenerate it from the design JSON in Python, run
``api.augment(design.points[:design.n_existing], design.n_samples -
design.n_existing, design.space, design.method, config=design.config,
seed=design.seed)`` (see :doc:`reproducibility`).

As in the **Compare methods** tab, the result belongs to the inputs it was
computed from: when the existing points, the number of new points, the space,
the method, its config or the seed changes (or the inputs become invalid),
the result and its downloads are hidden and the tab asks to press **Augment**
again; a failed **Augment** clears the previous result. Errors, such as
existing points outside the bounds or too few distinct candidates in very
narrow bounds, are shown in the tab.

Select
------

The **Select** tab chooses space-filling points from a finite set of
candidates with :func:`~optiseed.api.select` (see :doc:`select`). The
candidates are either generated in the sidebar space, optionally inside a
region given by constraints, or uploaded: for example the nodes of a grid,
or a pool of experiments that can be run. This is also how the GUI builds an
initial design inside a constrained region, or adds points to existing ones
there: **Generate in the space** with constraints, without or with existing
points. The selection itself is deterministic; generation uses the sidebar's
seed, and the number of points to select is entered in the tab.

Candidates
   **Generate in the space** (the default) or **Upload CSV**.
Constraints (optional)
   Conditions on the dimensions of the sidebar, in their original units, one
   per line; every line must hold. The syntax is that of
   :func:`~optiseed.api.parse_constraint` (see :ref:`select-constraints`):
   dimension names (in backticks when they contain spaces or punctuation),
   ``x[i]`` for the column ``i`` counted from 0, numbers, ``pi`` and ``e``,
   ``+ - * / **``, comparisons (also chained, such as ``0 <= a - b <= 3``),
   ``and``, ``or``, ``not``, ``abs``, ``sqrt``, ``exp``, ``log``, ``sin``,
   ``cos``, ``tan``, ``min`` and ``max``; ``#`` starts a comment. The
   placeholder shows an example in the sidebar's names. The text is parsed
   as you type: an invalid expression is reported under the box with its
   line and column, and **Select** is disabled until it is fixed. Leave the
   box empty (or with comments only) for no constraint.
Candidates per selected point (Generate)
   The pool holds this many candidates (default 10) per point to select. It
   is generated with :func:`~optiseed.api.feasible_candidates`: the first
   points of one scrambled Sobol' sequence, seeded with the sidebar's seed,
   that satisfy the constraints (without constraints, the first points of the
   sequence). About ten per point works well; larger pools push maximin
   selections towards the boundary of the region. **Generation budget**
   sets ``max_candidates`` of :class:`~optiseed.api.FeasibleConfig` (default
   ``2**20``), the number of points evaluated before generation gives up;
   raise it for a small feasible region. With a blank seed, every
   **Select** draws a fresh pool and shows its seed; with a seed, the pool
   of the previous **Select** is reused as long as the space, the
   constraints, the pool size, the seed and the budget are unchanged.
Upload CSV
   **Load candidates CSV or design JSON** reads the candidates from a points
   CSV whose header row equals the dimension names of the sidebar space
   (read with :func:`~optiseed.api.load_points`, as the command line's
   ``optiseed select`` does), or from all points of a design JSON with the
   same space. Every row is a candidate, numbered from 0 in file order; the
   number of candidates is shown below the uploader. The file is read again
   with the current sidebar space whenever it changes, so candidates outside
   new bounds are reported at once. A design JSON with another space is
   reported with both spaces and a button that loads the design's space into
   the sidebar. Removing the file from the uploader, or switching to
   **Generate in the space**, drops the candidates; upload the file again
   after switching back.
   With constraints, only the candidates that satisfy them are selectable,
   and the tab says how many passed; the selected indices still refer to
   rows of the uploaded file.
Existing points (optional)
   Points already chosen, such as experiments that were run before. The
   input is the one of the **Augment** tab (a table, or a points CSV or
   design JSON to load into it), with its own points. The selection keeps
   away from them, but does not return them; they need not be candidates
   and are not checked against the constraints. Leave the table empty to select without existing points.
Number of points to select
   A positive integer, at most the number of distinct candidates that differ
   from every existing point.
Criterion
   ``maximin`` (the default; farthest-first traversal) or ``maxpro`` (the
   candidate that adds the least to the MaxPro criterion); see
   :doc:`select`. A one-line description of the chosen criterion is shown
   below the selection.

.. figure:: _static/gui/select.png
   :alt: The Select tab: 150 candidates generated inside the region temperature + 10 * pressure <= 100, 15 points selected by maximin, and the scatter-plot matrix with the selected points as red circles over the unselected candidates as small faint grey dots.
   :width: 100%

   Fifteen points selected by maximin from 150 candidates generated inside the region temperature + 10 × pressure ≤ 100 (seed 42); the unselected candidates are drawn as small faint grey dots behind the selected points.

For example, with the space ``temperature`` 20–80, ``pressure`` 1–5 and
``time`` 10–60 in the sidebar and seed 42, choose **Generate in the space**,
enter

.. code-block:: text

   temperature + 10 * pressure <= 100

in **Constraints**, set **Number of points to select** to 15 and press
**Select**. The tab generates 150 candidates inside the region and selects
15 of them, the same points as

.. code-block:: python

   pool = api.feasible_candidates(space, "temperature + 10 * pressure <= 100", 150, seed=42)
   initial = api.select(pool.points, 15, space=space)

To add points to experiments already run inside the region, enter them as
existing points and press **Select** again.

**Select** shows

- with a generated pool, how many of the evaluated points satisfied the
  constraints (all of them without constraints), the feasible fraction, the
  pool size and its seed;
- the selected points in selection order, with an ``index`` column holding
  each point's 0-based row number among the candidates (the rows of the
  uploaded file, or of the candidate pool download);
- the scatter-plot matrix, strata table and nearest-neighbour histogram of
  the **Generate** tab for the existing and selected points (existing blue
  and selected red when there are existing points or candidates are drawn,
  with one legend for colour and shape; otherwise the selected points have
  the single colour of the **Generate** tab); in the scatter plots the
  existing points are slightly larger squares and the selected points
  circles, and the unselected candidates are drawn behind them as small,
  faint grey dots (with a single dimension there is no scatter
  plot, and the candidates are not drawn). Each scatter cell draws at most
  30,000 divided by the number of scatter cells (2,000 with six dimensions)
  existing and selected points. The selected points come first and are all
  drawn when they fit in that limit; the existing points share the rest, as
  a fixed pseudorandom subset when they do not all fit. At least one
  existing point is always drawn, so when the selected points alone fill
  the limit, the scatter cells draw one point more than the limit (2,001 with
  six dimensions). The unselected candidates only use what the selected and
  existing points leave of the limit, again as a fixed pseudorandom subset,
  and a caption says so.
  The histograms, strata table and nearest-neighbour distances count only
  the existing and selected points;
- the quality report of :func:`~optiseed.api.evaluate_points` for the
  existing and selected points together;
- download buttons for the selected points as CSV (as written by
  :func:`~optiseed.api.save_points`, the same file as ``--out`` of
  ``optiseed select``), the selected indices as CSV (the single column
  ``index`` in selection order, the same file as ``--indices-out``), and,
  with existing points, the existing followed by the selected points as CSV,
  and, with a generated pool, the pool as CSV (**Download candidate pool**).
  There is no design JSON: a selection has no seed or method to record, and
  is reproduced by selecting again from the same inputs.

The selection equals that of :func:`~optiseed.api.select` for the same
inputs. As in the other tabs, the result belongs to the inputs it was
computed from: when the candidate source, the candidates, the constraints,
the pool size, the seed or the budget of a generated pool, the existing
points, the number of points to select, the space or the criterion changes
(or the inputs become invalid), the result and its downloads are hidden and the tab asks to press
**Select** again; a failed **Select** clears the previous result. Errors,
such as more points requested than selectable candidates, are shown in the
tab.

Documentation
-------------

The GUI links this manual. ``optiseed-gui`` looks for the
rendered HTML manual, in this order,

1. in the directory named by the ``OPTISEED_DOCS_DIR`` environment variable;
2. in ``docs/_build/html`` of a source checkout (for editable installs);
3. in the copy bundled in the installed wheel,

and serves the first one that contains an ``index.html`` on ``127.0.0.1``, on
a free port, while the app runs. When a manual is served,

- **Manual** at the top of the sidebar opens its home page;
- **About** *method*, below the method selection of the **Generate** and
  **Augment** tabs, opens the page of the selected method, and **About
  selection** in the **Select** tab opens :doc:`select`.

The pages open in a new browser tab, so the GUI keeps its inputs and results.
Without a manual (for example in a source checkout where it has not been
built), the links are not shown and the sidebar says that the manual is not
built, with the command that builds it from the repository root:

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
