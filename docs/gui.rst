Graphical interface
===================

The optional GUI is a Streamlit app. Install the ``gui`` extra (see
:doc:`getting-started`) and launch it from a terminal:

.. code-block:: console

   optiseed-gui

Any extra flags are forwarded to ``streamlit run``, for example
``optiseed-gui --server.port 8502``. The Python library works without the
``gui`` extra installed.

The page is available in English and Japanese. Switch it at any time with
**Language / 言語** at the top of the sidebar; your inputs and results are
kept, and the page shows the **Generate** tab. The choice is added to the page
URL as ``?lang=en`` or ``?lang=ja``, so reloading the page keeps it, and the
browser's Back and Forward buttons return to the previous language. To choose
the language at launch, use ``--lang``:

.. code-block:: console

   optiseed-gui --lang ja

or set the ``OPTISEED_GUI_LANGUAGE`` environment variable to ``en`` or ``ja``.
Otherwise the page follows the browser's language (Japanese for a Japanese
browser, English for any other). Method names, metric and dimension names, the
``index`` and ``role`` columns, downloaded files, and library error messages
stay in English. ``optiseed-gui --help`` lists the options.

.. figure:: _static/gui/generate.png
   :alt: The optiseed GUI: the sidebar with the number of points, a Parameters table with the dimensions temperature, pressure, and time, and the seed; the Generate tab with 30 MaxPro points, the points table, and the scatter-plot matrix.
   :width: 100%

   The **Generate** tab after generating 30 MaxPro points with seed 42 in a three-dimensional space entered in the sidebar **Parameters** table.

Sidebar settings
----------------

The main page has four tabs: **Generate**, **Compare methods**, **Add points**,
and **Constraints & Select**. The **Shared settings** sidebar holds the inputs
shared across tabs. Nothing runs until you press a tab's action button.

Number of points
   A positive integer used by **Generate** and **Compare methods**. (**Add
   points** and **Constraints & Select** have their own point-count inputs.)
Parameters
   The search space, entered in the **Parameters** table: one row per dimension with
   ``name``, ``kind``, ``lower``, ``upper``, and ``levels`` columns. ``kind``
   defaults to ``continuous`` and accepts ``continuous``, ``integer``,
   ``discrete``, ``categorical``, or ``boolean`` (see :doc:`parameter-types`).
   ``continuous`` and ``integer`` use ``lower`` and ``upper``; ``discrete`` and
   ``categorical`` use ``levels`` as comma-separated values (for example
   ``0, 1, 3`` or ``low, high``); ``boolean`` needs only a name. Changing
   ``kind`` clears values that the new kind does not use, and changing a kind
   or the order of levels marks existing results and cached comparisons stale.
   Add or delete rows directly in the editor; blank rows are ignored. Provide
   names on every row or leave all names blank to use ``x0, x1, ...``.

   In ``levels``, ``discrete`` values must be ASCII decimal numbers (such as
   ``0, 1, 3`` or ``-1.5, 1e3``; ``nan``, ``inf``, full-width digits, and the
   Unicode minus sign are rejected), while ``categorical`` values are always
   text labels (for example ``low, high``; ``1`` is the label ``"1"``).
   Unquoted fields are stripped of surrounding whitespace and must not contain
   ``"``; put double quotes around a label that contains a comma, ``"``, a line
   break, or leading/trailing spaces, and double each ``"`` inside it (for
   example ``"a, b", c`` or ``"12"" pipe"``). Empty fields (such as ``a,,b`` or
   ``""``), unclosed quotes, and text after a closing quote are errors. JSON
   arrays are not accepted: a cell starting with ``[`` and ending with ``]`` is
   rejected when it has more than one field or fails to parse (such as
   ``[0, 1]`` or ``["a"]``), whereas brackets are otherwise ordinary characters
   (``[a]`` alone, or ``"[low", high]`` with the first label quoted). Spaces
   loaded from files display levels in this format, and copied ``levels`` cells
   can be pasted back unchanged, except that the clipboard turns line breaks
   inside quoted labels into spaces.

   To enter many dimensions, copy tab-separated rows from a spreadsheet with
   all five columns (``name``, ``kind``, ``lower``, ``upper``, ``levels``),
   without a header row, and paste starting at the first ``name`` cell (rows
   are added as needed); ``⇥`` marks a tab below::

      width⇥continuous⇥-5⇥5⇥
      depth⇥integer⇥1⇥5⇥
      solver⇥categorical⇥⇥⇥a, b

   Only the five kinds above are accepted in ``kind``, and ``lower`` /
   ``upper`` require ASCII numbers (such as ``-1.5`` or ``1e3``; full-width
   digits and the Unicode minus sign are not accepted). Pasted values that do
   not fit their column are ignored by the table editor.

   If any row's ``name`` is a plain ASCII number or ``name`` (in any case), a
   warning appears below the table listing the affected row numbers so you can
   spot a paste that started in the wrong column, had too few columns, or
   included a header row. Note that a three-column paste (``name``, ``lower``,
   ``upper``) shifts values into the wrong columns—putting ``lower`` into
   ``kind`` (where it is ignored) and ``upper`` into ``lower``—and is not
   detected by this warning because ``name`` still looks valid.

   While the table does not yet define a valid space, a caption below the table
   explains why (``The table is not a valid space yet: ...``), **Download space
   (JSON)** is disabled, and the **Generate** tab shows *Fix the parameters in
   the sidebar first.* There are two exceptions: after you press **Generate**
   with invalid bounds, the tab shows the error itself instead, and a design
   that you generated from a continuous-only table stays visible, with its
   downloads, while you edit continuous bounds.

   Dimension names and categorical labels must be unique and non-empty. Because
   they are written to CSV files, they must not start with a tab or a carriage
   return, and neither the string nor any part after a ``;``, a tab, or a line
   break may start with ``=``, ``+``, ``-``, or ``@`` (after optional spaces
   and double quotes), because spreadsheets could read the CSV cell as a
   formula.

   Under **Fill, load or save the table**, **Fill table** populates uniform
   continuous bounds for a chosen number of dimensions, **Load space or result
   (JSON)** loads a continuous or mixed space from a space file
   (:func:`~optiseed.api.load_space`) or a saved design JSON
   (:func:`~optiseed.api.save_design`), and **Download space (JSON)** saves
   the current table as ``space.json`` (written by
   :func:`~optiseed.api.save_space`, using schema version 2 for mixed spaces
   and the continuous format for continuous-only spaces). Reload that file
   later through **Load space or result (JSON)** or in Python with
   :func:`~optiseed.api.load_space`.
Seed
   An integer from ``0`` to ``2**63 - 1``, or leave blank to draw a fresh
   seed automatically.

Generate
--------

The **Generate** tab creates a single design with :func:`~optiseed.api.sample`,
producing the exact same points as the Python API for the same inputs.

1. Pick a **Method** (see :doc:`methods/index`) and optionally open **Method
   options** to adjust method settings. Hover each option's help icon for a
   short description. For ``maxpro``, leave **Auto** checked next to
   ``swap_iterations`` to scale automatically with the problem size, or uncheck
   it to enter a custom value.
2. When a large ``maxpro`` design is estimated to take more than a few seconds,
   a warning appears above **Generate** suggesting how to speed it up (for
   example, turning off ``continuous``). **Compare methods** and **Add points**
   show the same warning when applicable.
3. Press **Generate** to view:

   - the **Seed used** (use it to reproduce the points later; see
     :doc:`reproducibility`) and a table of generated points (showing labels
     and truth values instead of internal codes for mixed spaces);
   - a scatter-plot matrix (pairwise scatter plots below the diagonal and
     per-dimension histograms with about √n equal-width bins on the diagonal)
     with **Original** and **0–1 normalized** coordinate views. For categorical
     and boolean dimensions, axes show declared levels in declaration order and
     diagonal cells show frequency bar charts counting points per level
     (excluded from the interval coverage table); numeric discrete levels use
     their actual numeric values in the **Original** view and the centers of
     equal-width bins in the **0–1 normalized** view. For more than six
     dimensions, pick up to six
     in **Dimensions**. For very large designs, scatter plots display a
     representative subset for responsiveness while histograms, the interval
     coverage table, and metrics always use all points;
   - a histogram of nearest-neighbor distances (in 0–1 normalized coordinates
     for continuous spaces, or using normalized mixed distances for mixed
     spaces; shown for two or more points);
   - the quality report (:func:`~optiseed.api.evaluate`); metrics that are not
     defined for the space—such as ``centered_discrepancy`` for mixed spaces,
     or distance metrics with too few dimensions or points—are shown as **not
     applicable** with the reason;
   - **Download result (JSON)** (design JSON, :func:`~optiseed.api.save_design`)
     and **Download points (CSV)** (:func:`~optiseed.api.save_points`).

Compare methods
---------------

The **Compare methods** tab runs multiple methods side by side on the same
space, point count, and seed so you can compare their quality metrics and
visual distributions.

.. figure:: _static/gui/compare.png
   :alt: The Compare methods tab: the Repeats input, the Focus selection, a table of quality metrics for sobol, lhs, gfp, best-candidate, and maxpro with their average rank, Pareto marks, and the best values starred, and one scatter plot per method with temperature on the x-axis and pressure on the y-axis.
   :width: 100%

   Five methods compared with 30 points and seed 42: the metric table stars the best value per metric, summarizes Pareto optimality and average rank, and displays side-by-side scatter plots on shared scales.

Select which **Methods** to run, optionally expand **Method options:** *method*
to tune any method independently of the **Generate** tab, and choose **Repeats**
(1 to 10) to average metrics over multiple seeds derived from the sidebar seed.
When the seed is blank, one fresh seed is drawn and shared across all methods.

Press **Compare** to see:

- **Focus** and the metrics table: choose **All metrics**, **Coverage**,
  **Projection**, or **Uniformity** to rank methods for your goal. Arrows show
  whether lower (↓) or higher (↑) is better, ★ marks the best value per metric
  and best average rank, and ✓ marks Pareto-optimal methods. With multiple
  repeats, cells show ``mean ± standard deviation`` and the tab lists the
  derived seeds. Metrics that are not applicable (such as
  ``centered_discrepancy`` for mixed spaces) are excluded from rankings and
  Pareto checks. Timing is shown for reference only and is excluded from
  rankings.
- **Distribution**: side-by-side scatter plots (or histograms when ``x`` and
  ``y`` are the same dimension or the space is 1D) on shared axes. With
  repeats, plots show repeat 1.
- **Downloads**: **Metrics (CSV)** (one row per method and repeat), **Summary
  (CSV)** (means, standard deviations, and rankings), **All (ZIP)** (the CSVs
  plus each method's repeat-1 design and points), and individual repeat-1
  design JSON and points CSV downloads for each method.

If you change any sampling input after comparing, previous results are hidden
until you press **Compare** again (or restore the previous inputs); changing
**Focus** or plot controls updates the view immediately.

Add points
----------

The **Add points** tab adds new space-filling points around points you already
have using :func:`~optiseed.api.augment` (see :doc:`augment`). It uses the
sidebar parameters and seed, and asks for **Number of new points** directly in
the tab.

.. figure:: _static/gui/augment.png
   :alt: The Add points tab: six existing points loaded from a CSV file, 14 new MaxPro points, and the scatter-plot matrix with existing points as hollow blue squares and new points as red circles.
   :width: 100%

   Fourteen MaxPro points (red circles) added around six existing points (hollow blue squares) that cluster at low temperature and pressure.

Enter **Existing points** directly in the typed table editor (with integer,
select, and checkbox cells matching each parameter kind for mixed spaces) or
upload them with **Load points (CSV) or result (JSON)**. If an uploaded design
JSON uses a different space from the sidebar, the tab offers a button to load
that file's space into the sidebar (or you can click **Keep the current table**
to dismiss the upload). Choose a method (``gfp``, ``best-candidate``, or
``maxpro``), adjust its **Method options** if needed, and press **Add**.

Results show the combined points table (with a ``role`` column), color-coded
charts (existing points as hollow blue squares, new points as red circles, and
stacked histograms), the combined quality report, and downloads for **Download
result (JSON)**, **Download all points (CSV)**, and **Download new points
(CSV)**.

Constraints & Select
--------------------

The **Constraints & Select** tab chooses space-filling points from a candidate
set with :func:`~optiseed.api.select` (see :doc:`select`), and is also how the
GUI generates points inside a constrained region (see :doc:`constraints`).

.. figure:: _static/gui/select.png
   :alt: The Constraints & Select tab: 150 candidates generated inside the region temperature + 10 * pressure <= 100, 15 points selected by maximin, and the scatter-plot matrix with the selected points as red circles over the unselected candidates as small faint gray dots.
   :width: 100%

   Fifteen points selected by maximin from 150 candidates generated inside ``temperature + 10 * pressure <= 100`` (seed 42); unselected candidates appear as faint gray dots behind the selected points.

Choose a candidate source under **Candidates**:

- **Generate in the space** (default): generates a pool of feasible candidates
  in the sidebar space using the sidebar seed—from a scrambled Sobol' sequence
  when the space has any continuous dimension, or by sampling distinct
  combinations without replacement on finite discrete products. Adjust
  **Candidates per selected point** (default 10), or open **Search limit**
  to raise **Maximum points to test** if a small feasible region runs out of
  budget. On a finite discrete product with too few distinct feasible
  combinations, raising the limit does not help once the space is exhausted;
  lower **Candidates per selected point** (or **Number of points to select**)
  instead, or relax the constraints. The error message names the remedies
  that can work, for example when no combination satisfies the constraints.
- **Upload CSV or JSON**: upload candidates from a points CSV or saved design
  JSON. Every row is numbered from 0 in file order.

Optional **Constraints (optional)** filter either source using one condition
per line (click **Constraint syntax** for the full grammar in
:doc:`constraints`). Invalid expressions are highlighted immediately and
disable **Select** until fixed. You can also enter **Existing points
(optional)** in the typed table editor so new selections stay away from points
you already have.

When no constraints are set on a generated pool, the tab shows a note
suggesting the **Generate** tab—or the **Add points** tab if you have existing
points. Those tabs can place points anywhere in the space, and their
``maxpro`` method keeps improving the new points together rather than only
picking them greedily from a pool; existing points stay fixed (see
:doc:`methods/choosing`).

Set **Number of points to select**, pick a **Criterion** (``maximin`` or
``maxpro``), and press **Select**. Results show the selected points and their
0-based candidate indices, scatter plots with unselected candidates as faint
gray dots, the quality report, and CSV downloads for selected points, selected
indices, combined existing and selected points, and (when generated) the
candidate pool.

Built-in manual
---------------

Installed wheels bundle this HTML manual, and ``optiseed-gui`` serves it
locally so that links in the app open the relevant pages in a new browser tab:

- **Manual** at the top of the sidebar opens the manual home page;
- **About** *method* links open the documentation for the chosen method;
- **About selection** and **Constraint syntax** in the **Constraints & Select**
  tab open :doc:`select` and :doc:`constraints`.

The links open the manual in the page's language; the Python API reference
is available in English only, so it opens in English for both languages. In a
source checkout where the HTML manual has not been built yet, the sidebar shows
the Sphinx build command instead.

.. note::

   The built-in manual is served on ``127.0.0.1`` on the machine running
   ``optiseed-gui``. If you access the GUI remotely (for example with
   ``--server.address 0.0.0.0``), those local links will not resolve from the
   remote browser.

Entry point
-----------

.. autofunction:: optiseed.gui.main
