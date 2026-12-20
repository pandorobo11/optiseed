GUI
===

The optional GUI is a browser-based Streamlit app. Its four tabs follow the
workflows explained in the earlier pages—generating points and comparing methods
(:doc:`methods/choosing`), adding points (:doc:`augment`), and selecting
candidates or handling constraints (:doc:`select`, :doc:`constraints`). Install
the ``gui`` extra (see :doc:`getting-started`) and launch it from a terminal:

.. code-block:: console

   optiseed-gui

Any extra flags are forwarded to ``streamlit run``, for example
``optiseed-gui --server.port 8502``. Run ``optiseed-gui --help`` to list the
options. The Python library works without the ``gui`` extra installed.

The interface is available in English and Japanese. You can switch languages at
any time with **Language / 言語** at the top of the sidebar; your inputs and
results are kept, and the page opens on the **Generate** tab. The choice is
added to the URL as ``?lang=en`` or ``?lang=ja``, so reloading the page keeps
it, and the browser's Back and Forward buttons return to the previous language.
To choose a language at launch, pass ``--lang``:

.. code-block:: console

   optiseed-gui --lang ja

or set the ``OPTISEED_GUI_LANGUAGE`` environment variable to ``en`` or ``ja``.
Otherwise the page follows your browser's language (Japanese for a Japanese
browser, English for any other).

Method names, quality metric names, parameter names, the **Parameters** table
column headers (``name``, ``kind``, ``lower``, ``upper``, ``levels``) and kind
values (``continuous``, ``continuous-log``, ``integer``, ``discrete``,
``categorical``, ``boolean``), the ``index`` and ``role`` columns, downloaded
files, and library error messages always stay in English.

Screen layout
-------------

The **Shared settings** sidebar on the left holds the inputs shared across
tabs:

- **Number of points**: a positive integer used by **Generate** and **Compare
  methods** (**Add points** and **Constraints & Select** have their own
  point-count inputs).
- **Parameters**: the table where you define your search space (one row per
  parameter).
- **Seed**: an integer from ``0`` to ``2**63 - 1``, or leave blank to pick a
  fresh seed automatically.

The main area has four tabs—pick the one that matches your task:

- **Generate**: create one set of space-filling points.
- **Compare methods**: run several methods side by side on the same search
  space and compare their quality metrics and plots.
- **Add points**: place new points in the open gaps around points you already
  have.
- **Constraints & Select**: generate points inside a constrained region or pick
  well-spaced points from an uploaded candidate list.

Nothing runs until you press a tab's action button.

.. figure:: _static/gui/generate.png
   :alt: The optiseed GUI: the sidebar with the number of points, a Parameters table with the dimensions temperature, pressure, and time, and the seed; the Generate tab with 30 MaxPro points, the points table, and the scatter-plot matrix.
   :width: 100%

   The **Generate** tab after generating 30 MaxPro points with seed 42 in a three-dimensional space entered in the sidebar **Parameters** table.

Entering parameters
-------------------

Define your search space in the sidebar **Parameters** table with one row per
parameter and five columns: ``name``, ``kind``, ``lower``, ``upper``, and
``levels``. You can add or delete rows directly in the editor; blank rows are
ignored.

Each row has one of six parameter kinds (``kind`` defaults to ``continuous``;
see :doc:`parameter-types`):

- ``continuous``, ``continuous-log``, and ``integer`` use ``lower`` and
  ``upper`` (``lower > 0`` for ``continuous-log``; whole numbers for
  ``integer``). Use ``continuous-log`` for positive values whose range spans
  several orders of magnitude.
- ``discrete`` and ``categorical`` use ``levels``, entered as comma-separated
  values, for example ``0, 1, 3`` for ``discrete`` or ``low, high`` for
  ``categorical``.
- ``boolean`` needs only a name (its values are ``False`` and ``True``).

Changing a row's ``kind`` automatically clears cells that the new kind does not
use.

**Names:** enter unique names on every row, or leave all names blank to use
``x0``, ``x1``, ....

**Fill, load or save the table:** expand **Fill, load or save the table** below
the editor to:

- populate a chosen number of continuous dimensions with the same **Lower** and
  **Upper** bounds using **Fill table**;
- load a continuous or mixed space from a space JSON
  (:func:`~optiseed.api.load_space`) or a saved design JSON
  (:func:`~optiseed.api.save_design`) using **Load space or result (JSON)**;
- save the current table as ``space.json`` (:func:`~optiseed.api.save_space`)
  using **Download space (JSON)**, which you can reload here or in Python with
  :func:`~optiseed.api.load_space`.

**Pasting from a spreadsheet:** to enter many parameters at once, copy
tab-separated rows with all five columns (``name``, ``kind``, ``lower``,
``upper``, ``levels``) and no header row, then paste starting at the first
``name`` cell (rows are added as needed). In the example below, ``⇥`` marks a
tab::

   width⇥continuous⇥-5⇥5⇥
   depth⇥integer⇥1⇥5⇥
   solver⇥categorical⇥⇥⇥a, b

If pasted values shift columns or disappear, see :ref:`gui-details-and-rules`
below and :doc:`faq`.

**Validation:** while the table does not yet define a valid search space, a
caption below it explains why (``The table is not a valid space yet: ...``),
**Download space (JSON)** is disabled, and the tabs prompt you to fix the
parameters in the sidebar first. One exception: on **Generate**, points
generated from a table of only linear ``continuous`` parameters stay visible
while you edit it (see :ref:`gui-details-and-rules`).

Generate
--------

Use **Generate** to create a single design with :func:`~optiseed.api.sample`.
It produces the exact same points as the Python API for the same inputs.

**Steps:**

1. Set **Number of points**, **Parameters**, and an optional **Seed** in the
   sidebar.
2. Pick a **Method** (see :doc:`methods/index` and :doc:`methods/choosing`) and
   optionally expand **Method options** to adjust its settings. Hover each
   option's ``?`` icon for a short description. For ``maxpro``, leave **Auto**
   checked next to ``swap_iterations`` to scale automatically with the problem
   size, or uncheck it to enter a custom value.

   When a large ``maxpro`` run is estimated to take more than a few seconds, a
   warning appears above **Generate** with speed-up tips (see :doc:`faq`).
   **Compare methods** and **Add points** show the same warning when
   applicable.
3. Press **Generate**.

**What you see in the results:**

- **Seed used** (reuse it to reproduce the exact same points later; see
  :doc:`reproducibility`), the active **Method options**, and a table of
  generated points (showing category labels and ``True`` / ``False`` for mixed
  spaces).
- **Distribution**: a scatter-plot matrix (pairwise scatter plots below the
  diagonal, and per-dimension histograms—or bar charts per level for
  categorical and boolean parameters—on the diagonal) that you can switch
  between **Original** and **0–1 normalized** coordinates, plus a histogram of
  nearest-neighbor distances (shown for two or more points). In **Original**
  coordinates, ``continuous-log`` parameters use log axes and histograms with
  equal-width bins in the log-normalized coordinate. When there are
  more than six dimensions, pick up to six in **Dimensions**. For very large
  point sets, scatter plots show a representative subset for responsiveness,
  while histograms, any interval coverage table, and quality metrics always use
  all points.
- **Quality**: the quality report (:func:`~optiseed.api.evaluate`). With a
  single point, ``min_distance``, ``projection_2d_min_distance``, and
  ``maxpro_criterion`` are undefined, and with a single dimension
  ``projection_2d_min_distance`` is undefined. In a mixed space, undefined
  metrics (always including ``centered_discrepancy``) appear as **not
  applicable** with the reason; in a space of only continuous parameters they
  appear as ``None``. Spaces with categorical or boolean parameters also list
  ``numeric_min_distance`` (hidden when there are no categorical or boolean
  parameters, and marked **not applicable** when there are no numeric parameters
  or fewer than two points).

**Downloads:** **Download result (JSON)** (design JSON,
:func:`~optiseed.api.save_design`) and **Download points (CSV)**
(:func:`~optiseed.api.save_points`).

Compare methods
---------------

Use **Compare methods** to run several methods side by side on the same search
space, point count, and seed so you can compare their quality metrics and
distributions.

.. figure:: _static/gui/compare.png
   :alt: The Compare methods tab: the Repeats input, the Focus selection, a table of quality metrics for sobol, lhs, gfp, best-candidate, and maxpro with their average rank, Pareto marks, and the best values starred, and one scatter plot per method with temperature on the x-axis and pressure on the y-axis.
   :width: 100%

   Five methods compared with 30 points and seed 42: the metric table stars the best value per metric, summarizes Pareto optimality and average rank, and displays side-by-side scatter plots on shared scales.

**Steps:**

1. Select which **Methods** to run.
2. Optionally expand **Method options:** *method* to tune any method
   independently of the **Generate** tab.
3. Choose **Repeats** (``1`` to ``10``) to average metrics across multiple
   seeds derived from the sidebar seed. When **Seed** is blank, one fresh seed
   is drawn and shared across all methods.
4. Press **Compare**.

**What you see in the results:**

- **Seed used** (and the list of derived seeds when **Repeats** is greater than
  1).
- **Focus** and the metrics table: choose **All metrics**, **Coverage**,
  **Projection**, or **Uniformity** to rank methods for your goal. Arrows show
  whether lower (``↓``) or higher (``↑``) is better, ``★`` marks the best value
  per metric and best average rank, and ``✓`` marks **Pareto-optimal** methods
  (no other compared method is at least as good on every chosen metric and
  better on at least one). With multiple repeats, cells show
  ``mean ± standard deviation``. For spaces with categorical or boolean
  parameters, the table also includes ``numeric_min_distance`` (counted under
  **All metrics** and **Coverage**; hidden when there are no categorical or
  boolean parameters). Inapplicable metrics are excluded from
  rankings and Pareto checks, and timing is shown for reference only.
- **Distribution**: side-by-side scatter plots on shared axes (or histograms
  when ``x`` and ``y`` are the same dimension or the space is 1-D). With
  multiple repeats, plots show repeat 1. Changing **Focus** or plot controls
  updates the view immediately without rerunning.

**Downloads:** **Metrics (CSV)** (one row per method and repeat), **Summary
(CSV)** (means, standard deviations, and rankings), **All (ZIP)** (both CSVs
plus each method's repeat-1 result JSON and points CSV), and individual
repeat-1 *method* **result (JSON)** and *method* **points (CSV)** buttons.

Add points
----------

Use **Add points** to place new space-filling points around points you already
have with :func:`~optiseed.api.augment` (see :doc:`augment`), keeping your
existing points unchanged. It uses the sidebar **Parameters** and **Seed**, and
asks for **Number of new points** directly in the tab.

.. figure:: _static/gui/augment.png
   :alt: The Add points tab: six existing points loaded from a CSV file, 14 new MaxPro points, and the scatter-plot matrix with existing points as hollow blue squares and new points as red circles.
   :width: 100%

   Fourteen MaxPro points (red circles) added around six existing points (hollow blue squares) that cluster at low temperature and pressure.

**Steps:**

1. Enter **Existing points** directly in the table editor (columns match each
   parameter kind—integer, dropdown, or checkbox—for mixed spaces) or upload
   them with **Load points (CSV) or result (JSON)**. If an uploaded design JSON
   uses a different space from the sidebar, the tab offers a button to load
   that file's space into the sidebar, or you can click **Keep the current
   table** to dismiss the upload.
2. Set **Number of new points**.
3. Pick a **Method** (``maxpro`` by default, ``gfp``, or ``best-candidate``; see
   :doc:`faq` for why ``sobol`` and ``lhs`` are not offered) and adjust
   **Method options** if needed.
4. Press **Add**.

**What you see in the results:**

- **Seed used** and the combined points table with a ``role`` column
  distinguishing existing and new points.
- **Distribution**: color-coded charts with existing points as hollow blue
  squares, new points as red circles, and stacked histograms.
- **Quality**: the quality report for the existing and new points together.

**Downloads:** **Download result (JSON)**, **Download all points (CSV)**, and
**Download new points (CSV)**.

Constraints & Select
--------------------

Use **Constraints & Select** to pick space-filling points from a candidate set
with :func:`~optiseed.api.select` (see :doc:`select`), or to generate points
inside a constrained region (see :doc:`constraints`). It uses the sidebar
**Parameters** (and **Seed** when generating candidates), with its own
point-count input.

.. figure:: _static/gui/select.png
   :alt: The Constraints & Select tab: 150 candidates generated inside the region temperature + 10 * pressure <= 100, 15 points selected by MaxPro, and the scatter-plot matrix with the selected points as red circles over the unselected candidates as small faint gray dots.
   :width: 100%

   Fifteen points selected by MaxPro from 150 candidates generated inside ``temperature + 10 * pressure <= 100`` (seed 42); unselected candidates appear as faint gray dots behind the selected points.

**Steps:**

1. Choose a candidate source under **Candidates**:

   - **Generate in the space** (default): generates a pool of feasible
     candidates in the sidebar space using the sidebar seed. Adjust
     **Candidates per selected point** (default ``10``), or open **Search
     limit** to raise **Maximum points to test** or choose the **Sampling
     method** (**Automatic** by default, **Test random points (rejection)**, or
     **Walk inside the constraints (hit-and-run)**; used only when constraints
     are entered). **Walk inside the constraints (hit-and-run)** and the
     **Automatic** fallback require every parameter to be ``continuous`` (linear
     scale): ``continuous-log`` and other kinds are not supported, and
     **Automatic** then only tests random points. A linear equality that
     involves a ``continuous`` or ``continuous-log`` parameter always needs
     **Walk inside the constraints (hit-and-run)**, so every parameter must be
     ``continuous``: **Automatic** then uses it from the start (with a single
     **Maximum points to test** limit), and **Test random points (rejection)**
     gives an error. Otherwise, with **Automatic**, each method may test up to
     **Maximum points to test** candidates (see :doc:`constraints` and
     :doc:`faq`).
   - **Upload CSV or JSON**: upload candidates with **Load candidates (CSV) or
     result (JSON)** from a points CSV or saved design JSON. Rows are numbered
     from ``0`` in file order.

2. Optionally enter **Constraints (optional)**, one condition per line (all
   must hold; click **Constraint syntax** for the full grammar in
   :doc:`constraints`, or hover ``?`` for a summary). A linear equality between
   numeric parameters (such as ``a + b + c == 1``) needs its own line and is
   met within a tiny tolerance. Invalid expressions show an error immediately
   and disable **Select** until fixed. When **Generate in the space** has no
   constraints, the tab displays a note suggesting **Generate** (or **Add
   points** if you have existing points), since those tabs can place points
   anywhere in the space and optimize new points together with ``maxpro``
   rather than picking from a fixed pool (see :doc:`methods/choosing`).
3. Optionally enter or upload **Existing points** (optional) so new selections
   stay away from points you already have.
4. Set **Number of points to select**, pick a **Criterion** (``maxpro`` by
   default, or ``maximin`` for even spacing), and press **Select**.

**What you see in the results:**

- A summary line (including the pool seed when candidates were generated, and
  when constraints were given, the sampling method(s) that produced the pool
  and the feasible fraction among all tested candidates; see :doc:`constraints`)
  and the table of selected points in selection order with each point's 0-based
  ``index``.
- **Distribution**: scatter plots with selected points as red circles (and
  existing points as hollow blue squares, if any) over unselected candidates as
  faint gray dots, plus nearest-neighbor distances when there are at least two
  existing and selected points in total.
- **Quality**: the quality report (including existing points when provided).
  When candidates were generated with constraints, quality is measured inside
  the region that satisfies the constraints, with captions showing the estimated
  share of the space that satisfies them and whether any evaluated points do not
  satisfy them. If that region fills too little of the search space for the
  usual covering-radius check—as is always the case with a linear equality
  between ``continuous`` parameters—a caption says so, the share of the space
  is not available, and the covering radius is measured over the generated
  candidates instead. When candidates were uploaded, quality is measured over
  the
  uploaded candidates (after any constraint filter), giving an exact covering
  radius over them. In both cases ``centered_discrepancy`` is marked **not
  applicable** because it compares the points with the whole search space.

**Downloads:** **Download selected points (CSV)**, **Download selected indices
(CSV)**, **Download existing and selected points (CSV)** (when existing points
are given), and **Download candidate pool (CSV)** (when candidates were
generated).

Built-in manual
---------------

Installed wheels bundle this HTML manual, and ``optiseed-gui`` serves it
locally so that links in the app open the relevant pages in a new browser tab:

- **Manual** at the top of the sidebar opens the manual home page;
- **About** *method* links open the documentation for the chosen method;
- **About selection** and **Constraint syntax** in the **Constraints & Select**
  tab open :doc:`select` and :doc:`constraints`.

The links open the manual in the page's language; the Python API reference is
available in English only, so it opens in English for both languages. In a
source checkout where the HTML manual has not been built yet, the sidebar shows
the Sphinx build command instead.

.. note::

   The built-in manual is served on ``127.0.0.1`` on the machine running
   ``optiseed-gui``. If you access the GUI remotely (for example with
   ``--server.address 0.0.0.0``), those local links will not resolve from the
   remote browser (see :doc:`faq`).

.. _gui-details-and-rules:

Details and rules
-----------------

This section collects the exact input rules for the **Parameters** table and
result display. You only need it if an input is rejected or behaves
unexpectedly.

Levels and quoting
~~~~~~~~~~~~~~~~~~

In the ``levels`` column:

- ``discrete`` values must be finite, strictly increasing ASCII decimal numbers
  (such as ``0, 1, 3`` or ``-1.5, 1e3``; ``nan``, ``inf``, full-width digits,
  and the Unicode minus sign ``−`` are rejected).
- ``categorical`` values are always text labels (for example ``low, high``;
  ``1`` is the label ``"1"``).
- Unquoted fields have surrounding whitespace stripped and must not contain
  ``"``. Put double quotes around any label that contains a comma, ``"``, a
  line break, or leading/trailing spaces, and double each ``"`` inside it (for
  example ``"a, b", c`` or ``"12"" pipe"``).
- Empty fields (such as ``a,,b``, a leading or trailing comma, or ``""``),
  unclosed quotes, and extra text after a closing quote (such as ``"a"b``) are
  errors.
- Spaces loaded from files display levels in this format, and copied ``levels``
  cells can be pasted back unchanged—except that the clipboard turns line
  breaks inside quoted labels into spaces.

ASCII numbers
~~~~~~~~~~~~~

Numeric cells in ``lower``, ``upper``, and ``discrete`` ``levels`` require
ASCII digits and a standard ASCII minus sign (``-``), such as ``-1.5`` or
``1e3``. Full-width digits and the Unicode minus sign (``−``) are not accepted:
in ``lower`` and ``upper``, the table editor ignores non-ASCII pasted values;
in ``levels``, they are rejected as invalid numbers. For ``integer``
parameters, ``lower`` and ``upper`` must be whole numbers; ``lower < upper``
must hold for ``continuous``, ``continuous-log``, and ``integer``, with
``lower > 0`` for ``continuous-log``. **Seed**
also requires ASCII decimal digits from ``0`` to ``2**63 - 1`` (or blank).

JSON arrays are not accepted
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``levels`` does not accept JSON arrays. A cell whose trimmed text starts with
``[`` and ends with ``]`` is rejected whenever it has more than one field or
fails to parse (for example ``[0, 1]``, ``["a", "b"]``, or ``["a"]``). Brackets
are otherwise ordinary characters in categorical labels: a single unquoted
label such as ``[a]`` is not rejected as a JSON array, and to keep brackets in
a multi-label list, quote the first label (for example ``"[low", high]``).

Parameter names and categorical labels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Parameter names and categorical labels must be unique, non-empty UTF-8 strings
(in the GUI table, whitespace-only names count as blank). Because they are
written to CSV files, ``optiseed`` rejects any name or label that a spreadsheet
could read as a formula:

- it must not start with a tab or a carriage return; and
- neither the whole string nor any part after a ``;``, a tab, or a line break
  may start with ``=``, ``+``, ``-``, or ``@`` (after optional whitespace and
  double quotes).

Misaligned pastes
~~~~~~~~~~~~~~~~~

Only the six parameter kinds are accepted in ``kind``, and only ASCII numbers
in ``lower`` and ``upper``. Pasted values that do not fit their column are
silently ignored by the table editor.

If any row's ``name`` is a plain ASCII number (such as ``0`` or ``-1.5``) or
``name`` (in any case), a warning appears below the table listing the affected
row numbers so you can spot a paste that started in the wrong column, had too
few columns, or included a header row.

**Three-column paste pitfall:** pasting three columns (``name``, ``lower``,
``upper``) shifts ``lower`` into ``kind`` (where it is ignored) and ``upper``
into ``lower``. Because ``name`` still looks valid, this warning does not
trigger. Always paste all five columns (``name``, ``kind``, ``lower``,
``upper``, ``levels``) without a header row, starting at the first ``name``
cell (see also :doc:`faq`).

When results are hidden after inputs change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- On **Compare methods**, **Add points**, and **Constraints & Select**,
  changing any input that affects the calculation (such as parameters, point
  count, method, method options, seed, existing points, candidates, or
  constraints) hides the previous results until you press the tab's button
  again (or restore the previous inputs). Changing display-only controls such
  as **Focus**, **Coordinates**, or **Dimensions** updates the view
  immediately.
- On **Generate**, points generated from a table of only linear ``continuous``
  parameters stay visible, with their downloads, while you edit the continuous
  bounds, even while the table is temporarily invalid. They still belong to the
  bounds they were generated with, so press **Generate** again to use the edited
  table. Editing a mixed space or a space with a ``continuous-log`` parameter
  (including changing a parameter's kind—such as switching between
  ``continuous`` and ``continuous-log``—or level order), or adding any kind
  other than ``continuous``, hides the previous result; restoring the previous
  table shows it again without pressing **Generate**.
- Pressing any tab's action button when inputs are invalid or execution fails
  clears the previous result and shows the error message instead.

Entry point
-----------

.. autofunction:: optiseed.gui.main
