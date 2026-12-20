FAQ and troubleshooting
=======================

Why do I get an ``expected at most N points`` error?
----------------------------------------------------

Your space has only ``N`` distinct parameter combinations (or ``N`` unused
combinations left when adding points). Request at most ``N`` points, widen the
parameter ranges or level lists, or change a parameter to continuous if
applicable. See :doc:`parameter-types` for how the capacity limit works.

Why did constraint generation fail with too few feasible candidates?
--------------------------------------------------------------------

When generating points inside a constrained region, ``optiseed`` stops with
:class:`ValueError` if it reaches the search limit (``max_candidates``, default
``2**20`` per phase) before collecting enough feasible points.

Try one or more of the following:

- **Use linear inequalities and equalities where possible:** for text
  constraints, ``optiseed`` narrows the search range using linear inequalities
  and can switch to ``"hit-and-run"`` on supported spaces (see
  :ref:`sampling-method` and :ref:`linear-equalities`).
- **Check the sampling method:** if you chose ``"rejection"``
  (**Test random points (rejection)** in the GUI), switch back to ``"auto"``
  (**Automatic**) or try ``"hit-and-run"`` (**Walk inside the constraints
  (hit-and-run)**) on narrow linear regions; see :ref:`sampling-method` for
  supported spaces and equalities.
- **Raise the limit:** in Python, pass
  ``config=optiseed.FeasibleConfig(max_candidates=...)``; in the GUI
  **Constraints & Select** tab, open **Search limit** and increase **Maximum
  points to test**.
- **Lower the pool size:** ask for a smaller ``n_feasible`` in Python, or lower
  **Candidates per selected point** (or **Number of points to select**) in the
  GUI.
- **Relax the constraint** if the feasible region is too narrow or empty.

If no tested point satisfied the constraint and the error adds that the linear
constraint lines appear to have no solution inside the bounds, check those
lines first: they most likely contradict each other or the bounds. If the error
reports that a finite space of non-continuous parameters is exhausted, raising
``max_candidates`` will not help; lower the requested count or relax the
constraint instead. See :doc:`constraints`.

MaxPro is slow on a large design—how can I speed it up?
-------------------------------------------------------

``maxpro`` optimizes a design in two stages, and the second stage (continuous
refinement, enabled by default when there are continuous parameters) can take a
long time for large point counts. The GUI shows a warning before running when
the estimated time is more than a few seconds.

To speed it up:

- Turn off ``continuous`` (pass ``MaxProConfig(continuous=False)`` in Python,
  or uncheck ``continuous`` under **Method options** in the GUI), or lower
  ``max_iterations``.
- Reduce the number of points (or lower ``swap_iterations`` if there are no
  continuous parameters).
- If you mainly need speed and even coverage, switch to ``sobol``, ``lhs``, or
  ``gfp``.

See :doc:`methods/maxpro` and :doc:`methods/choosing`.

A paste into the GUI parameter table shifted the columns—why?
-------------------------------------------------------------

The **Parameters** table in the GUI sidebar expects five tab-separated columns in
this exact order—``name``, ``kind``, ``lower``, ``upper``, ``levels``—without a
header row, pasted starting at the first ``name`` cell.

Common reasons columns shift or values disappear:

- **Too few columns:** pasting three columns (``name``, ``lower``, ``upper``)
  puts ``lower`` into ``kind`` (where it is ignored) and ``upper`` into
  ``lower``.
- **Header row or wrong starting cell:** starting in the wrong column or
  including a header row shifts every value (the GUI shows a warning when a
  row's ``name`` looks like a number or ``name``).
- **Unsupported characters or kinds:** ``kind`` accepts only ``continuous``,
  ``continuous-log``, ``integer``, ``discrete``, ``categorical``, and
  ``boolean``, and ``lower`` / ``upper`` require ASCII digits and a standard
  ASCII minus sign (``-``). Pasted values that do not match the column are
  ignored.

For many parameters, you can also prepare a space JSON file and load it under
**Fill, load or save the table**. See :doc:`gui`.

How do I reproduce the exact same points later?
-----------------------------------------------

Reuse the recorded seed (``design.seed`` or ``pool.seed`` in Python) with the
same inputs in the same environment, or save a design JSON or points CSV file
when you need exact coordinates across versions and platforms. In the GUI, the
**Generate**, **Compare methods**, and **Add points** tabs show the seed as
**Seed used**, and **Constraints & Select** shows the pool seed in the line
that describes the pool; see :doc:`reproducibility`.

Why are Sobol' and LHS not offered for adding points?
-----------------------------------------------------

``sobol`` and ``lhs`` rely on global structure across the whole set of points,
which arbitrary existing points cannot preserve, so :func:`~optiseed.api.augment`
and the GUI **Add points** tab offer ``maxpro``, ``gfp``, and
``best-candidate`` instead; see :doc:`augment`.

Why do the built-in manual links not open when I access the GUI remotely?
-------------------------------------------------------------------------

``optiseed-gui`` serves the bundled HTML manual only on ``127.0.0.1`` of the
machine running the app. When you connect from a remote browser (for example
after starting the GUI with ``--server.address 0.0.0.0``), links such as
**Manual** point to ``127.0.0.1`` and cannot be reached from the remote
machine.

Run ``optiseed-gui`` locally if you want the built-in manual links to work, or
open the HTML manual separately. See :doc:`gui`.
