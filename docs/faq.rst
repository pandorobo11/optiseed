FAQ and troubleshooting
=======================

Why do I get an ``expected at most N points`` error?
----------------------------------------------------

When every parameter in your search space is non-continuous (integer, discrete,
categorical, or boolean), the space only contains a finite number of distinct
combinations—the product of the number of levels across all parameters.

In a mixed space, ``optiseed`` always returns distinct new points and never
repeats existing points when adding points. Asking for more points than the
space can hold—or more new points than remain unused—raises :class:`ValueError`
with a message such as ``expected at most 6 points, got 7``.

Request fewer points, or widen the parameter ranges or level lists. See
:doc:`parameter-types` for details.

Why did constraint generation fail with too few feasible candidates?
--------------------------------------------------------------------

When generating points inside a constrained region, ``optiseed`` tests
candidates up to a limit (``max_candidates``, default ``2**20``) until it
collects the requested candidate pool. When the ``"auto"`` sampling method
switches to ``"hit-and-run"``, each of the two methods has this limit, so up to
twice as many points may be tested (for a linear equality involving a
continuous parameter, ``"auto"`` goes straight to ``"hit-and-run"`` and only
one limit applies). If only a small part of the search space
satisfies your constraints, it can reach that limit before collecting enough
points.

Try one or more of the following:

- **Use linear inequalities and equalities where possible:** for text
  constraints, ``optiseed`` automatically narrows the search range of
  continuous parameters using linear inequality lines. When every parameter is
  linear-scale continuous (``continuous`` in the GUI, not ``continuous-log``),
  the default ``"auto"`` sampling method switches to ``"hit-and-run"`` if
  testing random points runs out of budget, and goes straight to
  ``"hit-and-run"`` for a linear equality between numeric parameters (such as
  ``a + b + c == 1`` on its own line).
- **Check the sampling method:** if you chose ``"rejection"``
  (**Test random points (rejection)** in the GUI), switch back to ``"auto"``
  (**Automatic**) or try ``"hit-and-run"`` (**Walk inside the constraints
  (hit-and-run)**) when every parameter is linear-scale continuous and the
  region is narrow. A linear equality involving a continuous parameter cannot
  use ``"rejection"`` and always requires ``"auto"`` or ``"hit-and-run"`` in an
  all-``continuous`` (linear-scale) space.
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

Every randomized call records the seed used: ``design.seed`` or ``pool.seed``
in Python. In the GUI, the **Generate**, **Compare methods**, and **Add points**
tabs show it as **Seed used**, and the **Constraints & Select** tab shows the
seed of a generated candidate pool in the line that describes the pool.

Pass that same seed back with the same search space, number of points, method,
and settings (plus the same existing points when adding points, or the same
constraint when generating a candidate pool) to regenerate the same points in the same ``optiseed``, NumPy, and
SciPy environment. Because floating-point results can differ slightly across
library versions or operating systems, save a design JSON or points CSV file
when you need exact coordinates later.

Note that :func:`~optiseed.api.select` is completely deterministic and does not
use a seed. See :doc:`reproducibility`.

Why are Sobol' and LHS not offered for adding points?
-----------------------------------------------------

``sobol`` and ``lhs`` get their quality from global structure across the entire
set of points: a Sobol' sequence balances the sequence from the start, and a
Latin hypercube places one point in each of ``n`` equal intervals per
dimension. Arbitrary existing points do not follow that structure, so
:func:`~optiseed.api.augment` and the GUI **Add points** tab offer ``gfp``,
``best-candidate``, and ``maxpro`` instead.

If your existing points came from ``optiseed`` using ``sobol``, you do not need
:func:`~optiseed.api.augment`: call :func:`~optiseed.api.sample` again with the
larger total number of points and the exact same search space, settings, and
seed. The leading points stay unchanged. See :doc:`augment` and
:doc:`methods/sobol`.

Why do the built-in manual links not open when I access the GUI remotely?
-------------------------------------------------------------------------

``optiseed-gui`` serves the bundled HTML manual only on ``127.0.0.1`` of the
machine running the app. When you connect from a remote browser (for example
after starting the GUI with ``--server.address 0.0.0.0``), links such as
**Manual** point to ``127.0.0.1`` and cannot be reached from the remote
machine.

Run ``optiseed-gui`` locally if you want the built-in manual links to work, or
open the HTML manual separately. See :doc:`gui`.

Which method should I pick?
---------------------------

- **Not sure yet, or want fast, uniform points:** start with ``sobol``
  (especially when the number of points is a power of two) or ``lhs`` (for any
  point count, or when you want balanced counts across discrete or categorical
  levels).
- **Several parameters where only a few may matter:** use ``maxpro`` to keep
  points spread out across every combination of parameters.
- **Maximum spacing between points, or adding points to existing results:** use
  ``gfp`` or ``best-candidate`` (or ``maxpro``).
- **Constraints or a fixed candidate list:** use :doc:`select` and
  :doc:`constraints`.

See :doc:`methods/choosing` for a decision flowchart and side-by-side
comparison, or compare methods on your own search space in the GUI's **Compare
methods** tab (:doc:`gui`).
