Parameter types
===============

Alongside continuous ranges, ``optiseed`` supports integer, discrete numeric,
categorical, and boolean parameters. A search space with at least one parameter
that is not continuous is called a **mixed space**. Every
workflow—:func:`~optiseed.api.sample`, :func:`~optiseed.api.augment`,
:func:`~optiseed.api.select`, :func:`~optiseed.api.evaluate`, constraints, file
I/O, and the GUI—works with mixed spaces through the same
:class:`~optiseed.api.Space` object.

The five parameter kinds
------------------------

For non-continuous parameters, the values a parameter can take are called its
**levels**. Choose one parameter class per dimension:

.. list-table::
   :header-rows: 1
   :widths: 20 42 38

   * - Class
     - What it is for
     - Example
   * - :class:`~optiseed.api.Continuous`
     - Any real number between ``lower`` and ``upper`` (linear by default, or
       ``scale="log"`` for a log scale)
     - ``Continuous("rate", 0.0, 1.0)``
   * - :class:`~optiseed.api.Integer`
     - Whole numbers from ``lower`` to ``upper`` (inclusive)
     - ``Integer("depth", 1, 5)``
   * - :class:`~optiseed.api.Discrete`
     - A fixed list of increasing numbers (at least two levels)
     - ``Discrete("step", (0.1, 0.2, 1.0))``
   * - :class:`~optiseed.api.Categorical`
     - Named text choices with no numeric order (at least two levels)
     - ``Categorical("solver", ("a", "b", "c"))``
   * - :class:`~optiseed.api.Boolean`
     - ``False`` or ``True``
     - ``Boolean("flag")``

Build a mixed space with :meth:`Space.from_parameters
<optiseed.api.Space.from_parameters>`:

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space.from_parameters((
   ...     optiseed.Continuous("rate", 0.0, 1.0),
   ...     optiseed.Integer("depth", 1, 5),
   ...     optiseed.Discrete("step", (0.1, 0.2, 1.0)),
   ...     optiseed.Categorical("solver", ("a", "b", "c")),
   ...     optiseed.Boolean("flag"),
   ... ))
   >>> space.n_dim, space.names
   (5, ('rate', 'depth', 'step', 'solver', 'flag'))
   >>> [type(p).__name__ for p in space.parameters]
   ['Continuous', 'Integer', 'Discrete', 'Categorical', 'Boolean']

Calling ``Space(bounds, names)`` is shorthand for
:meth:`~optiseed.api.Space.from_parameters` with one linear
:class:`~optiseed.api.Continuous` parameter per dimension (and default names
``("x0", "x1", ...)`` when ``names`` is omitted); use
:meth:`~optiseed.api.Space.from_parameters` whenever a parameter uses a log
scale. Both constructors store the ordered tuple on ``space.parameters``, and
two spaces compare equal only when their parameters—including kinds, scales, and
level order—match.

:class:`~optiseed.api.Continuous`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default (``scale="linear"``), points are spread evenly between ``lower`` and
``upper``. For positive values whose range spans several orders of magnitude,
pass ``scale="log"`` (``lower > 0`` is required; only
:class:`~optiseed.api.Continuous` supports a log scale, not
:class:`~optiseed.api.Integer` or :class:`~optiseed.api.Discrete`). For
example, over a Reynolds number from ``1e4`` to ``1e8``, a linear scale puts
almost every point in the top decade (``1e7`` to ``1e8``), while
``scale="log"`` gives each power of ten about the same share of points:

.. doctest::

   >>> import numpy as np
   >>> import optiseed
   >>> log_space = optiseed.Space.from_parameters((optiseed.Continuous("Re", 1e4, 1e8, scale="log"),))
   >>> log_pts = optiseed.sample(8, log_space, "lhs", seed=0).points[:, 0]
   >>> np.histogram(np.log10(log_pts), bins=[4, 5, 6, 7, 8])[0].tolist()
   [2, 2, 2, 2]

The log scale affects how points are spaced and how distances are measured;
returned points, constraints, CSV files, and typed records stay in original
values.

:class:`~optiseed.api.Integer`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Accepts whole numbers from ``lower`` to ``upper`` inclusive (``lower < upper``,
at least two levels). Integer parameters are ordered numeric values—so ``2`` is
closer to ``3`` than to ``5``—and appear as plain integers in typed records and
saved files.

:class:`~optiseed.api.Discrete`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Accepts a fixed tuple of strictly increasing finite numbers (at least two
levels), useful for uneven grids such as step sizes or standard part sizes.
Discrete parameters are ordered numeric values whose distances reflect the real
gaps between levels.

:class:`~optiseed.api.Categorical`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Accepts at least two distinct, non-empty text labels with no numeric order:
every pair of different labels counts as the same mismatch regardless of how
they are ordered. Declaration order affects, for example, the numeric codes in
``design.points`` and the axis order in GUI charts. Labels that a spreadsheet
could read as a formula (for example starting with ``=``, ``+``, ``-``, or
``@``) are rejected.

:class:`~optiseed.api.Boolean`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Has two unordered levels, ``False`` and ``True``. It behaves like a two-level
categorical parameter, using Python ``bool`` values in typed records and
lowercase ``true`` / ``false`` in saved files.

Points array and typed records
------------------------------

In a generated design, ``design.points`` (and ``selection.points``) is always a
read-only ``float64`` NumPy array of shape ``(n_samples, n_dim)``:

- **Continuous, integer, and discrete** parameters hold their real numeric
  values.
- **Categorical** parameters hold the 0-based index of the label in declaration
  order (``0.0``, ``1.0``, ...).
- **Boolean** parameters hold ``0.0`` for ``False`` and ``1.0`` for ``True``.

To work with Python ``float``, ``int``, ``str``, and ``bool`` values instead of
numeric codes, use :meth:`~optiseed.api.Design.to_records`,
:meth:`~optiseed.api.Selection.to_records`, or
:meth:`~optiseed.api.Space.to_records`. Convert dictionaries back into a
``float64`` array with :meth:`~optiseed.api.Space.from_records`:

.. doctest::

   >>> row = {"rate": 0.25, "depth": 3, "step": 0.2, "solver": "b", "flag": True}
   >>> points = space.from_records([row])
   >>> points.tolist()
   [[0.25, 3.0, 0.2, 1.0, 1.0]]
   >>> space.to_records(points) == [row]
   True

:meth:`~optiseed.api.Space.from_records` checks every key and value strictly
and never rounds a value to a nearby level:

- Keys must match ``space.names`` exactly (in any order).
- :class:`~optiseed.api.Integer` values must be Python ``int`` (not ``bool``)
  within ``[lower, upper]``, and :class:`~optiseed.api.Discrete` values must
  be a Python ``int`` or ``float`` (not ``bool``) that matches one of
  ``levels`` exactly.
- :class:`~optiseed.api.Categorical` values must be an exact label ``str`` in
  ``levels``, and :class:`~optiseed.api.Boolean` values must be Python ``bool``.
- :class:`~optiseed.api.Continuous` accepts any finite ``int`` or ``float``
  (not ``bool``) within ``[lower, upper]``.

Functions that take raw numeric arrays—such as :func:`~optiseed.api.augment`,
:func:`~optiseed.api.select`, and :func:`~optiseed.api.evaluate_points`—also
check bounds and valid levels and raise :class:`ValueError` on invalid values.

Capacity limit and unique rows
------------------------------

In a mixed space, :func:`~optiseed.api.sample` and :func:`~optiseed.api.augment`
always return distinct new rows (and in ``augment``, new rows never repeat
existing rows).

When every parameter is non-continuous, the space holds a finite number of
distinct combinations: the product of the level counts across all parameters.
Asking for more points than the space can hold—or more new points than remain
unused when adding points—raises :class:`ValueError`:

.. doctest::

   >>> finite = optiseed.Space.from_parameters((
   ...     optiseed.Categorical("solver", ("a", "b", "c")),
   ...     optiseed.Boolean("flag"),
   ... ))
   >>> optiseed.sample(6, finite, "lhs", seed=0).n_samples
   6
   >>> optiseed.sample(7, finite, "lhs", seed=0)
   Traceback (most recent call last):
   ...
   ValueError: expected at most 6 points, got 7. The space has 3 × 2 = 6 distinct combinations.

Saving and loading
------------------

:func:`~optiseed.api.save_design`, :func:`~optiseed.api.save_points`, and
:func:`~optiseed.api.save_space` work for mixed spaces just like they do for
continuous ones. Saved CSV and design JSON files store human-readable integers,
category labels, and ``true`` / ``false`` values instead of numeric codes, and
reload back to the same arrays and spaces. See :doc:`reproducibility` for file
format details and compatibility.

.. doctest::

   >>> import pathlib, tempfile
   >>> design = optiseed.sample(4, finite, "lhs", seed=0)
   >>> with tempfile.TemporaryDirectory() as directory:
   ...     folder = pathlib.Path(directory)
   ...     optiseed.save_design(design, folder / "design.json")
   ...     optiseed.save_points(design.points, folder / "points.csv", space=finite)
   ...     restored = optiseed.load_design(folder / "design.json")
   ...     loaded = optiseed.load_points(folder / "points.csv", space=finite)
   ...     csv_lines = (folder / "points.csv").read_text().splitlines()
   >>> restored == design, bool((loaded == design.points).all())
   (True, True)
   >>> csv_lines[0]
   'solver,flag'

See :doc:`methods/choosing`, :doc:`methods/metrics`, :doc:`constraints`,
:doc:`reproducibility`, and :doc:`gui` for how mixed spaces behave across each
workflow.
