Parameter types
===============

Alongside continuous intervals, ``optiseed`` supports integer, discrete numeric,
categorical, and boolean parameters. Every workflow—:func:`~optiseed.api.sample`,
:func:`~optiseed.api.augment`, :func:`~optiseed.api.select`,
:func:`~optiseed.api.evaluate`, constraints, file I/O, and the GUI—handles
mixed spaces through the same :class:`~optiseed.api.Space` object.

The five parameter kinds
------------------------

Build a mixed space with :meth:`Space.from_parameters
<optiseed.api.Space.from_parameters>` using one parameter object per dimension:

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Class
     - Definition & validation
     - Representation in ``Design.points``
     - Typed record / CSV value
   * - :class:`~optiseed.api.Continuous`
     - Finite ``lower < upper`` with finite width
     - Real ``float64`` value
     - ``float``
   * - :class:`~optiseed.api.Integer`
     - Inclusive integer range ``lower < upper``; ``|endpoint| < 2**53`` and
       ``2`` to ``2**51`` levels
     - Exact integer stored as ``float64``
     - ``int`` (decimal integer in CSV)
   * - :class:`~optiseed.api.Discrete`
     - At least two finite numeric ``levels``, strictly increasing in
       ``float64`` and after linear normalization to ``[0, 1]``
     - Exact level value stored as ``float64``
     - ``float``
   * - :class:`~optiseed.api.Categorical`
     - At least two distinct non-empty UTF-8 string ``levels`` (subject to the
       same CSV formula restrictions as dimension names)
     - Zero-based index ``0, 1, ..., L - 1`` in declaration order
     - ``str`` (exact label in CSV)
   * - :class:`~optiseed.api.Boolean`
     - Only ``name`` (two symmetric levels: ``False`` and ``True``)
     - ``0.0`` for ``False``, ``1.0`` for ``True``
     - ``bool`` (lowercase ``true`` / ``false`` in CSV)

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

Relationship to ``Space(bounds, names)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The original constructor :class:`~optiseed.api.Space` ``Space(bounds, names)``
is equivalent to calling :meth:`~optiseed.api.Space.from_parameters` with one
:class:`~optiseed.api.Continuous` parameter per dimension (including automatic
naming ``("x0", "x1", ...)`` when ``names`` is omitted). Both constructors
populate ``space.parameters`` as an immutable tuple in column order, and two
spaces compare equal only when their ordered parameters—including kinds and
level order—match:

.. doctest::

   >>> box = optiseed.Space([[0.0, 1.0], [-5.0, 5.0]], ("x", "y"))
   >>> same = optiseed.Space.from_parameters((
   ...     optiseed.Continuous("x", 0.0, 1.0),
   ...     optiseed.Continuous("y", -5.0, 5.0),
   ... ))
   >>> box == same
   True

Points array vs. typed records
------------------------------

``Design.points`` (and ``Selection.points``) is always a read-only ``float64``
NumPy array of shape ``(n_samples, n_dim)``. Continuous, integer, and discrete
columns store their actual numeric values; categorical columns store zero-based
indices into ``levels`` in declaration order; boolean columns store ``0.0``
(``False``) and ``1.0`` (``True``).

To work with Python ``float``, ``int``, ``str``, and ``bool`` values instead of
numeric codes, use :meth:`~optiseed.api.Design.to_records`,
:meth:`~optiseed.api.Selection.to_records`, or
:meth:`~optiseed.api.Space.to_records`, and convert dictionaries back to a
``float64`` array with :meth:`~optiseed.api.Space.from_records`:

.. doctest::

   >>> row = {"rate": 0.25, "depth": 3, "step": 0.2, "solver": "b", "flag": True}
   >>> points = space.from_records([row])
   >>> points.tolist()
   [[0.25, 3.0, 0.2, 1.0, 1.0]]
   >>> space.to_records(points) == [row]
   True

``Space.from_records`` validates every key and value strictly and never rounds
to a nearby level:

- Keys must match ``space.names`` exactly (in any order).
- :class:`~optiseed.api.Integer` requires a Python ``int`` (not ``bool``) within
  ``[lower, upper]``.
- :class:`~optiseed.api.Categorical` requires an exact ``str`` in ``levels``.
- :class:`~optiseed.api.Boolean` requires a Python ``bool``.
- :class:`~optiseed.api.Continuous` and :class:`~optiseed.api.Discrete` accept
  finite ``int`` or ``float`` values (not ``bool``); ``Discrete`` values must
  belong to ``levels``.

When passing raw numeric arrays to functions such as
:func:`~optiseed.api.augment`, :func:`~optiseed.api.select`, or
:func:`~optiseed.api.evaluate_points`, ``optiseed`` validates both bounds and
integrality / level membership and raises :class:`ValueError` on invalid codes.

Unit-cube mapping
~~~~~~~~~~~~~~~~~

:meth:`~optiseed.api.Space.from_unit_cube` maps continuous columns linearly and
maps each non-continuous column of ``m`` levels by equal-width bins
:math:`j = \min(\lfloor m u \rfloor, m - 1)` (with :math:`u = 1` in the last
bin), so a uniform :math:`u \in [0, 1]` selects every level with equal
probability :math:`1 / m`—even when numeric levels are unevenly spaced.
:meth:`~optiseed.api.Space.to_unit_cube` maps level :math:`j` to its bin center
:math:`(j + 0.5) / m`, so levels round-trip exactly while the position within a
bin is discarded:

.. doctest::

   >>> unit = space.to_unit_cube(points)
   >>> bool((space.from_unit_cube(unit) == points).all())
   True

Finite capacity and unique rows
-------------------------------

In a mixed space, :func:`~optiseed.api.sample` and :func:`~optiseed.api.augment`
always return distinct new rows (and in ``augment``, new rows never duplicate
existing rows; existing rows are kept as given, including any duplicates).

When *every* column is non-continuous (a finite discrete product), the space
contains :math:`M = \prod_k m_k` distinct combinations. Requesting more new
points than remain (:math:`n > M` for ``sample``, or :math:`n_{\text{new}} > M - E`
for ``augment``, where :math:`E` is the number of distinct existing rows)
raises :class:`ValueError` before drawing any random numbers:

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

File formats and compatibility
------------------------------

- **Continuous spaces are unchanged.** A space whose columns are all
  :class:`~optiseed.api.Continuous`—even when built with
  :meth:`~optiseed.api.Space.from_parameters`—uses the exact same sampling path,
  fixed-seed points, unversioned space JSON (``{"bounds", "names"}``), schema
  version 1 design JSON, and float CSV format as before.
- **Mixed spaces use schema version 2 JSON.** :func:`~optiseed.api.save_space`
  writes ``{"schema_version": 2, "parameters": [...]}`` and
  :func:`~optiseed.api.save_design` writes ``"schema_version": 2`` with
  ``"space": {"parameters": [...]}`` and typed JSON values in ``"points"`` so
  the file is human-readable without looking up integer codes. Schema version 2
  files containing only continuous parameters are accepted on load and saved
  back in the continuous format.
- **Mixed CSV files are typed.** :func:`~optiseed.api.save_points` writes a
  header matching ``space.names``, decimal integers for ``Integer``, exact
  labels for ``Categorical`` (quoted per standard CSV rules when needed,
  preserving whitespace), lowercase ``true`` / ``false`` for ``Boolean``, and
  floats for ``Continuous`` and ``Discrete``. :func:`~optiseed.api.load_points`
  validates each cell against the column's parameter type.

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
