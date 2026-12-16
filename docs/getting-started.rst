Getting started
===============

Installation
------------

``optiseed`` requires Python 3.12 or newer. The library depends only on NumPy
and SciPy. The package is not published on PyPI; download
the wheel from the repository's GitHub Releases page and install it:

.. code-block:: console

   pip install optiseed-0.3.0-py3-none-any.whl

To use the optional Streamlit GUI, install the ``gui`` extra:

.. code-block:: console

   pip install "optiseed-0.3.0-py3-none-any.whl[gui]"

Quick start with the GUI
------------------------

If you installed the ``gui`` extra, you can generate and inspect points in your
browser without writing code. Start the app from a terminal:

.. code-block:: console

   optiseed-gui

1. In the **Shared settings** sidebar, set **Number of points** and enter one
   row per parameter in the **Parameters** table (``name``, ``kind``,
   ``lower``, ``upper``, and ``levels``). You can also enter a **Seed**—the
   starting value of the random number generator—or leave it blank to pick one
   automatically.
2. On the **Generate** tab, choose a **Method** and press **Generate**.
3. Check the generated points table, the **Distribution** plots, and the
   **Quality** report.
4. Save your results with **Download result (JSON)** or **Download points
   (CSV)**.

See :doc:`gui` for all tabs and options, including comparing methods side by
side, adding points to existing results, and working with constraints.

Generating points in Python
---------------------------

First, define your search space with :class:`~optiseed.api.Space`. Give one
``(lower, upper)`` pair per parameter and optional parameter names, then call
:func:`~optiseed.api.sample` to generate space-filling points (points spread
evenly over the whole search space):

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [-90.0, 90.0]], ("length", "angle"))
   >>> design = optiseed.sample(8, space, "lhs", seed=42)
   >>> design.points.shape
   (8, 2)
   >>> bool(((design.points >= space.bounds[:, 0]) &
   ...       (design.points <= space.bounds[:, 1])).all())
   True

:func:`~optiseed.api.sample` returns a :class:`~optiseed.api.Design`—a
generated set of points together with its method, settings, seed used, and
package versions:

.. doctest::

   >>> design.method, design.config, design.seed
   ('lhs', LHSConfig(optimization='random-cd', scramble=True), 42)
   >>> sorted(design.versions)
   ['numpy', 'optiseed', 'scipy']

If you omit ``seed``, ``optiseed`` picks a fresh random seed and stores it in
``design.seed``. Passing that seed back later reproduces the same points:

.. doctest::

   >>> fresh = optiseed.sample(8, space, "lhs")
   >>> again = optiseed.sample(8, space, "lhs", seed=fresh.seed)
   >>> again == fresh
   True

Choosing and configuring a method
---------------------------------

Call :func:`~optiseed.api.list_methods` to see all available methods, or read
:doc:`methods/choosing` for help picking one. Leaving ``config=None`` uses
sensible defaults for every method. To change individual options by name, use
:func:`~optiseed.api.make_config`:

.. doctest::

   >>> optiseed.list_methods()
   ['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']
   >>> config = optiseed.make_config("maxpro", swap_iterations=200, continuous=False)
   >>> config
   MaxProConfig(swap_iterations=200, continuous=False, max_iterations=200)
   >>> optiseed.sample(5, space, "maxpro", config=config, seed=1).n_samples
   5

Evaluating quality
------------------

:func:`~optiseed.api.evaluate` returns a :class:`~optiseed.api.QualityReport`
with five space-filling metrics (see :doc:`methods/metrics`). When every parameter
is continuous, ``optiseed`` first scales each one from its bounds to ``[0, 1]``
(0–1 normalized coordinates) so parameters with very different ranges count
equally. Search spaces with other parameter kinds are measured a little
differently (see :ref:`metrics-mixed-spaces`):

.. doctest::

   >>> report = optiseed.evaluate(design)
   >>> report.n_samples, report.n_dim
   (8, 2)
   >>> report.min_distance > 0 and report.maxpro_criterion > 0
   True

To score points from another source—such as an existing CSV file—use
:func:`~optiseed.api.evaluate_points`:

.. doctest::

   >>> optiseed.evaluate_points([[0.0, -90.0], [10.0, 90.0]], space=space).min_distance
   1.4142135623730951

Saving and loading
------------------

You can save and reload full designs (design JSON), raw points (points CSV with
parameter names in the header), and search spaces (space JSON):

.. doctest::

   >>> import pathlib, tempfile
   >>> with tempfile.TemporaryDirectory() as directory:
   ...     folder = pathlib.Path(directory)
   ...     optiseed.save_design(design, folder / "design.json")
   ...     optiseed.save_points(design.points, folder / "points.csv", space=space)
   ...     optiseed.save_space(space, folder / "space.json")
   ...     restored = optiseed.load_design(folder / "design.json")
   ...     points = optiseed.load_points(folder / "points.csv", space=space)
   ...     loaded_space = optiseed.load_space(folder / "space.json")
   ...     header = (folder / "points.csv").read_text().splitlines()[0]
   >>> restored == design, bool((points == design.points).all()), loaded_space == space
   (True, True, True)
   >>> header
   'length,angle'

Design JSON files store the exact coordinates alongside the search space,
method, settings, seed used, and package versions so you can reload or inspect
them later. See :doc:`reproducibility` for file format details and
reproducibility guarantees.

Common workflows
----------------

Once you are comfortable with generating and saving points, explore the
workflows that match your task:

- **Picking a method**: :doc:`methods/choosing` walks through a decision guide
  and compares all five methods.
- **Integer, discrete, categorical, and boolean parameters**:
  :doc:`parameter-types` explains how to build mixed spaces (search spaces with
  at least one non-continuous parameter) with
  :meth:`Space.from_parameters <optiseed.api.Space.from_parameters>` and work
  with typed records and files.
- **Adding points to existing results**: :doc:`augment` places new points
  around results you already have.
- **Choosing from a grid or candidate pool**: :doc:`select` picks space-filling
  points from any finite list of allowed points.
- **Generating points under constraints**: :doc:`constraints` generates
  feasible candidates and picks a well-spaced subset.
- **Connecting to an optimizer**: :doc:`optimizers` shows how to hand points to
  Optuna, BoTorch, CMA-ES, pymoo, and SciPy.
- **GUI**: explore points interactively in your browser with :doc:`gui`.

Errors
------

Invalid inputs—such as bad shapes, reversed bounds, unknown method names, a
config of the wrong type, out-of-range seeds, or malformed files—raise
:class:`ValueError` with a message stating what was expected and what was
received. Missing optional environment pieces, such as launching the GUI
without the ``gui`` extra, raise :class:`RuntimeError` with installation
instructions. File-system errors propagate as :class:`OSError`.
