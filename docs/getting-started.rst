Getting started
===============

Installation
------------

``optiseed`` requires Python 3.12 or newer. The library depends only on NumPy
and SciPy. The package is not published on PyPI; download
the wheel from the repository's GitHub Releases page and install it:

.. code-block:: console

   pip install optiseed-0.2.0-py3-none-any.whl

To use the optional Streamlit GUI, install the ``gui`` extra:

.. code-block:: console

   pip install "optiseed-0.2.0-py3-none-any.whl[gui]"

Generating a design
-------------------

A design lives in a box-shaped search space defined by a
:class:`~optiseed.api.Space`. Pass one ``(lower, upper)`` pair per dimension
and optional dimension names:

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [-90.0, 90.0]], ("length", "angle"))
   >>> design = optiseed.sample(8, space, "lhs", seed=42)
   >>> design.points.shape
   (8, 2)
   >>> bool(((design.points >= space.bounds[:, 0]) &
   ...       (design.points <= space.bounds[:, 1])).all())
   True

:func:`~optiseed.api.sample` returns a :class:`~optiseed.api.Design` holding
the generated points together with the method, configuration, effective seed,
and package versions:

.. doctest::

   >>> design.method, design.config, design.seed
   ('lhs', LHSConfig(optimization='random-cd', scramble=True), 42)
   >>> sorted(design.versions)
   ['numpy', 'optiseed', 'scipy']

If you omit ``seed``, ``optiseed`` draws a fresh seed from operating-system
entropy and saves it on ``design.seed`` so you can regenerate the same design
later:

.. doctest::

   >>> fresh = optiseed.sample(8, space, "lhs")
   >>> again = optiseed.sample(8, space, "lhs", seed=fresh.seed)
   >>> again == fresh
   True

Choosing and configuring a method
---------------------------------

Call :func:`~optiseed.api.list_methods` to see all available sampling methods,
or read :doc:`methods/choosing` for guidance on picking the right one for your
problem. Each method has its own configuration dataclass, and leaving
``config=None`` uses sensible defaults. To override specific fields by name,
use :func:`~optiseed.api.make_config`:

.. doctest::

   >>> optiseed.list_methods()
   ['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']
   >>> config = optiseed.make_config("maxpro", swap_iterations=200, continuous=False)
   >>> config
   MaxProConfig(swap_iterations=200, continuous=False, max_iterations=200)
   >>> optiseed.sample(5, space, "maxpro", config=config, seed=1).n_samples
   5

Passing a config of the wrong type, an unknown method name, or an invalid value
raises :class:`ValueError`:

.. doctest::

   >>> optiseed.sample(5, space, "gfp", config=optiseed.SobolConfig(), seed=1)
   Traceback (most recent call last):
   ...
   ValueError: expected config of type GFPConfig for method 'gfp', got SobolConfig

Evaluating quality
------------------

:func:`~optiseed.api.evaluate` returns a :class:`~optiseed.api.QualityReport`
with five space-filling metrics (see :doc:`methods/metrics`). Before computing
metrics, ``optiseed`` scales every dimension from its bounds to ``[0, 1]``
(the unit cube) so that dimensions with very different ranges count equally:

.. doctest::

   >>> report = optiseed.evaluate(design)
   >>> report.n_samples, report.n_dim
   (8, 2)
   >>> report.min_distance > 0 and report.maxpro_criterion > 0
   True

To evaluate points from another source—such as an existing CSV file—use
:func:`~optiseed.api.evaluate_points`:

.. doctest::

   >>> optiseed.evaluate_points([[0.0, -90.0], [10.0, 90.0]], space=space).min_distance
   1.4142135623730951

Saving and loading
------------------

``optiseed`` provides helpers to save and reload full designs (JSON), raw
points (CSV with a header of dimension names), and search spaces (JSON):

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

Design JSON files store the exact coordinates alongside the space, method,
config, seed, and package versions so you can reload or inspect them later.
See :doc:`reproducibility` for details on file formats and reproducibility
guarantees.

Common workflows
----------------

Once you are comfortable with basic sampling, explore the workflows that match
your task:

- **Integer, discrete, categorical, and boolean parameters**:
  :doc:`parameter-types` explains how to build mixed spaces with
  :meth:`Space.from_parameters <optiseed.api.Space.from_parameters>` and round-trip
  typed records and files.
- **Picking a method**: :doc:`methods/choosing` walks through a decision tree
  and compares all five sampling methods.
- **Adding points to existing experiments**: :doc:`augment` places new points
  around results you already have.
- **Sampling inside a constrained region**: :doc:`constraints` generates
  feasible candidates and picks a well-spaced subset.
- **Choosing from a grid or candidate pool**: :doc:`select` picks space-filling
  points from any finite list of allowed points.
- **GUI**: explore designs interactively in the browser with :doc:`gui`.

Errors
------

Invalid inputs—such as bad shapes, reversed bounds, unknown method names,
out-of-range seeds, or malformed files—raise :class:`ValueError` with a
message stating what was expected and what was received. Missing optional
environment pieces, such as launching the GUI without the ``gui`` extra, raise
:class:`RuntimeError` with installation instructions. File-system errors
propagate as :class:`OSError`.
