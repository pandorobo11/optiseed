Getting started
===============

Installation
------------

``optiseed`` requires Python 3.12 or newer. The library and the command line
need only NumPy and SciPy. The package is not published on PyPI; download
the wheel from the GitHub Releases page of the repository and install it:

.. code-block:: console

   pip install optiseed-0.1.0-py3-none-any.whl

The optional GUI needs Streamlit 1.56 or later (below 2), installed with the
``gui`` extra:

.. code-block:: console

   pip install "optiseed-0.1.0-py3-none-any.whl[gui]"

Generating a design
-------------------

A design is generated in a box-shaped search space, described by a
:class:`~optiseed.api.Space` with one ``(lower, upper)`` row per dimension and
optional dimension names:

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [-90.0, 90.0]], ("length", "angle"))
   >>> design = optiseed.sample(8, space, "lhs", seed=42)
   >>> design.points.shape
   (8, 2)
   >>> bool(((design.points >= space.bounds[:, 0]) &
   ...       (design.points <= space.bounds[:, 1])).all())
   True

:func:`~optiseed.api.sample` returns a :class:`~optiseed.api.Design`, which
records the points together with the method, the config, the *effective* seed
and the package versions:

.. doctest::

   >>> design.method, design.config, design.seed
   ('lhs', LHSConfig(optimization='random-cd', scramble=True), 42)
   >>> sorted(design.versions)
   ['numpy', 'optiseed', 'scipy']

When ``seed`` is omitted, a fresh seed is drawn from operating-system entropy
and recorded, so every design can be regenerated:

.. doctest::

   >>> fresh = optiseed.sample(8, space, "lhs")
   >>> again = optiseed.sample(8, space, "lhs", seed=fresh.seed)
   >>> again == fresh
   True

Choosing a method and its config
--------------------------------

:func:`~optiseed.api.list_methods` lists the methods (see :doc:`methods/index`).
Each method has a frozen config dataclass; ``config=None`` uses its defaults.
:func:`~optiseed.api.make_config` overrides selected fields by name:

.. doctest::

   >>> optiseed.list_methods()
   ['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']
   >>> config = optiseed.make_config("maxpro", swap_iterations=200, continuous=False)
   >>> config
   MaxProConfig(swap_iterations=200, continuous=False, max_iterations=200)
   >>> optiseed.sample(5, space, "maxpro", config=config, seed=1).n_samples
   5

A config of the wrong type for the method, an unknown method, or an invalid
value raises :class:`ValueError`:

.. doctest::

   >>> optiseed.sample(5, space, "gfp", config=optiseed.SobolConfig(), seed=1)
   Traceback (most recent call last):
   ...
   ValueError: expected config of type GFPConfig for method 'gfp', got SobolConfig

Evaluating quality
------------------

:func:`~optiseed.api.evaluate` computes the metrics of
:class:`~optiseed.api.QualityReport` on the points mapped to the unit cube
(see :doc:`methods/metrics`):

.. doctest::

   >>> report = optiseed.evaluate(design)
   >>> report.n_samples, report.n_dim
   (8, 2)
   >>> report.min_distance > 0 and report.maxpro_criterion > 0
   True

Points from elsewhere, for example an existing CSV file, are evaluated with
:func:`~optiseed.api.evaluate_points`:

.. doctest::

   >>> optiseed.evaluate_points([[0.0, -90.0], [10.0, 90.0]], space=space).min_distance
   1.4142135623730951

Saving and loading
------------------

A design is saved as JSON with everything needed to regenerate it; points
alone are saved as CSV with a header row of dimension names:

.. doctest::

   >>> import pathlib, tempfile
   >>> with tempfile.TemporaryDirectory() as directory:
   ...     folder = pathlib.Path(directory)
   ...     optiseed.save_design(design, folder / "design.json")
   ...     optiseed.save_points(design.points, folder / "points.csv", space=space)
   ...     restored = optiseed.load_design(folder / "design.json")
   ...     points = optiseed.load_points(folder / "points.csv", space=space)
   ...     header = (folder / "points.csv").read_text().splitlines()[0]
   >>> restored == design, bool((points == design.points).all()), header
   (True, True, 'length,angle')

The JSON layout (schema version 2) is:

.. code-block:: json

   {
     "schema_version": 2,
     "versions": {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
     "method": "lhs",
     "config": {"optimization": "random-cd", "scramble": true},
     "seed": 42,
     "rng": "PCG64",
     "space": {"bounds": [[0.0, 1.0], [-5.0, 5.0]], "names": ["x0", "x1"]},
     "points": [[0.2, -3.1], [0.5, 1.7]],
     "n_existing": 0
   }

``n_existing`` is the number of leading points that were given to
:func:`~optiseed.api.augment` rather than generated (:doc:`augment`); it is
``0`` for a design from :func:`~optiseed.api.sample`. Files of schema
version 1, written before ``n_existing`` was added, have no such key and are
still loaded, with ``n_existing = 0``. Loading rejects unknown schema versions, unknown or missing keys, a bit
generator other than ``"PCG64"``, invalid seeds, a config that does not match
the method, and points outside the bounds, all with :class:`ValueError`.

Errors
------

Invalid user input (shapes, bounds, method names, config values, seeds,
malformed files) raises :class:`ValueError` with a message that states what was
expected and what was received. A problem with the environment, such as
launching the GUI without the ``gui`` extra, raises :class:`RuntimeError` with
installation instructions. File-system errors propagate as :class:`OSError`.
