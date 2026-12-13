optiseed
========

``optiseed`` generates space-filling initial designs (seeds) for optimization
algorithms such as Bayesian optimization, CMA-ES, and genetic algorithms. It
depends only on NumPy and SciPy and offers three interfaces over one API: the
Python package, the ``optiseed`` command, and an optional Streamlit GUI.

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 1.0], [-5.0, 5.0]], ("width", "angle"))
   >>> design = optiseed.sample(16, space, "sobol", seed=0)
   >>> design.points.shape
   (16, 2)
   >>> isinstance(optiseed.__version__, str)
   True

.. toctree::
   :maxdepth: 2
   :caption: User guide

   getting-started
   methods/choosing
   augment
   constraints
   select
   reproducibility

.. toctree::
   :maxdepth: 2
   :caption: Methods and metrics

   methods/index
   methods/metrics

.. toctree::
   :maxdepth: 2
   :caption: Interfaces and reference

   cli
   gui
   api
