optiseed
========

``optiseed`` creates space-filling initial points—points spread evenly over the
whole search space—for optimization algorithms such as Bayesian optimization,
CMA-ES, and genetic algorithms. It is built for engineers and researchers who
want well-spaced starting points for experiments or simulations without needing
a background in design of experiments. It depends only on NumPy and SciPy and
offers both a Python library and an optional browser-based GUI.

Here is a short example that generates 16 starting points across two parameters
(``temperature`` and ``pressure``) and checks their spacing:

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[20.0, 80.0], [1.0, 5.0]], ("temperature", "pressure"))
   >>> design = optiseed.sample(16, space, "sobol", seed=0)
   >>> design.points.shape
   (16, 2)
   >>> report = optiseed.evaluate(design)
   >>> report.min_distance > 0
   True

Where to go next
----------------

- **New to optiseed?** Read the :doc:`overview` for the basic concepts, typical
  workflow, and a rule of thumb for how many points to start with.
- **Using Python?** Follow :doc:`getting-started` to install ``optiseed``,
  generate your first points, check their quality, and save results.
- **Prefer a graphical interface?** Open :doc:`gui` to launch ``optiseed-gui``
  and explore points interactively in your browser.
- **Not sure which method to pick?** See :doc:`methods/choosing` for a quick
  decision guide and comparison.
- **Already have some results?** Use :doc:`augment` to add new points around
  existing ones.
- **Have forbidden combinations or rules?** See :doc:`select` to pick from
  allowed candidates and :doc:`constraints` to generate points inside a
  constrained region.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   overview
   getting-started
   gui
   methods/choosing
   parameter-types
   augment
   select
   constraints
   optimizers
   reproducibility
   faq

.. toctree::
   :maxdepth: 2
   :caption: Reference

   methods/index
   methods/metrics
   api
