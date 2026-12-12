Graphical interface
===================

The optional GUI is a Streamlit app. Install the ``gui`` extra and start it:

.. code-block:: console

   pip install "optiseed[gui]"
   optiseed-gui

Arguments after ``optiseed-gui`` are passed on to ``streamlit run``, for
example ``optiseed-gui --server.port 8502``. Without the extra,
``optiseed-gui`` fails with a :class:`RuntimeError` that explains how to
install it; the library and the ``optiseed`` command work without Streamlit,
and ``import optiseed`` never imports it.

Inputs
------

The sidebar holds the inputs; nothing is generated until **Generate** is
pressed.

Method
   One of the methods in :doc:`methods/index`.
Number of points
   A positive integer.
Bounds
   One dimension per line, either ``lower, upper`` or ``name, lower, upper``,
   for example::

      width, -5, 5
      height, 100, 200

   Give a name on every line or on none; without names, ``x0, x1, ...`` are
   used.
Seed
   A decimal integer with ``0 <= seed < 2**63``, or blank to draw a fresh
   seed. The seed is a text field rather than a number field because a
   browser cannot represent integers above ``2**53 - 1`` exactly, and
   effective seeds go up to ``2**63 - 1``.
Config
   One widget per field of the method's config dataclass, initialized with its
   defaults: a checkbox for ``bool`` fields, a number input for positive
   integers, and a selection for fields such as ``LHSConfig.optimization``.

Invalid input is reported as an error message on the page.

Results
-------

After generation, the page shows

- the points as a table (one column per dimension) and, for two or more
  dimensions, a scatter plot of two selectable dimensions;
- the effective seed, which regenerates the same points in the GUI, the
  command line or Python (see :doc:`reproducibility`);
- the quality report of :func:`~optiseed.api.evaluate`;
- download buttons for the design JSON (as written by
  :func:`~optiseed.api.save_design`) and the points CSV (as written by
  :func:`~optiseed.api.save_points`).

The GUI calls :func:`~optiseed.api.sample` with exactly the values entered, so
its points equal those of the Python API and the command line for the same
inputs.

Entry point
-----------

.. autofunction:: optiseed.gui.main
