API reference
=============

.. module:: optiseed.api

The public API lives in :mod:`optiseed.api`, and every symbol below is also
re-exported from the top-level ``optiseed`` package (so ``optiseed.sample`` is
``optiseed.api.sample``). Optional arguments are keyword-only, and invalid
input raises :class:`ValueError`.

.. autosummary::
   :nosignatures:

   sample
   augment
   select
   feasible_candidates
   parse_constraint
   ConstraintExpression
   FeasibleCandidates
   FeasibleConfig
   make_config
   list_methods
   list_augment_methods
   evaluate
   evaluate_points
   save_design
   load_design
   save_points
   load_points
   save_space
   load_space
   Space
   Continuous
   Integer
   Discrete
   Categorical
   Boolean
   Design
   QualityReport
   Selection
   SelectConfig
   SobolConfig
   LHSConfig
   GFPConfig
   BestCandidateConfig
   MaxProConfig

Generating designs
------------------

.. autofunction:: sample

.. autofunction:: augment

.. autofunction:: select

.. autofunction:: make_config

.. autofunction:: list_methods

.. autofunction:: list_augment_methods

Constraints
-----------

See :doc:`constraints` for constraint syntax, examples, and choosing a
candidate pool size.

.. autofunction:: feasible_candidates

.. autofunction:: parse_constraint

.. autoclass:: ConstraintExpression
   :members: __call__

.. autoclass:: FeasibleCandidates
   :members: feasible_fraction

.. autoclass:: FeasibleConfig

Evaluating designs
------------------

.. autofunction:: evaluate

.. autofunction:: evaluate_points

Files
-----

.. autofunction:: save_design

.. autofunction:: load_design

.. autofunction:: save_points

.. autofunction:: load_points

.. autofunction:: save_space

.. autofunction:: load_space

Data types
----------

.. autoclass:: Continuous

.. autoclass:: Integer

.. autoclass:: Discrete

.. autoclass:: Categorical

.. autoclass:: Boolean

.. autoclass:: Space(bounds, names=())
   :members: from_parameters, n_dim, to_unit_cube, from_unit_cube, to_records, from_records

Record values have type ``float | int | str | bool``. For a continuous column,
narrow the type before passing a value to a float-only function.

.. doctest::

   >>> from optiseed import Space, Continuous, Boolean
   >>> space = Space.from_parameters((Continuous("rate", 0, 1), Boolean("on")))
   >>> rate = space.to_records([[0.25, 1]])[0]["rate"]
   >>> assert isinstance(rate, float)
   >>> rate.hex()
   '0x1.0000000000000p-2'

.. autoclass:: Design
   :members: n_samples, to_records, to_dict, from_dict

.. autoclass:: QualityReport

``QualityReport.centered_discrepancy`` has type ``float | None``; it is
``None`` for mixed spaces and when evaluating with ``constraint`` or
``reference_points``. Check for ``None`` before comparing or formatting it.

.. autoclass:: Selection
   :members: n_samples, to_records

Candidate selection config
--------------------------

.. autoclass:: SelectConfig

.. py:data:: SelectCriterion
   :type: typing.Literal['maximin', 'maxpro']

   Selection criterion accepted by :class:`SelectConfig`. Unknown values raise
   :class:`ValueError` at runtime.

Method names and configs
------------------------

.. py:data:: Method
   :type: typing.Literal['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']

   Name of a sampling method. Unknown names raise :class:`ValueError` at
   runtime.

   .. doctest::

      >>> from optiseed.api import list_methods
      >>> list_methods()
      ['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']

.. py:data:: Config
   :type: SobolConfig | LHSConfig | GFPConfig | BestCandidateConfig | MaxProConfig

   Config of any method. Each method accepts only its own config type; see
   :doc:`methods/index`.

   .. doctest::

      >>> from optiseed.api import make_config
      >>> [type(make_config(name)).__name__ for name in list_methods()]
      ['SobolConfig', 'LHSConfig', 'GFPConfig', 'BestCandidateConfig', 'MaxProConfig']

.. autoclass:: SobolConfig

.. autoclass:: LHSConfig

.. autoclass:: GFPConfig

.. autoclass:: BestCandidateConfig

.. autoclass:: MaxProConfig
