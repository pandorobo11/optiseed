API reference
=============

.. module:: optiseed.api

The public API lives in :mod:`optiseed.api`; every name below is also
available from the top-level ``optiseed`` package (``optiseed.sample`` is
``optiseed.api.sample``). Arguments after the positional ones are
keyword-only. Invalid input raises :class:`ValueError`.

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

.. autoclass:: Space
   :members: n_dim, to_unit_cube, from_unit_cube

.. autoclass:: Design
   :members: n_samples, to_dict, from_dict

.. autoclass:: QualityReport

.. autoclass:: Selection
   :members: n_samples

Candidate selection config
--------------------------

.. autoclass:: SelectConfig

.. py:data:: SelectCriterion
   :type: typing.Literal['maximin', 'maxpro']

   Criterion of :class:`SelectConfig`. ``Literal`` is not checked at run
   time, so :class:`SelectConfig` validates it and raises
   :class:`ValueError` for unknown ones.

Method names and configs
------------------------

.. py:data:: Method
   :type: typing.Literal['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']

   Name of a sampling method. ``Literal`` is not checked at run time, so the
   functions validate method names and raise :class:`ValueError` for unknown
   ones.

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
