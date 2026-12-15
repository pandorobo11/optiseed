Using designs with optimizers
=============================

``optiseed`` generates space-filling point sets that you can hand to external
optimization libraries as initial designs, and it can take evaluated points
back to generate additional points around them with :func:`~optiseed.api.augment`
or :func:`~optiseed.api.select`.

Two representations cover most optimizer APIs:

- **Arrays:** ``design.points`` is a read-only ``float64`` NumPy array of shape
  ``(n_samples, n_dim)`` in the original coordinates of ``space``. Use
  :meth:`~optiseed.api.Space.to_unit_cube` when an optimizer or surrogate model
  expects coordinates in ``[0, 1]``.
- **Named records:** :meth:`~optiseed.api.Design.to_records` (and
  :meth:`~optiseed.api.Selection.to_records` or
  :meth:`~optiseed.api.Space.to_records`) returns a list of dictionaries keyed
  by ``space.names``. Convert evaluated parameter dictionaries back into a
  points array with :meth:`~optiseed.api.Space.from_records`.

.. doctest::

   >>> import optiseed
   >>> space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   >>> design = optiseed.sample(8, space, "maxpro", seed=0)
   >>> records = design.to_records()
   >>> sorted(records[0].keys())
   ['angle', 'width']
   >>> back = space.from_records(records)
   >>> bool((back == design.points).all())
   True

The third-party optimization libraries shown below (Optuna, BoTorch/GPyTorch,
``cma``, and ``pymoo``) are not dependencies of ``optiseed``; install whichever
one you use separately.

Optuna
------

Enqueue each initial point as a parameter dictionary with
``study.enqueue_trial`` before calling ``study.optimize``. The dimension names
in ``space.names`` must match the names passed to ``trial.suggest_float`` (with
matching bounds).

After running a batch of trials, bring the evaluated parameter dictionaries back
with :meth:`~optiseed.api.Space.from_records`, call
:func:`~optiseed.api.augment` to add new space-filling points around them, and
enqueue only the new points:

.. code-block:: python

   import optuna
   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   design = optiseed.sample(8, space, "maxpro", seed=0)

   def objective(trial: optuna.Trial) -> float:
       width = trial.suggest_float("width", 0.0, 10.0)
       angle = trial.suggest_float("angle", -5.0, 5.0)
       return (width - 3.0) ** 2 + (angle + 1.0) ** 2

   study = optuna.create_study(direction="minimize")
   for record in design.to_records():
       study.enqueue_trial(record)

   study.optimize(objective, n_trials=len(design.points))

   # Bring finished trials back and add 4 more space-filling points around them.
   finished = [t.params for t in study.trials if t.state.is_finished()]
   evaluated = space.from_records(finished)
   augmented = optiseed.augment(evaluated, 4, space, "maxpro", seed=1)

   for record in augmented.to_records()[augmented.n_existing:]:
       study.enqueue_trial(record)

   study.optimize(objective, n_trials=4)

If your study can include pruned or failed trials that did not record every
parameter, filter for ``t.state == optuna.trial.TrialState.COMPLETE`` (or keep
only records that contain all names in ``space.names``) before calling
:meth:`~optiseed.api.Space.from_records`.

BoTorch and GPyTorch
--------------------

Convert ``design.points`` to a double-precision PyTorch tensor for ``train_X``
(``torch.tensor`` copies the read-only NumPy array into a writable tensor).
Models such as ``SingleTaskGP`` expect inputs in the unit cube ``[0, 1]^d``
unless an ``input_transform`` (such as ``Normalize``) is attached; use
:meth:`~optiseed.api.Space.to_unit_cube` when normalizing manually:

.. code-block:: python

   import torch
   from botorch.fit import fit_gpytorch_mll
   from botorch.models import SingleTaskGP
   from gpytorch.mlls import ExactMarginalLogLikelihood
   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   design = optiseed.sample(16, space, "sobol", seed=0)

   # Evaluate your objective in original coordinates.
   y = [objective(row) for row in design.points]

   # Normalize to [0, 1]^d if the model does not use an input_transform.
   train_X = torch.tensor(space.to_unit_cube(design.points), dtype=torch.double)
   train_Y = torch.tensor(y, dtype=torch.double).unsqueeze(-1)

   model = SingleTaskGP(train_X, train_Y)
   mll = ExactMarginalLogLikelihood(model.likelihood, model)
   fit_gpytorch_mll(mll)

To add more space-filling points around points already evaluated in BoTorch,
convert ``train_X`` back to original coordinates with
``space.from_unit_cube(train_X.detach().cpu().numpy())`` and pass the result as
``existing`` to :func:`~optiseed.api.augment` or :func:`~optiseed.api.select`.

CMA-ES (``cma``)
----------------

CMA-ES samples its own Gaussian population around a starting mean ``x0`` with
initial step-size ``sigma0``; ``cma.fmin2`` and ``cma.CMAEvolutionStrategy`` do
not take an arbitrary pre-sampled population directly as the first generation.
``optiseed`` designs are useful for evaluating an initial batch to choose
``x0`` or for supplying well-spaced starting points across restarts:

.. code-block:: python

   import cma
   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   design = optiseed.sample(16, space, "lhs", seed=0)

   # Evaluate the initial design and start CMA-ES from the best point.
   values = [objective(row) for row in design.points]
   best_index = min(range(len(values)), key=values.__getitem__)
   x0 = design.points[best_index]

   bounds = [space.bounds[:, 0].tolist(), space.bounds[:, 1].tolist()]
   xopt, es = cma.fmin2(objective, x0, sigma0=1.0, options={"bounds": bounds})

When dimensions have very different scales, map points with
:meth:`~optiseed.api.Space.to_unit_cube` and wrap the objective with
:meth:`~optiseed.api.Space.from_unit_cube` so that a single scalar ``sigma0``
applies uniformly across all dimensions. For multi-start or restarted CMA-ES,
iterate over ``design.points`` and pass each row as ``x0``.

pymoo
-----

Wrap ``design.points`` in a ``Population`` with ``Population.new("X", ...)``
and pass it as ``sampling=`` to population-based algorithms such as ``GA`` or
``NSGA2``:

.. code-block:: python

   from pymoo.algorithms.moo.nsga2 import NSGA2
   from pymoo.core.population import Population
   from pymoo.optimize import minimize
   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   design = optiseed.sample(40, space, "maxpro", seed=0)

   pop = Population.new("X", design.points)
   algorithm = NSGA2(pop_size=design.n_samples, sampling=pop)
   result = minimize(problem, algorithm, ("n_gen", 20), seed=0)

Make sure ``space.bounds`` matches the problem's lower and upper bounds
(``xl`` and ``xu``). For single-objective optimization, pass ``sampling=pop``
the same way to ``pymoo.algorithms.soo.nonconvex.ga.GA``.

SciPy (``scipy.optimize``)
--------------------------

``space.bounds`` has shape ``(n_dim, 2)`` and can be passed directly as
``bounds`` to :func:`scipy.optimize.minimize` and
:func:`scipy.optimize.differential_evolution`.

For multi-start local optimization, run :func:`scipy.optimize.minimize` from
each point in ``design.points``:

.. code-block:: python

   from scipy.optimize import minimize
   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   design = optiseed.sample(8, space, "maxpro", seed=0)

   results = [
       minimize(objective, x0, bounds=space.bounds)
       for x0 in design.points
   ]
   best = min(results, key=lambda res: res.fun)

For global optimization with :func:`scipy.optimize.differential_evolution`,
pass ``design.points`` as ``init``. The ``init`` array must have at least 5
rows (``design.n_samples >= 5``), because ``differential_evolution`` requires a
population of at least 5 members:

.. code-block:: python

   from scipy.optimize import differential_evolution
   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
   design = optiseed.sample(16, space, "lhs", seed=0)

   result = differential_evolution(
       objective,
       bounds=space.bounds,
       init=design.points,
       seed=0,
   )
