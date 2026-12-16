Using designs with optimizers
=============================

``optiseed`` generates **space-filling** points (points spread evenly over the
whole search space) that you can hand to external optimization libraries as an
initial **design** (a generated set of points together with its settings and
seed). You can also bring evaluated points back to generate new points around
them with :func:`~optiseed.api.augment` or :func:`~optiseed.api.select`.

Two formats cover most optimizer APIs:

- **Arrays:** ``design.points`` is a read-only ``float64`` NumPy array of shape
  ``(n_samples, n_dim)``. Continuous, integer, and discrete columns hold their
  original values; categorical columns hold the 0-based index of the label and
  boolean columns hold ``0.0`` / ``1.0`` (use the records below for typed
  values; see :doc:`parameter-types`). Use
  :meth:`~optiseed.api.Space.to_unit_cube` when an optimizer or surrogate model
  expects 0–1 normalized coordinates (``[0, 1]``, called the unit cube in that
  method's name).
- **Named records:** :meth:`~optiseed.api.Design.to_records` (and
  :meth:`~optiseed.api.Selection.to_records` or
  :meth:`~optiseed.api.Space.to_records`) returns a list of dictionaries keyed
  by ``space.names`` with typed Python values (``float``, ``int``, ``str``,
  ``bool`` for **mixed spaces**—search spaces with at least one non-continuous
  parameter; see :doc:`parameter-types`). Convert evaluated parameter
  dictionaries back into a points array with
  :meth:`~optiseed.api.Space.from_records`.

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

The recipes below share this search space and example objective, a function of
one point given as a 1-D array in the original values. Replace it with your
own:

.. code-block:: python

   import optiseed

   space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))

   def objective(x):
       return (x[0] - 3.0) ** 2 + (x[1] + 1.0) ** 2

Optuna
------

Enqueue each initial point as a parameter dictionary with
``study.enqueue_trial`` before calling ``study.optimize``. The parameter names
in ``space.names`` must match the names passed to ``trial.suggest_float`` (with
matching bounds).

After running a batch of trials, bring the evaluated parameter dictionaries back
with :meth:`~optiseed.api.Space.from_records`, call
:func:`~optiseed.api.augment` to add new space-filling points around them, and
enqueue only the new points:

.. code-block:: python

   import optuna

   design = optiseed.sample(8, space, "maxpro", seed=0)

   def trial_objective(trial: optuna.Trial) -> float:
       width = trial.suggest_float("width", 0.0, 10.0)
       angle = trial.suggest_float("angle", -5.0, 5.0)
       return objective([width, angle])

   study = optuna.create_study(direction="minimize")
   for record in design.to_records():
       study.enqueue_trial(record)

   study.optimize(trial_objective, n_trials=len(design.points))

   # Bring finished trials back and add 4 more space-filling points around them.
   finished = [t.params for t in study.trials if t.state.is_finished()]
   evaluated = space.from_records(finished)
   augmented = optiseed.augment(evaluated, 4, space, "maxpro", seed=1)

   for record in augmented.to_records()[augmented.n_existing:]:
       study.enqueue_trial(record)

   study.optimize(trial_objective, n_trials=4)

If your study can include pruned or failed trials that did not record every
parameter, filter for ``t.state == optuna.trial.TrialState.COMPLETE`` (or keep
only records that contain all names in ``space.names``) before calling
:meth:`~optiseed.api.Space.from_records`.

Mixed spaces work the same way: :meth:`~optiseed.api.Design.to_records` returns
``int``, ``str``, and ``bool`` values directly, so they pass straight to
``study.enqueue_trial`` alongside ``trial.suggest_int`` and
``trial.suggest_categorical`` (and ``study.trials[i].params`` converts back
through :meth:`~optiseed.api.Space.from_records`):

.. code-block:: python

   mixed = optiseed.Space.from_parameters((
       optiseed.Continuous("rate", 0.0, 1.0),
       optiseed.Integer("depth", 1, 5),
       optiseed.Categorical("solver", ("a", "b", "c")),
       optiseed.Boolean("flag"),
   ))
   design = optiseed.sample(8, mixed, "maxpro", seed=0)

   def mixed_objective(trial: optuna.Trial) -> float:
       rate = trial.suggest_float("rate", 0.0, 1.0)
       depth = trial.suggest_int("depth", 1, 5)
       solver = trial.suggest_categorical("solver", ["a", "b", "c"])
       flag = trial.suggest_categorical("flag", [False, True])
       return (rate - 0.3) ** 2 + depth * (0.5 if flag else 1.0) + (solver == "c")

   study = optuna.create_study(direction="minimize")
   for record in design.to_records():
       study.enqueue_trial(record)
   study.optimize(mixed_objective, n_trials=design.n_samples)

BoTorch and GPyTorch
--------------------

Convert ``design.points`` to a double-precision PyTorch tensor for ``train_X``
(``torch.tensor`` copies the read-only NumPy array into a writable tensor).
Models such as ``SingleTaskGP`` expect inputs in 0–1 normalized coordinates
(``[0, 1]^d``) unless an ``input_transform`` (such as ``Normalize``) is
attached; use :meth:`~optiseed.api.Space.to_unit_cube` when normalizing
manually:

.. code-block:: python

   import torch
   from botorch.fit import fit_gpytorch_mll
   from botorch.models import SingleTaskGP
   from gpytorch.mlls import ExactMarginalLogLikelihood

   design = optiseed.sample(16, space, "sobol", seed=0)

   # Evaluate your objective in original values.
   y = [objective(row) for row in design.points]

   # Normalize to [0, 1]^d if the model does not use an input_transform.
   train_X = torch.tensor(space.to_unit_cube(design.points), dtype=torch.double)
   train_Y = torch.tensor(y, dtype=torch.double).unsqueeze(-1)

   model = SingleTaskGP(train_X, train_Y)
   mll = ExactMarginalLogLikelihood(model.likelihood, model)
   fit_gpytorch_mll(mll)

To add more space-filling points around points already evaluated in BoTorch,
convert ``train_X`` back to original values with
``space.from_unit_cube(train_X.detach().cpu().numpy())`` and pass the result as
``existing`` to :func:`~optiseed.api.augment` or :func:`~optiseed.api.select`.

CMA-ES (``cma``)
----------------

CMA-ES draws its own candidates around a starting point ``x0`` with initial
step size ``sigma0``; ``cma.fmin2`` and ``cma.CMAEvolutionStrategy`` do not
accept an arbitrary pre-generated set of points directly as the first
generation. Instead, use ``optiseed`` to evaluate an initial batch and pick the
best point as ``x0``, or to supply well-spaced starting points across restarts:

.. code-block:: python

   import cma

   design = optiseed.sample(16, space, "lhs", seed=0)

   # Evaluate the initial points and start CMA-ES from the best one.
   values = [objective(row) for row in design.points]
   best_index = min(range(len(values)), key=values.__getitem__)
   x0 = design.points[best_index]

   bounds = [space.bounds[:, 0].tolist(), space.bounds[:, 1].tolist()]
   xopt, es = cma.fmin2(objective, x0, sigma0=1.0, options={"bounds": bounds})

When parameters have very different ranges, run CMA-ES in 0–1 normalized
coordinates so that a single scalar ``sigma0`` applies evenly across all
dimensions. ``cma`` passes one point as a 1-D vector, while
:meth:`~optiseed.api.Space.from_unit_cube` expects a 2-D array, so add and
remove the row axis:

.. code-block:: python

   u0 = space.to_unit_cube(design.points)[best_index]

   def unit_objective(u):
       return objective(space.from_unit_cube(u[None, :])[0])

   uopt, es = cma.fmin2(
       unit_objective, u0, sigma0=0.1, options={"bounds": [0, 1]}
   )
   xopt = space.from_unit_cube(uopt[None, :])[0]

For multi-start or restarted CMA-ES, loop over ``design.points`` and pass each
row as ``x0``.

pymoo
-----

Wrap ``design.points`` in a ``Population`` with ``Population.new("X", ...)``
and pass it as ``sampling=`` to population-based algorithms such as ``GA`` or
``NSGA2``. pymoo evaluates a user-defined ``Problem`` whose lower and upper
bounds (``xl`` and ``xu``) must match ``space.bounds``:

.. code-block:: python

   from pymoo.algorithms.soo.nonconvex.ga import GA
   from pymoo.core.population import Population
   from pymoo.core.problem import ElementwiseProblem
   from pymoo.optimize import minimize

   class SeedProblem(ElementwiseProblem):
       def __init__(self):
           super().__init__(
               n_var=space.n_dim,
               n_obj=1,
               xl=space.bounds[:, 0],
               xu=space.bounds[:, 1],
           )

       def _evaluate(self, x, out, *args, **kwargs):
           out["F"] = objective(x)

   design = optiseed.sample(40, space, "maxpro", seed=0)

   pop = Population.new("X", design.points)
   algorithm = GA(pop_size=design.n_samples, sampling=pop)
   result = minimize(SeedProblem(), algorithm, ("n_gen", 20), seed=0)

For multi-objective problems, pass ``sampling=pop`` the same way to
``pymoo.algorithms.moo.nsga2.NSGA2``.

SciPy (``scipy.optimize``)
--------------------------

``space.bounds`` has shape ``(n_dim, 2)`` and can be passed directly as
``bounds`` to :func:`scipy.optimize.minimize` and
:func:`scipy.optimize.differential_evolution`.

For multi-start local optimization, run :func:`scipy.optimize.minimize` from
each point in ``design.points``:

.. code-block:: python

   from scipy.optimize import minimize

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

   design = optiseed.sample(16, space, "lhs", seed=0)

   result = differential_evolution(
       objective,
       bounds=space.bounds,
       init=design.points,
       seed=0,
   )
