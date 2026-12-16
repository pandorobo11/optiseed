Overview
========

What is an initial design?
--------------------------

Before an optimization algorithm can decide where to search next—or before you
fit a surrogate model to a simulation—it needs a starting set of parameter
combinations to evaluate. In ``optiseed``, a **design** is a generated set of
points together with its settings and **seed** (the starting value of the
random number generator).

If those starting points are chosen at random or by hand, they often bunch up
in some parts of the search space and leave large gaps in others. Near-duplicate
points waste experiment or simulation budget, while empty gaps can hide good
solutions. A **space-filling** initial design—points spread evenly over the
whole search space—gives your optimizer a balanced view of the problem right
from the start.

Basic concepts
--------------

Search space
   The set of input parameters and the values each one is allowed to take. A
   search space with at least one parameter that is not continuous is called a
   **mixed space**.

Parameter kinds
   Each parameter in a search space has one of five kinds (see
   :doc:`parameter-types`):

   - **Continuous**: any real number between a lower and upper limit.
   - **Integer**: whole numbers between a lower and upper limit.
   - **Discrete**: a fixed list of increasing numbers.
   - **Categorical**: named text choices with no numeric order.
   - **Boolean**: ``False`` or ``True``.

   For non-continuous parameters, the values a parameter can take are called
   its **levels**.

Points
   The individual parameter combinations to evaluate—one row per experiment or
   simulation.

Design
   A generated set of points together with the search space, method, settings,
   and seed used to create them.

Seed
   The starting value of the random number generator. Reusing the same seed
   with the same inputs reproduces the same points (see
   :doc:`reproducibility`).

Quality metrics
   Numbers that summarize how well a set of points covers the search
   space—such as how far apart the closest two points are, how big the largest
   empty gap is, and how well points stay spread out when you look at two
   parameters at a time (see :doc:`methods/metrics`).

Typical workflow
----------------

1. **Define the search space** with your parameter names, kinds, and limits or
   levels (:doc:`parameter-types`).
2. **Generate initial points** with a method that matches your goal
   (:doc:`methods/choosing`).
3. **Evaluate the initial points** by running your experiments or
   simulations. Many optimizers can do this for you: hand them the initial
   points, and they evaluate them as their first trials.
4. **Continue the search with an optimizer** such as Optuna, BoTorch, CMA-ES,
   pymoo, or SciPy. Pass the initial points for the optimizer to evaluate, or
   pass the results you already have where the optimizer accepts them, so that
   no point is evaluated twice (:doc:`optimizers` has a recipe for each).
5. **Handle extra needs when they come up:**

   - Already have evaluated points? Add new points in the open gaps around them
     (:doc:`augment`).
   - Only specific points are allowed? Pick well-spaced points from a candidate
     list (:doc:`select`) or generate points inside a constrained region
     (:doc:`constraints`).

Python library or GUI?
----------------------

``optiseed`` provides two interfaces over the same library:

- **Python library** (:doc:`getting-started`): best for scripts, notebooks, and
  connecting directly to a simulation or optimization loop. It depends only on
  NumPy and SciPy.
- **Graphical interface** (:doc:`gui`): an optional browser-based Streamlit app
  (``optiseed-gui``) where you can enter parameters, compare methods side by
  side, inspect plots and quality metrics, and download CSV or JSON files
  without writing code.

Both interfaces run the same underlying functions and produce identical points
for the same inputs and seed.

How many points?
----------------

A widely used starting point for continuous problems is about **10 points per
dimension** (:math:`10 \times` the number of dimensions). Loeppky, Sacks, and
Welch (2009) examined this rule of thumb for computer experiments modeled with
a Gaussian process (a common surrogate model) and found it a reasonable size
for a first round of runs.

Treat this as a starting point rather than a strict rule: if each experiment is
expensive, you can start with fewer points and add more later with
:doc:`augment`; if simulations are cheap or the response changes quickly, more
points can help.

If you use **Sobol'**, keep in mind that it is best balanced when the number of
points is a power of two (such as 8, 16, 32, or 64; see :doc:`methods/sobol`).

Reference
---------

Loeppky, J. L., Sacks, J., & Welch, W. J. (2009). Choosing the sample size of a
computer experiment: A practical guide. *Technometrics*, 51(4), 366–376.
