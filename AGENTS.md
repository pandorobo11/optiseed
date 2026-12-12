# Optiseed agent instructions

Optiseed is a Python library with a CLI and an optional Streamlit GUI for
generating space-filling initial designs (seeds) for optimization algorithms.
The design and phased roadmap live in [`devdocs/plan.md`](devdocs/plan.md);
contributor workflow details are in [`DEVELOPMENT.md`](DEVELOPMENT.md).

## Code conventions

- Runtime dependencies are `numpy` and `scipy` only. Anything heavier (the GUI)
  goes behind an extra and is imported inside functions, never at module top
  level. Do not import `pandas` anywhere under `src/optiseed`.
- `optiseed.api` is the single public facade. Public data types are defined in
  `optiseed.core` and re-exported by `api`. The CLI and the GUI use the library
  only through `optiseed.api`. The allowed import directions between layers are
  listed in `devdocs/plan.md` (section 1) and enforced by
  `tests/test_architecture.py`.
- Sampling is deterministic given the configuration object and seed: all
  randomness comes from one `numpy.random.Generator` (PCG64) built from the
  effective seed. Side effects (I/O, printing) stay in `io/`, `cli.py`, and
  `gui/`.
- New behavior is configured through a frozen dataclass, not through many
  positional arguments.
- Raise `ValueError` for invalid user input and `RuntimeError` when the
  environment is missing something (such as the `gui` extra). Messages say what
  was expected and what was received, for example
  `"expected bounds of shape (n_dim, 2), got (3,)"`.
- Use full type hints (`mypy --strict`). Every public function and class has a
  numpydoc docstring with a summary, parameters, returns, and an example where
  meaningful.
- Add or update tests with every behavior change. Never skip or comment out a
  failing test to make CI pass.

## Git workflow

Use a short-lived branch and pull request for code changes. Start from the
latest `main`, use a descriptive prefix such as `feature/`, `fix/`,
`refactor/`, or `chore/`, and wait for CI to succeed. Do not merge a pull
request unless the user explicitly requests or approves that specific merge.
When a merge is authorized, use squash merge. Do not push code changes directly
to `main`; direct pushes are permitted only for clearly trivial edits such as
README typos or comment-only corrections.

The `main` ruleset requires the branch to be up to date before merging, and
auto-merge does not update it. When `main` has moved, update the pull request
branch (`gh pr update-branch` or "Update branch") and wait for CI again. The
owner's ruleset bypass is for emergencies only, such as an outage of CI itself.

Before opening a pull request, run the relevant tests, Ruff lint and format
checks, and mypy. For changes to a sampling algorithm or quality metric, state
in the pull request whether points generated for a fixed seed change, and cite
the reference, analytical, or regression evidence for the new behavior.

When adding, removing, renaming, or changing a required CI job in
`.github/workflows/ci.yml`, update the `ci-gate` job's `needs` dependencies and
result checks in the same change. `CI gate` must cover every required CI job.

## Completion gate

Before considering a change complete, run the repository's local validation
command from the repository root:

```console
scripts/check.sh
```

This command synchronizes the locked environment, formats Python files, and
then runs the lint, format, type, test and coverage, documentation, doctest,
and lock-file checks. It must pass before handing work back to the user. Use
`scripts/check.sh --check-only` when a check-only run is needed; that mode does
not modify source files.

`scripts/check-coverage.sh` enforces at least 95% branch coverage for the
library outside `gui/` and, once the GUI exists, at least 90% for `gui/`
(`gui/app.py` is excluded from measurement). Clean-install checks of the built
wheel and sdist run in CI (`package-wheel`, `package-sdist`); run them locally
with `uv run python -m build` followed by
`OPTISEED_TEST_ARTIFACT_DIRECTORY=dist uv run pytest -m package_artifact --no-cov`
when packaging metadata, entry points, or the file layout changes.

CI must never run a formatter in write mode. CI uses `ruff format --check .`
and must not commit or otherwise apply automatic source changes.

Do not require an exact uv version in `pyproject.toml`. Local development may
use a current compatible uv version. CI and release workflows pin uv explicitly
to keep the canonical validation and release environments reproducible. Keep
dependency installation locked with:

```console
uv sync --all-groups --all-extras --locked
```

Do not change the CI or release uv pin as part of unrelated changes.

Do not weaken the existing Python/OS test matrix, coverage thresholds, strict
lint/type settings, or documentation warnings-as-errors policy.

## Release readiness

After completing a user-facing feature, behavior change, or important fix and
after the completion gate passes, briefly evaluate whether the accumulated
changes since the latest version tag form a suitable release. Use the Git
history, public API changes, the `CHANGELOG.md` Unreleased section, and the
state of tests and documentation. Do not judge readiness from commit counts
alone.

Recommend a release only when the accumulated changes form a coherent,
user-visible release theme or contain an important sampling, public-API, or
distribution fix. When recommending one, state the suggested Semantic
Versioning bump, the reasons, and any remaining release work. If a release is
not warranted, do not mention release readiness in the final response.

Releases are cut only from a commit on `main` whose `CI gate` succeeded;
`release.yml` verifies both before building. This is an advisory check only.
Never change the package version, create a release commit or tag, push, or
publish a GitHub Release unless the user explicitly requests it.
