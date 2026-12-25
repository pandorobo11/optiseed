# Optiseed agent instructions

Optiseed is a Python library with an optional Streamlit GUI for generating
space-filling initial designs (seeds) for optimization algorithms.
The design and phased roadmap live in [`devdocs/plan.md`](devdocs/plan.md);
contributor workflow details are in [`DEVELOPMENT.md`](DEVELOPMENT.md).

## Code conventions

- Runtime dependencies are `numpy` and `scipy` only. Anything heavier (the GUI)
  goes behind an extra and is imported inside functions, never at module top
  level. Do not import `pandas` anywhere under `src/optiseed`.
- `optiseed.api` is the single public facade. Public data types are defined in
  `optiseed.core` and re-exported by `api`. The GUI uses the library only
  through `optiseed.api`. The allowed import directions between layers are
  listed in `devdocs/plan.md` (section 1) and enforced by
  `tests/test_architecture.py`.
- Sampling is deterministic given the configuration object and seed: all
  randomness comes from one `numpy.random.Generator` (PCG64) built from the
  effective seed. Side effects (I/O, printing) stay in `io/` and `gui/`.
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

## Working with the maintainer

- "Plan only" (計画だけ) means no edits, branches, or pull requests until the
  plan is approved. Number the open questions and recommend an answer to each.
- Say plainly when a requested feature is not worth adding, for example because
  an existing method, metric, or option already plays its role.
- When a decision is about point distributions or the look of the GUI, show
  plots or screenshots first. Try a larger GUI layout change as a prototype.
- Before proposing a method, metric, option, or GUI layout, read
  [`devdocs/decisions.md`](devdocs/decisions.md). Do not propose a rejected
  option again without new evidence.

## Scope and robustness

- Optiseed is pre-1.0 and prefers a consistent design over backward
  compatibility. Keep corresponding GUI and library defaults the same. Record
  every change to defaults, fixed-seed points, or file formats in
  `CHANGELOG.md`.
- Ordinary engineering inputs must work, and wrong points must never be returned
  silently. For rare inputs, a clear error or a documented limitation is enough;
  do not add code for every corner case.

## User documentation and GUI text

Follow [`devdocs/i18n-glossary.md`](devdocs/i18n-glossary.md) for terms, style,
and what belongs on which page, and `DEVELOPMENT.md` for the translation and
screenshot workflow. Do not mention the repository owner in `docs/` or the
READMEs.

## Git workflow

Use a short-lived branch and pull request for code changes. Start from the
latest `main`, use a descriptive prefix such as `feature/`, `fix/`,
`refactor/`, or `chore/`, and wait for CI to succeed. Do not merge a pull
request unless the user explicitly requests or approves it. An approval may
cover several named pull requests, but never others. "Merge when the review
passes" is met only when the review found nothing blocking (see "Review" in
`DEVELOPMENT.md`) and covered every later change to the branch. When a merge is
authorized, use squash merge. Never push directly to `main`; every change,
however small, goes through a pull request.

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

By explicit user decision on 2026-12-25, the macOS test job (`test-macos`) is not
required for merging and stays out of `CI gate`, because GitHub often has no free
macOS arm64 runner. Do not add it back. Still read its result: rerun it when no
runner was available, and treat a real test failure as a defect of the change.
`release.yml` requires it to have succeeded on the tagged commit.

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
not modify source files. Judge the result by its exit code, not by searching the
output.

`scripts/check-coverage.sh` enforces at least 95% branch coverage for the
library outside `gui/` and at least 90% for `gui/` (`gui/app.py` is excluded
from measurement and exercised through Streamlit's `AppTest` instead). Clean-install checks of the built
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

Releases are cut only from a commit on `main` whose `CI gate` and macOS test
succeeded; `release.yml` verifies this before building. This is an advisory check only.
Never change the package version, create a release commit or tag, push, or
publish a GitHub Release unless the user explicitly requests it. A request to
release a version covers its release pull request, squash merge, tag, and GitHub
Release; a request to prepare one stops at the open pull request. Follow
"Releases" in `DEVELOPMENT.md`.
