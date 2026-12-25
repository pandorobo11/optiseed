# Development

This document is the contributor workflow for `optiseed`. The design and the
phased roadmap are in [`devdocs/plan.md`](devdocs/plan.md). User-facing
documentation belongs in the Sphinx manual under `docs/`.

## Contribution workflow

1. Start a short-lived branch from the latest `main`, using a descriptive name
   such as `feature/...`, `fix/...`, `refactor/...`, or `chore/...`.
2. Before opening a pull request, run the relevant tests, Ruff lint and format
   checks, and mypy. Run the complete local gate (`scripts/check.sh`) before
   handing off the change.
3. Open a pull request to `main` and wait for `CI gate` to pass. An authorized
   maintainer then squash merges it.

`main` only accepts squash merges, requires a linear history and an up-to-date
branch, and has `CI gate` as its single required check. Auto-merge does not
update a stale branch; use `gh pr update-branch` when `main` has moved.

Whenever a required CI job is added, removed, renamed, or changed in
`.github/workflows/ci.yml`, update the `ci-gate` job's `needs` dependencies and
result checks in the same pull request.

### Review

These findings block a merge:

- wrong points or metrics returned without an error,
- ordinary use that fails, gives biased points, or is misdescribed in the docs,
- a change to existing behavior that the pull request does not declare.

Raise any other serious risk, such as data loss or a security problem, with the
maintainer before merging. Report minor findings too, and fix them when the fix
is small; otherwise record them in the pull request as known limitations.

When successive reviews turn up only rare inputs, settle the scope with the
maintainer (accept the limitation, simplify the feature, or split it out)
instead of adding more code.

## Environment

The project requires Python 3.12 or newer. `.python-version` pins 3.12 for
local work. Synchronize every locked dependency group and extra from the
repository root:

```console
uv sync --all-groups --all-extras --locked
```

Do not update the lock file as part of an ordinary environment sync. Update it
deliberately with `uv lock` when dependencies change.

## Local validation

```console
scripts/check.sh               # formats, then runs every check
scripts/check.sh --check-only  # never modifies source files
scripts/check-coverage.sh      # tests and per-layer coverage thresholds only
```

The normal pytest suite runs docstring examples in every Python module under
`src/optiseed` except `gui/app.py`, which runs the Streamlit page on import.
Run `uv run pytest --no-cov tests/test_module_doctests.py` to check just these
examples. Each docstring starts with its defining module's globals. Import
any other names it needs in the example itself.

The gate also runs Sphinx's doctest builder on the manual, including the
docstrings rendered by autodoc. Sphinx provides `np` and the public names
from `optiseed.api` through `doctest_global_setup` in `docs/conf.py`.

Coverage thresholds: at least 95% branch coverage for the library outside
`gui/`, and at least 90% for `gui/`. `gui/app.py` (the Streamlit page itself)
is excluded from measurement; its logic lives in `gui/state.py`, and the page
is driven end to end by `streamlit.testing.v1.AppTest` in `tests/test_gui_app.py`.

The `gui` extra supports Streamlit 1.56 or newer at run time, but the GUI test
suite needs Streamlit 1.67 or newer (`AppTest.data_editor` first appears in
1.67). The locked environment satisfies both.

`AppTest` runs the page without a browser. `tests/test_gui_browser.py` covers
what only a browser shows (a tab click during a computation, labels the
browser sends back during quick language changes, the Back button) by
driving `optiseed-gui` in headless Chromium. Playwright is not a project
dependency, so these tests are skipped unless you opt in; run them after
changing the GUI's reruns, widget state, or language handling:

```console
uv run --with playwright playwright install chromium
OPTISEED_BROWSER_TESTS=1 uv run --with playwright pytest -m browser --no-cov tests/test_gui_browser.py
```

The clean-install checks build the wheel and sdist and install each into a new
virtual environment without extras, and check that the installed package
contains the bundled manual:

```console
uv run python -m build
OPTISEED_TEST_ARTIFACT_DIRECTORY=dist uv run pytest -m package_artifact --no-cov
```

## Documentation

Build both the English and Japanese Sphinx manuals locally from the repository
root:

```console
scripts/build-docs.sh
```

This renders English into `docs/_build/html` and Japanese into
`docs/_build/html/ja` with `-W --keep-going` (extra flags such as `-E -a` are
forwarded to `sphinx-build`).

`optiseed-gui` serves `docs/_build/html` of the source checkout, so an
editable install links the manual from the GUI once it has been built (set
`OPTISEED_DOCS_DIR` to serve another directory).

### Translation workflow

The English reStructuredText files under `docs/` are the single source of
truth. Japanese translations live in gettext catalogs under
`docs/locale/ja/LC_MESSAGES/*.po` (compiled `.mo` files are generated at build
time and ignored by Git). Follow the terminology and style conventions in
[`devdocs/i18n-glossary.md`](devdocs/i18n-glossary.md).

1. Refresh the `.po` catalogs from the current `.rst` sources:

   ```console
   uv run python scripts/check-translations.py --update
   ```

   The updater writes a fixed header and unwrapped messages, so running it
   without source changes leaves the catalogs unchanged.

2. Edit the updated `docs/locale/ja/LC_MESSAGES/*.po` files. Keep Sphinx
   cross-references, code literals, method names (`Sobol'`, `LHS`, `GFP`,
   `MaxPro`, `Best Candidate`), and schema/column names intact.
3. Build both languages and verify there are no warnings:

   ```console
   scripts/build-docs.sh
   ```

4. Run the translation check (also executed by `scripts/check.sh` and CI). It
   rejects missing, extra, untranslated (including whitespace-only), fuzzy
   and obsolete entries, as well as `msgctxt` and plural entries, which the
   Sphinx catalogs do not use:

   ```console
   uv run python scripts/check-translations.py
   ```

Wheels bundle the rendered manual as `optiseed/_docs`. The Hatchling build
hook `hatch_build.py` runs for every non-editable wheel build (including a
wheel built from the sdist, which contains `docs/` and `hatch_build.py`): it
copies `docs/`, `src/` and `pyproject.toml` to a temporary directory, renders
the HTML with `sphinx -W --keep-going`, and includes the output. Its build
dependencies are listed under `[tool.hatch.build.targets.wheel.hooks.custom]`
in `pyproject.toml`; keep them in line with the runtime dependencies and the
`docs` group. A documentation warning therefore also fails the wheel build.
Editable installs (`uv sync`) skip the hook. `hatchling` is in the `dev`
group so that mypy can type-check the hook.

`optiseed-gui` serves the manual from the file system on `127.0.0.1` only. It
does not list directories and does not follow symbolic links out of the
served directory. When optiseed is imported from a zip archive (a zipapp or
a zipped `sys.path` entry), the bundled `optiseed/_docs` is not a directory
on the file system, so the GUI treats the manual as unavailable; set
`OPTISEED_DOCS_DIR` to a rendered manual in that case.

## Recapturing GUI screenshots

The manual (`docs/gui.rst`) and the README show screenshots of the GUI from
`docs/_static/gui/`. Recapture them after every visible change of the GUI
(layout, labels, charts, colours), and look at each image before committing
it. From the repository root:

```console
uv sync --all-groups --all-extras --locked
scripts/build-docs.sh
uv run --with playwright playwright install chromium
uv run --with playwright --with pillow python devdocs/capture_gui_screenshots.py
```

`devdocs/capture_gui_screenshots.py` starts `optiseed-gui` headless on a free
local port and drives it with Playwright; Playwright and Pillow are not
project dependencies and come from `uv run --with` for that run only. The
manual must be built first so that the documentation links appear. The inputs are fixed: the space
`temperature` 20-80, `pressure` 1-5, `time` 10-60, seed 42, 30 MaxPro points
(**Generate**) and all methods (**Compare methods**), 14 MaxPro points added
to 6 fixed existing points (**Augment**), and 15 points selected by MaxPro
from 150 candidates generated with seed 42 in the region
`temperature + 10 * pressure <= 100` (**Select**, **Generate in the space**). The light theme, a 1600-pixel-wide window and device scale
factor 2 are used, and each image is clipped to the inputs and the first
chart and reduced to 256 colours. The script writes `generate.png`,
`compare.png`, `augment.png` and `select.png` in English and
`generate.ja.png`, `compare.ja.png`, `augment.ja.png` and `select.ja.png` in
Japanese (opened with `?lang=ja` and the `ja-JP` browser locale), overwriting
the previous ones, and stops with an error when the page shows an exception
or an error message. Widget labels come from the GUI's message catalogs, so
the script follows label changes in either language. `--language en` or
`--language ja` captures one language only. The Japanese manual shows the
`.ja.png` images through Sphinx's `figure_language_filename`; the English
manual and the README show the English ones. Keep each image below about
300 KB. Apart from the `compare` images, which show measured timings and so
differ in their timing column each time, the images are byte-identical
between captures; commit the `compare` images only when the GUI changed.

## Dependency audit

```console
scripts/check-dependencies.sh
```

This exports every locked dependency group and extra and audits them with
`pip-audit`.

## CI

`.github/workflows/ci.yml` runs on pull requests and on pushes to `main`:

- `test`: Ubuntu with Python 3.12, 3.13 and 3.14, and Windows with
  Python 3.13. Coverage thresholds are enforced on Ubuntu / Python 3.14 only.
  `UV_PYTHON` forces the matrix Python over `.python-version`, and the job
  fails if the interpreter in use does not match.
- `test-macos`: the same tests on macOS with Python 3.13. Not required for merging.
- `lint`, `format`, `typecheck`, `docs` (HTML with `-W` and doctest).
- `package-wheel` and `package-sdist`: build one distribution each and verify a
  clean installation without extras.
- `CI gate`: succeeds only when every job above except `test-macos` succeeded.

GitHub often cancels the macOS job because no runner is available. That is not a
test failure and does not block merging. A release needs the job to succeed on
`main`, so rerun it there.

## Releases

1. Update the version in `pyproject.toml` and `src/optiseed/__init__.py`, run
   `uv lock`, and update the wheel file names in `README.md`, `README.ja.md`, and
   `docs/getting-started.rst`. Add the version to `tests/test_release_notes.py`.
2. Move the `CHANGELOG.md` Unreleased entries under
   `## [<version>] - YYYY-MM-DD`. GitHub Release notes come from the body of this
   section, so make sure it exists exactly once, is dated, and has an entry for
   every user-visible change since the last tag
   (`git log --oneline v<last>..origin/main`). Start it with a short summary that
   says whether defaults, fixed-seed points, or file formats change. Check those
   statements by comparing results with the last tag.
3. Merge that change to `main` through a pull request.
4. Wait until `CI gate` and `Test (macos-latest, Python 3.13)` succeed for the
   merge commit on `main` (`gh run list --commit` needs the full SHA). Tag that
   commit with `git tag -a v<version> <sha> -m "optiseed <version>"` and push the tag.
5. When `release.yml` finishes, confirm that the GitHub Release has the wheel,
   the sdist, and the changelog section as its notes.

`release.yml` refuses tags whose commit is not on `main` or has no successful
`CI gate` or macOS test, checks that the tag, `pyproject.toml`, and
`optiseed.__version__` agree, reruns the gates, builds the distributions, verifies clean installs,
and publishes a GitHub Release.
