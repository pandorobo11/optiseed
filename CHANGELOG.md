# Changelog

All notable changes to this project are documented in this file. The project
uses Semantic Versioning, including during the pre-1.0 period.

## [Unreleased]

### Added

- Wheels bundle the rendered HTML manual (`optiseed/_docs`, built by the
  Hatchling hook `hatch_build.py`). `optiseed-gui` serves it on `127.0.0.1`
  while the app runs (or `OPTISEED_DOCS_DIR`, or a checkout's
  `docs/_build/html`), and the GUI links the manual's home page and the
  selected method's page and can show the manual in the page.

- Public API in `optiseed.api` (re-exported from `optiseed`): `sample`,
  `evaluate`, `evaluate_points`, `list_methods`, `make_config`, and JSON/CSV
  file functions `save_design`, `load_design`, `save_points`, `load_points`.
- `optiseed` command with `sample`, `evaluate` and `methods` subcommands.
- Optional Streamlit GUI (`optiseed-gui`, installed with `optiseed[gui]`,
  which requires Streamlit `>=1.56,<2`) to generate a design, inspect its
  points and quality metrics, and download the design JSON and points CSV.
- `api.save_space` and `api.load_space` write and read a space as a JSON
  object with `"bounds"` and `"names"` (the format of the CLI's `--space`
  option, which now uses `load_space`).
- GUI bounds editor: a table of `name`, `lower` and `upper` (the default),
  with the previous text format as an alternative mode, a quick fill of equal
  bounds for a given number of dimensions, and loading the space from an
  uploaded space or design JSON file.
- Sphinx manual: getting started, one page per method and for the quality
  metrics with references, reproducibility guarantees, CLI and GUI usage, and
  the API reference. Every function and class of `optiseed.api` has a doctest
  example, run by `sphinx-build -b doctest`.

- `covering_radius` quality metric (fill distance, Johnson, Moore &
  Ylvisaker, 1990) in `QualityReport`, the `optiseed evaluate` output and the
  GUI report: a deterministic lower-bound estimate of the largest distance
  from a point of the unit cube to its nearest design point, computed on a
  fixed probe set (a scrambled Sobol' sequence with a fixed scrambling seed
  that no optiseed seed reproduces, plus cube corners up to ten dimensions).

### Changed

- The CLI's `--space` file is read by `api.load_space`. Its errors name the
  file by its path (for example `invalid JSON in '<path>'` or
  `invalid space in '<path>'`, previously `--space file '<path>'`),
  `NaN`/`Infinity` literals in the JSON are now rejected (duplicate keys were
  already rejected), a JSON nesting too deep to parse is reported as invalid
  JSON instead of a `RecursionError`, and a file that is not UTF-8 gives `expected UTF-8 text in '<path>'` instead of a
  raw codec error. Design files read by `api.load_design` report non-UTF-8
  content the same way.
- `Space` rejects names that cannot be encoded as UTF-8 (such as unpaired
  surrogates); such names broke UTF-8 output such as the points CSV and the
  GUI table.
- Reboot the project: remove the previous prototype and start a numpy/scipy
  only package with locked tooling, CI, and release workflows.
- README describes the final API, CLI, GUI, methods and metrics; its examples
  are executed by the test suite.
- Installation instructions in the README and the manual use the wheel
  attached to a GitHub release only; the `pip install ... @ git+https://...`
  examples and the repository link in the manual's header are removed.
