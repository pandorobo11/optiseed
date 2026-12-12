# Changelog

All notable changes to this project are documented in this file. The project
uses Semantic Versioning, including during the pre-1.0 period.

## [Unreleased]

### Added

- Public API in `optiseed.api` (re-exported from `optiseed`): `sample`,
  `evaluate`, `evaluate_points`, `list_methods`, `make_config`, and JSON/CSV
  file functions `save_design`, `load_design`, `save_points`, `load_points`.
- `optiseed` command with `sample`, `evaluate` and `methods` subcommands.
- Optional Streamlit GUI (`optiseed-gui`, installed with `optiseed[gui]`) to
  generate a design, inspect its points and quality metrics, and download the
  design JSON and points CSV.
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

### Changed

- Reboot the project: remove the previous prototype and start a numpy/scipy
  only package with locked tooling, CI, and release workflows.
- README describes the final API, CLI, GUI, methods and metrics; its examples
  are executed by the test suite.
- Installation instructions in the README and the manual use the wheel
  attached to a GitHub release only; the `pip install ... @ git+https://...`
  examples and the repository link in the manual's header are removed.
