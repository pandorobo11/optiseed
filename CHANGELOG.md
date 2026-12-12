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
- GUI distribution charts: a scatter-plot matrix of up to six selected
  dimensions with per-dimension histograms on the diagonal, binned exactly in
  Python (`n_samples` strata, one point per bin for a Latin hypercube, while
  each bin is at least two pixels wide; otherwise coarser bins plus a table
  of strata occupancy), a switch between real and unit-cube coordinates, a
  scatter display budget of about 30,000 marks (an evenly spaced subset per
  role, with a "showing m of n points" caption), and a histogram of exact
  nearest-neighbour distances (k-d tree). They replace the scatter plot of
  two selectable dimensions.

### Changed

- Reboot the project: remove the previous prototype and start a numpy/scipy
  only package with locked tooling, CI, and release workflows.
- README describes the final API, CLI, GUI, methods and metrics; its examples
  are executed by the test suite.
- Installation instructions in the README and the manual use the wheel
  attached to a GitHub release only; the `pip install ... @ git+https://...`
  examples and the repository link in the manual's header are removed.
