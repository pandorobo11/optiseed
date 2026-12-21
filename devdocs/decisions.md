# Settled decisions

Options that were considered and rejected, with the reason. Read this before
proposing a method, metric, option, or GUI layout. Reopen a decision only with
new evidence, and update this file when one changes.

## Library

- **No command-line interface** (removed in 0.2.0). People use the GUI; scripts
  and AI agents use the Python API. A CLI would need Python anyway and would
  double the documentation and test work for every feature.
- **No maximin LHS (ESE) or scrambled Halton.** Their roles overlap with
  `maxpro`, `gfp`, and `best-candidate`, and with `sobol`.
- **No quantization or hybrid selection criterion.** `maxpro` already avoids the
  boundary bias of `maximin`. See
  [`research/interior-criterion.md`](research/interior-criterion.md).
- **No per-parameter distance weights and no conditional parameters.** There is
  little need for them, and conditional parameters are complex.
- **A categorical or boolean mismatch keeps distance 1.** Repeated numeric values
  are handled by the scoring rule instead. See
  [`research/categorical-distance.md`](research/categorical-distance.md).
- **No separate user-facing multi-seed benchmark.** The repeats in the GUI's
  Compare methods tab cover that use.
- **One JSON schema for every space.** Older formats are read but not written.
- **Constraint syntax hints come from a small fixed table.** A hint states a
  grammar fact about the symbol the parser reports and never guesses what the
  user meant; every other mistake gets one general message. Do not grow the
  table.
- **Equality constraints target mixtures and ordinary unit conversions.** Inputs
  that rounding pushes off the equality raise `ValueError`; the wider fallback
  search was removed on purpose.

## GUI

- **The parameter table stays in the sidebar.** In the main area it took too much
  height, and the GUI is mostly used on wide screens.
- **Unused cells show Streamlit's grey `None`.** `-` was hard to read, and a blank
  cell looked as if it had to be filled in.
- **Levels are typed as comma-separated text only**: no JSON and no separate
  editor for each row.
- **No text mode for the parameter table.** Pasting from a spreadsheet and
  loading a JSON file cover its use.
