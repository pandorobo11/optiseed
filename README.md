# optiseed

Space-filling initial designs (seeds) for optimization algorithms such as
Bayesian optimization, CMA-ES, and genetic algorithms.

> **Status:** the project is being rebuilt. The roadmap is in
> [`devdocs/plan.md`](devdocs/plan.md); the public API described there is not
> available yet.

## Planned features

- Sampling methods: Sobol, Latin hypercube (optionally `random-cd` optimized),
  greedy farthest point, Best Candidate, and MaxPro.
- Quality metrics: centered discrepancy, minimum pairwise distance, minimum
  distance over 2-D projections, and the MaxPro criterion.
- Reproducible designs saved as JSON (method, configuration, seed, versions)
  and point sets as CSV.
- Three interfaces over one API: Python (`optiseed.api`), a CLI (`optiseed`),
  and an optional Streamlit GUI (`optiseed[gui]`).

## Requirements

Python 3.12 or newer. Runtime dependencies are `numpy` and `scipy` only.

## Development

```console
uv sync --all-groups --all-extras --locked
scripts/check.sh
```

See [`DEVELOPMENT.md`](DEVELOPMENT.md) for the full workflow.

## License

MIT
