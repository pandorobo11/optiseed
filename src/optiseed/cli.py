"""Command-line interface: the ``optiseed`` console script.

Usage::

    optiseed sample --method METHOD --n N (--bounds JSON | --space FILE)
                    [--seed SEED] [--config JSON] --out PATH
    optiseed evaluate DESIGN.json
    optiseed evaluate POINTS.csv --space FILE
    optiseed methods

Formats:

``--bounds``
    A JSON list of ``[lower, upper]`` pairs, one per dimension, for example
    ``'[[0, 1], [-5, 5]]'``. Dimension names default to ``x0, x1, ...``.
``--space``
    Path of a JSON file holding an object with ``"bounds"`` (as for
    ``--bounds``) and optionally ``"names"`` (a list of strings), for example
    ``{"bounds": [[0, 1], [-5, 5]], "names": ["width", "angle"]}``.
``--config``
    A JSON object with fields of the method's config, for example
    ``'{"candidate_ratio": 20}'`` for ``gfp``. Omitted fields keep their
    defaults; unknown fields are an error.
``--out``
    ``*.json`` writes the full design (points, space, method, config, seed and
    package versions); ``*.csv`` writes only the points, with a header row of
    dimension names. Any other suffix is an error.

``sample`` prints one summary line including the effective seed, so a CSV
output can be regenerated with ``--seed``. ``evaluate`` prints one
``name: value`` line per quality metric; floats are printed with ``repr`` and
metrics that are undefined for the input are printed as ``None``.

Exit status: 0 on success, 2 for command-line usage errors (reported by
:mod:`argparse`), and 1 for invalid input values or unreadable files, with a
message on standard error.

All work is delegated to :mod:`optiseed.api`; this module only parses
arguments, reads the small JSON inputs above and formats the output.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from optiseed import api

_PROG = "optiseed"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``optiseed`` command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name; ``None`` uses ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status: 0 on success and 1 for invalid input values or
        unreadable files. Usage errors exit with status 2 via
        :class:`SystemExit` raised by :mod:`argparse`.

    Examples
    --------
    >>> main(["methods"])
    sobol
    lhs
    gfp
    best-candidate
    maxpro
    0
    """
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "sample":
            _sample(args)
        elif args.command == "evaluate":
            _evaluate(args)
        else:
            _methods()
    except (ValueError, OSError) as error:
        print(f"{_PROG}: error: {error}", file=sys.stderr)
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Generate and evaluate space-filling initial designs.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sample = commands.add_parser(
        "sample",
        help="generate a design",
        description="Generate a design and write it to a JSON or CSV file.",
    )
    sample.add_argument(
        "--method", required=True, choices=api.list_methods(), help="sampling method"
    )
    sample.add_argument(
        "--n", required=True, type=int, metavar="N", help="number of points"
    )
    space = sample.add_mutually_exclusive_group(required=True)
    space.add_argument(
        "--bounds",
        metavar="JSON",
        help="JSON list of [lower, upper] pairs, e.g. '[[0, 1], [-5, 5]]'",
    )
    space.add_argument(
        "--space",
        type=Path,
        metavar="FILE",
        help='JSON file with {"bounds": [[lower, upper], ...], "names": [...]}',
    )
    sample.add_argument(
        "--seed",
        type=int,
        help="seed with 0 <= seed < 2**63 (default: drawn from OS entropy)",
    )
    sample.add_argument(
        "--config",
        metavar="JSON",
        help="JSON object of config fields, e.g. '{\"candidate_ratio\": 20}'",
    )
    sample.add_argument(
        "--out",
        required=True,
        type=Path,
        metavar="PATH",
        help="output file: *.json for the design, *.csv for the points only",
    )

    evaluate = commands.add_parser(
        "evaluate",
        help="print quality metrics of a design",
        description=(
            "Print quality metrics of a design JSON file, or of a points CSV "
            "file together with --space."
        ),
    )
    evaluate.add_argument(
        "path", type=Path, metavar="PATH", help="design *.json or points *.csv"
    )
    evaluate.add_argument(
        "--space",
        type=Path,
        metavar="FILE",
        help="space JSON file (required for CSV input)",
    )

    commands.add_parser(
        "methods",
        help="list sampling methods",
        description="List the sampling methods, one per line.",
    )
    return parser


def _sample(args: argparse.Namespace) -> None:
    out: Path = args.out
    suffix = out.suffix.lower()
    if suffix not in (".json", ".csv"):
        raise ValueError(f"expected --out to end with .json or .csv, got {str(out)!r}")
    if args.bounds is not None:
        space = api.Space(_parse_json(args.bounds, "--bounds"))
    else:
        space = _read_space(args.space)
    config = None
    if args.config is not None:
        values = _parse_json(args.config, "--config")
        if not isinstance(values, dict):
            raise ValueError(
                f"expected --config to be a JSON object, got {args.config!r}"
            )
        config = api.make_config(args.method, **values)
    design = api.sample(args.n, space, args.method, config=config, seed=args.seed)
    if suffix == ".json":
        api.save_design(design, out)
    else:
        api.save_points(design.points, out, space=space)
    print(
        f"wrote {design.n_samples} points ({design.method}, n_dim="
        f"{space.n_dim}, seed={design.seed}) to {_printable(str(out))}"
    )


def _evaluate(args: argparse.Namespace) -> None:
    path: Path = args.path
    suffix = path.suffix.lower()
    if suffix == ".json":
        if args.space is not None:
            raise ValueError(
                "--space is only used with CSV input; a design JSON file "
                "contains its space"
            )
        report = api.evaluate(api.load_design(path))
    elif suffix == ".csv":
        if args.space is None:
            raise ValueError("--space is required to evaluate a CSV file")
        space = _read_space(args.space)
        report = api.evaluate_points(api.load_points(path, space=space), space=space)
    else:
        raise ValueError(f"expected a .json or .csv file, got {str(path)!r}")
    for name in (
        "n_samples",
        "n_dim",
        "centered_discrepancy",
        "min_distance",
        "covering_radius",
        "projection_2d_min_distance",
        "maxpro_criterion",
    ):
        print(f"{name}: {getattr(report, name)!r}")


def _methods() -> None:
    for method in api.list_methods():
        print(method)


def _printable(text: str) -> str:
    """Escape characters that stdout cannot encode (e.g. a cp1252 console)."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, "backslashreplace").decode(encoding)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _parse_json(text: str, option: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except ValueError as error:
        raise ValueError(f"invalid JSON in {option}: {error}") from error


def _read_space(path: Path) -> api.Space:
    with open(path, encoding="utf-8") as stream:
        text = stream.read()
    data = _parse_json(text, f"--space file {str(path)!r}")
    if not isinstance(data, dict):
        raise ValueError(
            f"expected the --space file {str(path)!r} to hold a JSON object, "
            f"got {type(data).__name__}"
        )
    unknown = sorted(set(data) - {"bounds", "names"})
    if "bounds" not in data or unknown:
        raise ValueError(
            f"expected the --space file {str(path)!r} to have key 'bounds' and "
            f"optionally 'names', got keys {sorted(data)}"
        )
    names = data.get("names", [])
    if not isinstance(names, list):
        raise ValueError(
            f"expected 'names' in the --space file {str(path)!r} to be a list, "
            f"got {type(names).__name__}"
        )
    return api.Space(data["bounds"], tuple(names))


if __name__ == "__main__":
    sys.exit(main())
