"""JSON files holding a :class:`~optiseed.core.design.Design`."""

from __future__ import annotations

import json
from os import PathLike
from typing import Any, NoReturn

from optiseed.core.design import Design


def write_design(design: Design, path: str | PathLike[str]) -> None:
    """Write ``design`` to ``path`` as UTF-8 JSON (schema version 1).

    Parameters
    ----------
    design : Design
        The design to write.
    path : str or os.PathLike
        Destination file; it is overwritten if it exists.

    Raises
    ------
    ValueError
        If ``design`` is not a :class:`~optiseed.core.design.Design`.
    OSError
        If the file cannot be written.

    Notes
    -----
    Floats are written by :mod:`json`, which uses the shortest representation
    that round-trips, so :func:`read_design` restores the points bit for bit.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from optiseed.core.config import SobolConfig
    >>> from optiseed.core.space import Space
    >>> design = Design(
    ...     points=[[0.1, 2.5]],
    ...     space=Space([[0.0, 1.0], [0.0, 4.0]]),
    ...     method="sobol",
    ...     config=SobolConfig(),
    ...     seed=0,
    ...     versions={"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
    ... )
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "design.json"
    ...     write_design(design, path)
    ...     read_design(path) == design
    True
    """
    if not isinstance(design, Design):
        raise ValueError(f"expected a Design, got {type(design).__name__}")
    text = json.dumps(design.to_dict(), indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(text + "\n")


def read_design(path: str | PathLike[str]) -> Design:
    """Read a design written by :func:`write_design`.

    Parameters
    ----------
    path : str or os.PathLike
        JSON file in the schema version 1 layout.

    Returns
    -------
    Design
        The restored design; its points equal the written ones bit for bit.

    Raises
    ------
    ValueError
        If the file is not valid JSON (``NaN``/``Infinity`` literals and
        duplicate keys are rejected) or does not describe a valid design; see
        :meth:`optiseed.core.design.Design.from_dict`.
    OSError
        If the file cannot be read.

    Examples
    --------
    See :func:`write_design`.
    """
    with open(path, encoding="utf-8") as stream:
        text = stream.read()
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ValueError as error:
        raise ValueError(f"invalid JSON in {str(path)!r}: {error}") from error
    try:
        return Design.from_dict(data)
    except ValueError as error:
        raise ValueError(f"invalid design in {str(path)!r}: {error}") from error


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"non-finite number {name} is not allowed")
