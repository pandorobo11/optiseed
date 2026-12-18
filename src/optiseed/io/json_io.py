"""JSON files holding a :class:`~optiseed.core.design.Design` or a space.

A space file holds a :class:`~optiseed.core.space.Space` as a JSON object with
the keys ``"bounds"`` and ``"names"`` or version 2 and ``"parameters"``.
"""

from __future__ import annotations

import json
from os import PathLike
from typing import Any, NoReturn

from optiseed.core.design import (
    MIXED_SCHEMA_VERSION,
    Design,
    _check_keys,
    _parameter_data,
    _read_parameters,
)
from optiseed.core.space import Space


def write_design(design: Design, path: str | PathLike[str]) -> None:
    """Write ``design`` to ``path`` as UTF-8 JSON (schema version 1 or 2).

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
    # newline="\n": the same bytes on every platform.
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")


def read_design(path: str | PathLike[str]) -> Design:
    """Read a design written by :func:`write_design`.

    Parameters
    ----------
    path : str or os.PathLike
        JSON file in the schema version 1 or 2 layout.

    Returns
    -------
    Design
        The restored design; its points equal the written ones bit for bit.

    Raises
    ------
    ValueError
        If the file is not UTF-8 text or not valid JSON (``NaN``/``Infinity``
        literals and duplicate keys are rejected) or does not describe a valid
        design; see
        :meth:`optiseed.core.design.Design.from_dict`.
    OSError
        If the file cannot be read.

    Examples
    --------
    See :func:`write_design`.
    """
    data = _read_json(path)
    try:
        return Design.from_dict(data)
    except ValueError as error:
        raise ValueError(f"invalid design in {str(path)!r}: {error}") from error


def write_space(space: Space, path: str | PathLike[str]) -> None:
    """Write ``space`` to ``path`` as a UTF-8 JSON object.

    Parameters
    ----------
    space : Space
        The space to write.
    path : str or os.PathLike
        Destination file; it is overwritten if it exists.

    Raises
    ------
    ValueError
        If ``space`` is not a :class:`~optiseed.core.space.Space`.
    OSError
        If the file cannot be written.

    Notes
    -----
    Mixed spaces and spaces with log scales use version 2 with a parameters list.
    A linear space has the keys ``"bounds"`` (a list of ``[lower, upper]`` pairs)
    and ``"names"``, the same layout as the ``"space"`` entry of a design file.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> space = Space([[0.0, 1.0], [-5.0, 5.0]], ("width", "angle"))
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "space.json"
    ...     write_space(space, path)
    ...     read_space(path) == space
    True
    """
    if not isinstance(space, Space):
        raise ValueError(f"expected a Space, got {type(space).__name__}")
    data = (
        {"schema_version": MIXED_SCHEMA_VERSION, "parameters": _parameter_data(space)}
        if space._uses_parameters
        else {"bounds": space.bounds.tolist(), "names": list(space.names)}
    )
    text = json.dumps(data, indent=2, allow_nan=False)
    # newline="\n": the same bytes on every platform.
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")


def read_space(path: str | PathLike[str]) -> Space:
    """Read a space file such as one written by :func:`write_space`.

    Parameters
    ----------
    path : str or os.PathLike
        Version 2 parameters or a JSON object with the key ``"bounds"`` (a list of
        ``[lower, upper]`` pairs) and optionally ``"names"`` (a list of
        strings, one per dimension).

    Returns
    -------
    Space
        The space; without ``"names"``, the names ``x0, x1, ...`` are used.

    Raises
    ------
    ValueError
        If the file is not UTF-8 text or not valid JSON (``NaN``/``Infinity``
        literals and duplicate keys are rejected), has other keys, or does
        not describe a valid space.
    OSError
        If the file cannot be read.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     path = pathlib.Path(directory) / "space.json"
    ...     _ = path.write_text('{"bounds": [[0, 1], [-5, 5]]}')
    ...     space = read_space(path)
    >>> space.names, space.bounds.tolist()
    (('x0', 'x1'), [[0.0, 1.0], [-5.0, 5.0]])
    """
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError(
            f"expected the space file {str(path)!r} to hold a JSON object, "
            f"got {type(data).__name__}"
        )
    if "schema_version" in data:
        version = data["schema_version"]
        if type(version) is not int or version != MIXED_SCHEMA_VERSION:
            raise ValueError(f"unsupported space schema_version {version!r}")
        _check_keys(data, frozenset({"schema_version", "parameters"}), "space")
        return _read_parameters(data["parameters"])
    unknown = sorted(set(data) - {"bounds", "names"})
    if "bounds" not in data or unknown:
        raise ValueError(
            f"expected the space file {str(path)!r} to have key 'bounds' and "
            f"optionally 'names', got keys {sorted(data)}"
        )
    names = data.get("names", [])
    if not isinstance(names, list):
        raise ValueError(
            f"expected 'names' in the space file {str(path)!r} to be a list, "
            f"got {type(names).__name__}"
        )
    try:
        return Space(data["bounds"], tuple(names))
    except ValueError as error:
        raise ValueError(f"invalid space in {str(path)!r}: {error}") from error


def _read_json(path: str | PathLike[str]) -> Any:
    with open(path, "rb") as stream:
        data = stream.read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"expected UTF-8 text in {str(path)!r}, got {error}") from None
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ValueError as error:
        raise ValueError(f"invalid JSON in {str(path)!r}: {error}") from error
    except RecursionError:
        raise ValueError(
            f"invalid JSON in {str(path)!r}: expected nesting that Python's "
            "json module can parse, got nesting too deep"
        ) from None


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"non-finite number {name} is not allowed")
