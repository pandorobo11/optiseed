"""Conversion of GUI widget values into :func:`optiseed.api.sample` arguments.

The Streamlit page (:mod:`optiseed.gui.app`) only collects raw widget values
and displays results; everything that can be decided without Streamlit lives
here as plain functions so that it can be tested directly. This module uses
the library only through :mod:`optiseed.api` and does not import Streamlit.

Examples
--------
>>> request = build_request(
...     n_samples=4,
...     bounds_text="width, 0, 10\\nangle, -5, 5",
...     method="lhs",
...     config_values={"optimization": None, "scramble": True},
...     seed_text="42",
... )
>>> request.space.names, request.seed
(('width', 'angle'), 42)
>>> request.run().points.shape
(4, 2)
"""

from __future__ import annotations

import dataclasses
import re
import tempfile
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np

from optiseed import api

SEED_LIMIT: Final[int] = 2**63
"""Exclusive upper bound of a seed accepted by :func:`optiseed.api.sample`."""

DEFAULT_N_SAMPLES: Final[int] = 16
"""Initial value of the number-of-points widget."""

DEFAULT_BOUNDS_TEXT: Final[str] = "x0, 0.0, 1.0\nx1, 0.0, 1.0"
"""Initial value of the bounds text area (one dimension per line)."""

ConfigValue = bool | int | str | None
"""Value of one config field as produced by a widget."""

FieldKind = Literal["bool", "int", "choice"]
"""Widget kind used for a config field."""

_DIGITS = re.compile(r"[0-9]+")


def parse_seed(text: str) -> int | None:
    """Convert the seed text input into a seed for :func:`optiseed.api.sample`.

    The seed is entered as text rather than as a number widget because the
    browser cannot represent integers above ``2**53 - 1`` exactly, while
    effective seeds go up to ``2**63 - 1``.

    Parameters
    ----------
    text : str
        Decimal digits, optionally surrounded by whitespace. Blank text means
        "draw a fresh seed".

    Returns
    -------
    int or None
        The seed, or ``None`` for blank text.

    Raises
    ------
    ValueError
        If ``text`` is not a decimal integer with ``0 <= seed < 2**63``.

    Examples
    --------
    >>> parse_seed("  ") is None
    True
    >>> parse_seed("9223372036854775807")
    9223372036854775807
    >>> parse_seed("-1")
    Traceback (most recent call last):
    ...
    ValueError: expected the seed to be blank or a decimal integer, got '-1'
    """
    stripped = text.strip()
    if not stripped:
        return None
    if _DIGITS.fullmatch(stripped) is None:
        raise ValueError(
            f"expected the seed to be blank or a decimal integer, got {text!r}"
        )
    seed = int(stripped)
    if seed >= SEED_LIMIT:
        raise ValueError(f"expected the seed to be below 2**63, got {seed}")
    return seed


def parse_space(text: str) -> api.Space:
    """Convert the bounds text area into a :class:`~optiseed.api.Space`.

    Parameters
    ----------
    text : str
        One dimension per non-blank line, either ``lower, upper`` or
        ``name, lower, upper``. Either every line has a name or none has;
        without names, ``x0, x1, ...`` are used.

    Returns
    -------
    Space
        The validated space.

    Raises
    ------
    ValueError
        If a line is malformed, a bound is not a number, names are given for
        only some lines, or the bounds or names are invalid for a space.

    Examples
    --------
    >>> parse_space("0, 1\\n-5, 5").bounds.tolist()
    [[0.0, 1.0], [-5.0, 5.0]]
    >>> parse_space("width, 0, 10\\nangle, -90, 90").names
    ('width', 'angle')
    """
    names: list[str] = []
    bounds: list[tuple[float, float]] = []
    rows = [
        (number, line)
        for number, line in enumerate(text.splitlines(), 1)
        if line.strip()
    ]
    if not rows:
        raise ValueError("expected at least one line of bounds, got none")
    for number, line in rows:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            names.append(parts[0])
            parts = parts[1:]
        elif len(parts) != 2:
            raise ValueError(
                f"line {number}: expected 'lower, upper' or 'name, lower, upper', "
                f"got {line!r}"
            )
        bounds.append((_parse_bound(parts[0], number), _parse_bound(parts[1], number)))
    if names and len(names) != len(bounds):
        raise ValueError(
            "expected a name on every line or on none, got names on "
            f"{len(names)} of {len(bounds)} lines"
        )
    return api.Space(np.array(bounds, dtype=np.float64), tuple(names))


def _parse_bound(text: str, line: int) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"line {line}: expected a number, got {text!r}") from None


def parse_method(method: str) -> api.Method:
    """Return ``method`` if it is a method name of :func:`optiseed.api.list_methods`.

    Parameters
    ----------
    method : str
        Selected method name.

    Returns
    -------
    Method
        The validated method name.

    Raises
    ------
    ValueError
        If ``method`` is unknown.

    Examples
    --------
    >>> parse_method("maxpro")
    'maxpro'
    """
    for known in api.list_methods():
        if known == method:
            return known
    raise ValueError(f"unknown method {method!r}; expected one of {api.list_methods()}")


@dataclass(frozen=True)
class ConfigField:
    """Description of one config field and the widget that edits it.

    Parameters
    ----------
    name : str
        Field name of the config dataclass.
    kind : {"bool", "int", "choice"}
        ``"bool"`` for a checkbox, ``"int"`` for a positive integer input, and
        ``"choice"`` for a selection among :attr:`choices`.
    default : bool, int, str or None
        Default value of the field.
    choices : tuple, optional
        Allowed values of a ``"choice"`` field; empty for other kinds.

    Examples
    --------
    >>> field = config_fields("lhs")[0]
    >>> field.name, field.kind, field.choices
    ('optimization', 'choice', ('random-cd', None))
    >>> field.labels
    ('random-cd', 'None')
    >>> field.choice_from_label("None") is None
    True
    """

    name: str
    kind: FieldKind
    default: ConfigValue
    choices: tuple[ConfigValue, ...] = ()

    @property
    def labels(self) -> tuple[str, ...]:
        """Display labels of :attr:`choices`.

        Returns
        -------
        tuple of str
            ``str(choice)`` for each choice, in order.
        """
        return tuple(str(choice) for choice in self.choices)

    @property
    def default_label(self) -> str:
        """Display label of :attr:`default` for a ``"choice"`` field.

        Returns
        -------
        str
            ``str(default)``.
        """
        return str(self.default)

    def choice_from_label(self, label: str) -> ConfigValue:
        """Return the choice displayed as ``label``.

        Parameters
        ----------
        label : str
            One of :attr:`labels`.

        Returns
        -------
        bool, int, str or None
            The corresponding entry of :attr:`choices`.

        Raises
        ------
        ValueError
            If ``label`` is not one of :attr:`labels`.
        """
        for choice, known in zip(self.choices, self.labels, strict=True):
            if known == label:
                return choice
        raise ValueError(
            f"unknown choice {label!r} for {self.name!r}; expected one of "
            f"{list(self.labels)}"
        )


def config_fields(method: str) -> tuple[ConfigField, ...]:
    """Describe the config fields of ``method`` from its default config.

    Parameters
    ----------
    method : str
        Method name.

    Returns
    -------
    tuple of ConfigField
        One entry per field of the method's config dataclass, in field order,
        with the defaults of :func:`optiseed.api.make_config`.

    Raises
    ------
    ValueError
        If ``method`` is unknown.

    Examples
    --------
    >>> [(f.name, f.kind, f.default) for f in config_fields("maxpro")]
    [('swap_iterations', 'int', 1000), ('continuous', 'bool', True), ('max_iterations', 'int', 200)]
    """  # noqa: E501
    default = api.make_config(parse_method(method))
    hints = typing.get_type_hints(type(default))
    fields: list[ConfigField] = []
    for field in dataclasses.fields(default):
        value = getattr(default, field.name)
        hint = hints[field.name]
        if hint is bool:
            fields.append(ConfigField(field.name, "bool", value))
        elif hint is int:
            fields.append(ConfigField(field.name, "int", value))
        else:
            fields.append(
                ConfigField(field.name, "choice", value, _literal_choices(hint))
            )
    return tuple(fields)


def _literal_choices(hint: object) -> tuple[ConfigValue, ...]:
    """Return the values allowed by a ``Literal[...]`` or ``Literal[...] | None``."""
    if typing.get_origin(hint) is Literal:
        return tuple(typing.get_args(hint))
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        choices: list[ConfigValue] = []
        for arg in typing.get_args(hint):
            if arg is type(None):
                choices.append(None)
            else:
                choices.extend(_literal_choices(arg))
        return tuple(choices)
    raise RuntimeError(f"unsupported config field type {hint!r} in the GUI")


def build_config(method: str, values: Mapping[str, object]) -> api.Config:
    """Build the config of ``method`` from widget values.

    Parameters
    ----------
    method : str
        Method name.
    values : Mapping of str to object
        Field values; omitted fields keep their defaults.

    Returns
    -------
    Config
        The validated config dataclass of ``method``.

    Raises
    ------
    ValueError
        If the method is unknown, a field does not belong to the method's
        config, or a value is invalid.

    Examples
    --------
    >>> build_config("gfp", {"candidate_ratio": 3})
    GFPConfig(candidate_ratio=3)
    """
    return api.make_config(parse_method(method), **values)


@dataclass(frozen=True)
class SampleRequest:
    """Validated arguments of one :func:`optiseed.api.sample` call.

    Parameters
    ----------
    n_samples : int
        Number of points.
    space : Space
        Search space.
    method : Method
        Sampling method.
    config : Config
        Config of ``method``.
    seed : int or None
        Seed, or ``None`` to draw one.

    Examples
    --------
    >>> request = SampleRequest(2, api.Space([[0.0, 1.0]]), "sobol",
    ...                         api.SobolConfig(), 0)
    >>> request.run() == api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    True
    """

    n_samples: int
    space: api.Space
    method: api.Method
    config: api.Config
    seed: int | None

    def run(self) -> api.Design:
        """Generate the design with :func:`optiseed.api.sample`.

        Returns
        -------
        Design
            The generated design.

        Raises
        ------
        ValueError
            If :func:`optiseed.api.sample` rejects the arguments.
        """
        return api.sample(
            self.n_samples,
            self.space,
            self.method,
            config=self.config,
            seed=self.seed,
        )


def build_request(
    *,
    n_samples: int,
    bounds_text: str,
    method: str,
    config_values: Mapping[str, object],
    seed_text: str,
) -> SampleRequest:
    """Convert all widget values into a :class:`SampleRequest`.

    Parameters
    ----------
    n_samples : int
        Value of the number-of-points widget.
    bounds_text : str
        Value of the bounds text area; see :func:`parse_space`.
    method : str
        Selected method name.
    config_values : Mapping of str to object
        Values of the config widgets; see :func:`build_config`.
    seed_text : str
        Value of the seed text input; see :func:`parse_seed`.

    Returns
    -------
    SampleRequest
        The validated arguments.

    Raises
    ------
    ValueError
        If any value is invalid.

    Examples
    --------
    >>> request = build_request(n_samples=8, bounds_text="0, 1", method="sobol",
    ...                         config_values={}, seed_text="")
    >>> request.config, request.seed is None
    (SobolConfig(scramble=True), True)
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise ValueError(
            f"expected the number of points to be an int, got {n_samples!r}"
        )
    if n_samples < 1:
        raise ValueError(f"expected the number of points to be >= 1, got {n_samples}")
    return SampleRequest(
        n_samples=n_samples,
        space=parse_space(bounds_text),
        method=parse_method(method),
        config=build_config(method, config_values),
        seed=parse_seed(seed_text),
    )


def points_table(design: api.Design) -> dict[str, list[float]]:
    """Return the points as columns keyed by dimension name, for display.

    Parameters
    ----------
    design : Design
        Generated design.

    Returns
    -------
    dict of str to list of float
        ``{name: column}`` in dimension order.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]], ("a",)), "lhs",
    ...                     config=api.LHSConfig(scramble=False), seed=0)
    >>> sorted(points_table(design)["a"])
    [0.25, 0.75]
    """
    return {
        name: design.points[:, column].tolist()
        for column, name in enumerate(design.space.names)
    }


def report_table(report: api.QualityReport) -> dict[str, list[str]]:
    """Return the quality report as two columns of text, for display.

    Parameters
    ----------
    report : QualityReport
        Report from :func:`optiseed.api.evaluate`.

    Returns
    -------
    dict of str to list of str
        ``{"metric": [...], "value": [...]}``; values are formatted with
        ``repr`` and undefined metrics are shown as ``None``.

    Examples
    --------
    >>> report = api.evaluate_points([[0.0], [1.0]], space=api.Space([[0.0, 1.0]]))
    >>> table = report_table(report)
    >>> table["metric"][3], table["value"][3]
    ('min_distance', '1.0')
    """
    names = [field.name for field in dataclasses.fields(report)]
    return {
        "metric": names,
        "value": [repr(getattr(report, name)) for name in names],
    }


def design_json(design: api.Design) -> bytes:
    """Serialize a design exactly as :func:`optiseed.api.save_design` writes it.

    Parameters
    ----------
    design : Design
        Design to serialize.

    Returns
    -------
    bytes
        UTF-8 JSON (schema version 1), for a download button.

    Examples
    --------
    >>> design = api.sample(2, api.Space([[0.0, 1.0]]), "sobol", seed=0)
    >>> design_json(design).startswith(b"{")
    True
    """
    return _via_file(lambda path: api.save_design(design, path), "design.json")


def points_csv(design: api.Design) -> bytes:
    """Serialize the points exactly as :func:`optiseed.api.save_points` writes them.

    Parameters
    ----------
    design : Design
        Design whose points to serialize.

    Returns
    -------
    bytes
        UTF-8 CSV with a header row of dimension names, for a download button.

    Examples
    --------
    >>> design = api.sample(1, api.Space([[0.0, 1.0]], ("a",)), "lhs",
    ...                     config=api.LHSConfig(scramble=False), seed=0)
    >>> points_csv(design)
    b'a\\n0.5\\n'
    """
    return _via_file(
        lambda path: api.save_points(design.points, path, space=design.space),
        "points.csv",
    )


def _via_file(write: Callable[[Path], None], name: str) -> bytes:
    """Run a path-based ``api`` writer in a temporary directory and return bytes.

    The public API writes files by path only; reusing it keeps the downloads
    byte-identical to the CLI output without adding in-memory variants to
    the public API.
    """
    with tempfile.TemporaryDirectory(prefix="optiseed-gui-") as directory:
        path = Path(directory) / name
        write(path)
        return path.read_bytes()
