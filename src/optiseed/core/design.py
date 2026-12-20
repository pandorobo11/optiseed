"""Generated designs, their JSON-compatible form, and quality reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from optiseed.core.config import (
    AUGMENT_METHODS,
    Config,
    Method,
    config_from_dict,
    config_to_dict,
    resolve_config_for_size,
    validate_config,
    validate_method,
)
from optiseed.core.rng import RNG_NAME
from optiseed.core.space import (
    Boolean,
    Categorical,
    Continuous,
    Discrete,
    Integer,
    Parameter,
    RecordValue,
    Space,
)
from optiseed.core.validation import (
    as_float_array,
    validate_non_negative_int,
    validate_seed,
)

SCHEMA_VERSION: Final[int] = 2
"""Version written by :meth:`Design.to_dict`, with typed parameters and points."""

LEGACY_SCHEMA_VERSION: Final[int] = 1
"""Version with bounds, names and float points, which is only read."""

REQUIRED_VERSION_KEYS: Final[tuple[str, ...]] = ("optiseed", "numpy", "scipy")
"""Package names that :attr:`Design.versions` must contain."""

_DESIGN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "versions",
        "method",
        "config",
        "seed",
        "rng",
        "space",
        "points",
        "n_existing",
    }
)
_LEGACY_SPACE_KEYS: Final[frozenset[str]] = frozenset({"bounds", "names"})


@dataclass(frozen=True, eq=False)
class Design:
    """A generated design together with everything needed to regenerate it.

    Parameters
    ----------
    points : numpy.ndarray
        Points of shape ``(n_samples, n_dim)`` in the coordinates of
        ``space``. Copied to a read-only ``float64`` array.
    space : Space
        The search space the points belong to.
    method : Method
        Name of the sampling method.
    config : Config
        Config of ``method``. Its type must match the method. An automatic
        MaxPro swap budget is resolved from the number of newly placed points
        and the number of dimensions, including when loading a design.
    seed : int
        Effective seed, ``0 <= seed < 2**63``.
    versions : Mapping of str to str
        Package versions used to generate the design; must include
        ``"optiseed"``, ``"numpy"``, and ``"scipy"``. Copied into a read-only
        mapping.
    n_existing : int, optional
        Number of leading rows in ``points`` supplied to
        :func:`optiseed.api.augment` rather than newly generated. ``0`` (the
        default) for a design from :func:`optiseed.api.sample`. When positive,
        it must be smaller than the total number of points and ``method`` must
        support augmentation (``"gfp"``, ``"best-candidate"``, or
        ``"maxpro"``).

    Raises
    ------
    ValueError
        If any field is invalid.

    Notes
    -----
    Designs are immutable and compare equal when all fields are equal
    (points via :func:`numpy.array_equal`). They are unhashable.

    Examples
    --------
    >>> from optiseed.core.config import SobolConfig
    >>> design = Design(
    ...     points=[[0.5, 2.0]],
    ...     space=Space([[0.0, 1.0], [0.0, 4.0]]),
    ...     method="sobol",
    ...     config=SobolConfig(),
    ...     seed=0,
    ...     versions={"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
    ... )
    >>> Design.from_dict(design.to_dict()) == design
    True
    """

    points: npt.NDArray[np.float64]
    space: Space
    method: Method
    config: Config
    seed: int
    versions: Mapping[str, str]
    n_existing: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.space, Space):
            raise ValueError(
                f"expected space to be a Space, got {type(self.space).__name__}"
            )
        method = validate_method(self.method)
        config = validate_config(method, self.config)
        object.__setattr__(self, "seed", validate_seed(self.seed))
        object.__setattr__(self, "versions", _validate_versions(self.versions))
        points = self.space._validate_points(self.points)
        points.setflags(write=False)
        object.__setattr__(self, "points", points)
        n_existing = validate_non_negative_int(self.n_existing, "n_existing")
        if n_existing > 0:
            if n_existing >= points.shape[0]:
                raise ValueError(
                    "expected n_existing to be smaller than the number of points "
                    f"{points.shape[0]}, got {n_existing}"
                )
            if method not in AUGMENT_METHODS:
                raise ValueError(
                    f"expected the method of a design with n_existing > 0 to be one "
                    f"of {list(AUGMENT_METHODS)}, got {method!r}"
                )
        object.__setattr__(self, "n_existing", n_existing)
        object.__setattr__(
            self,
            "config",
            resolve_config_for_size(
                config, n_free=self.n_samples - n_existing, n_dim=self.space.n_dim
            ),
        )

    @property
    def n_samples(self) -> int:
        """Number of points.

        Returns
        -------
        int
            ``points.shape[0]``.

        Examples
        --------
        >>> from optiseed.core.config import SobolConfig
        >>> design = Design(
        ...     points=[[0.25], [0.75]],
        ...     space=Space([[0.0, 1.0]]),
        ...     method="sobol",
        ...     config=SobolConfig(),
        ...     seed=0,
        ...     versions={"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
        ... )
        >>> design.n_samples
        2
        """
        return int(self.points.shape[0])

    def to_records(self) -> list[dict[str, RecordValue]]:
        """Return all design points as named parameters.

        Returns
        -------
        list of dict
            One dictionary per point in design order, including existing
            points first for an augmented design.

        Examples
        --------
        >>> from optiseed.api import sample
        >>> design = sample(2, Space([[0, 1]], ("rate",)), "sobol", seed=42)
        >>> list(design.to_records()[0])
        ['rate']
        """
        return self.space.to_records(self.points)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary (schema version 2).

        Returns
        -------
        dict
            Keys ``schema_version``, ``versions``, ``method``, ``config``,
            ``seed``, ``rng``, ``space``, ``points`` and ``n_existing``.
            Floats are Python ``float`` values, so :mod:`json` round-trips
            them exactly.

        Examples
        --------
        >>> from optiseed.core.config import LHSConfig
        >>> design = Design(
        ...     points=[[0.5, 2.0]],
        ...     space=Space([[0.0, 1.0], [0.0, 4.0]], ("a", "b")),
        ...     method="lhs",
        ...     config=LHSConfig(),
        ...     seed=42,
        ...     versions={"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
        ... )
        >>> data = design.to_dict()
        >>> data["method"], data["config"], data["seed"], data["rng"]
        ('lhs', {'optimization': 'random-cd', 'scramble': True}, 42, 'PCG64')
        >>> data["space"]["parameters"][0]
        {'kind': 'continuous', 'name': 'a', 'lower': 0.0, 'upper': 1.0}
        >>> data["points"]
        [[0.5, 2.0]]
        """
        return {
            "schema_version": SCHEMA_VERSION,
            "versions": dict(self.versions),
            "method": self.method,
            "config": config_to_dict(self.config),
            "seed": self.seed,
            "rng": RNG_NAME,
            "space": {"parameters": _parameter_data(self.space)},
            "points": [list(row.values()) for row in self.to_records()]
            if self.space._mixed
            else self.points.tolist(),
            "n_existing": self.n_existing,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Design:
        """Restore a design from :meth:`to_dict` output.

        Parameters
        ----------
        data : Mapping
            Dictionary in the schema version 2 layout, or in the version 1
            layout (``bounds`` and ``names``) written for continuous spaces
            by optiseed 0.4.1 and earlier. Unknown and missing keys are
            rejected.

        Returns
        -------
        Design
            The restored design.

        Raises
        ------
        ValueError
            If the schema version, keys, ``rng``, versions, space, method,
            config, seed or points are invalid.

        Examples
        --------
        >>> data = {
        ...     "schema_version": 2,
        ...     "versions": {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
        ...     "method": "gfp",
        ...     "config": {"candidate_ratio": 10},
        ...     "seed": 7,
        ...     "rng": "PCG64",
        ...     "space": {
        ...         "parameters": [
        ...             {"kind": "continuous", "name": "x0", "lower": 0.0, "upper": 1.0}
        ...         ]
        ...     },
        ...     "points": [[0.25], [0.75]],
        ...     "n_existing": 1,
        ... }
        >>> design = Design.from_dict(data)
        >>> design.config, design.n_samples, design.n_existing
        (GFPConfig(candidate_ratio=10), 2, 1)
        >>> Design.from_dict({**data, "seed": -1})
        Traceback (most recent call last):
        ...
        ValueError: expected seed with 0 <= seed < 2**63, got -1
        """
        if not isinstance(data, Mapping):
            raise ValueError(
                f"expected a mapping for a design, got {type(data).__name__}"
            )
        if "schema_version" not in data:
            _check_keys(data, _DESIGN_KEYS, "design")
        schema_version = data["schema_version"]
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version not in (LEGACY_SCHEMA_VERSION, SCHEMA_VERSION)
        ):
            raise ValueError(
                f"unsupported schema_version {schema_version!r}; "
                f"expected one of {[LEGACY_SCHEMA_VERSION, SCHEMA_VERSION]}"
            )
        _check_keys(data, _DESIGN_KEYS, "design")
        if data["rng"] != RNG_NAME:
            raise ValueError(f"expected rng {RNG_NAME!r}, got {data['rng']!r}")
        space_data = data["space"]
        if not isinstance(space_data, Mapping):
            raise ValueError(
                f"expected space to be a mapping, got {type(space_data).__name__}"
            )
        if schema_version == SCHEMA_VERSION:
            _check_keys(space_data, frozenset({"parameters"}), "space")
            space = _read_parameters(space_data["parameters"])
            points = _read_typed_points(space, data["points"])
        else:
            _check_keys(space_data, _LEGACY_SPACE_KEYS, "space")
            names = space_data["names"]
            if not isinstance(names, list | tuple):
                raise ValueError(
                    f"expected space names to be a list, got {type(names).__name__}"
                )
            space = Space(as_float_array(space_data["bounds"], "bounds"), tuple(names))
            points = as_float_array(data["points"], "points")
        method = validate_method(data["method"])
        return cls(
            points=points,
            space=space,
            method=method,
            config=config_from_dict(method, data["config"]),
            seed=validate_seed(data["seed"]),
            versions=data["versions"],
            n_existing=data["n_existing"],
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Design):
            return NotImplemented
        return (
            self.space == other.space
            and self.method == other.method
            and self.config == other.config
            and self.seed == other.seed
            and dict(self.versions) == dict(other.versions)
            and self.n_existing == other.n_existing
            and np.array_equal(self.points, other.points)
        )


@dataclass(frozen=True)
class QualityReport:
    """Space-filling quality metrics of a point set.

    Numeric differences use the declared range. Categorical and boolean
    differences are zero for a match and one otherwise.

    Parameters
    ----------
    n_samples : int
        Number of points.
    n_dim : int
        Number of dimensions.
    centered_discrepancy : float or None
        Centered L2 discrepancy as returned by
        ``scipy.stats.qmc.discrepancy(method="CD")`` (the squared definition).
        Only defined for all-continuous designs evaluated on the full box.
        It depends on the dimension, so do not compare across dimensions.
    min_distance : float or None
        Smallest root sum of squared differences between two points; ``None`` when
        ``n_samples < 2``.
    covering_radius : float
        Lower-bound estimate of the covering radius (fill distance): the
        largest nearest-design distance among probes. Exact for finite
        spaces of at most 16,384 rows and for explicit reference points.
        Mixed probes omit corners and may miss rare combinations.
    projection_2d_min_distance : float or None
        Smallest pairwise distance across all two-dimensional projections;
        ``None`` when ``n_dim < 2`` or ``n_samples < 2``.
    maxpro_criterion : float or None
        MaxPro criterion of Joseph, Gul, and Ba (2015), eq. (5), or
        (2020), eq. (9) in mixed spaces. Each non-continuous gap receives
        an offset of one over its declared level count. Returns ``inf`` when
        a pair shares a continuous coordinate and ``None`` when
        ``n_samples < 2``.
    numeric_min_distance : float or None
        Minimum Euclidean distance over range-normalized numeric columns.
        Requires two or more rows and both numeric and nominal columns.
    n_infeasible : int or None
        Number of design rows failing the constraint, or ``None`` without one.
    region_fraction : float or None
        Fraction of tested stream rows satisfying the constraint, including
        the entire last batch and excluding extra corners. Exact for enumerated
        finite spaces. Without a constraint this is ``None``.

    Examples
    --------
    >>> QualityReport(1, 2, 0.1, None, 0.7, None, None).min_distance is None
    True
    """

    n_samples: int
    n_dim: int
    centered_discrepancy: float | None
    min_distance: float | None
    covering_radius: float
    projection_2d_min_distance: float | None
    maxpro_criterion: float | None
    numeric_min_distance: float | None = None
    n_infeasible: int | None = None
    region_fraction: float | None = None


def _parameter_data(space: Space) -> list[dict[str, Any]]:
    result = []
    for p in space.parameters:
        item: dict[str, Any] = {"kind": type(p).__name__.lower(), "name": p.name}
        if isinstance(p, Continuous | Integer):
            item.update(lower=p.lower, upper=p.upper)
            if isinstance(p, Continuous) and p.scale == "log":
                item["scale"] = p.scale
        elif isinstance(p, Discrete | Categorical):
            item["levels"] = list(p.levels)
        result.append(item)
    return result


def _read_parameter(item: object) -> Parameter:
    if not isinstance(item, Mapping):
        raise ValueError(f"expected a parameter object, got {item!r}")
    kind = item.get("kind")
    if kind in ("continuous", "integer"):
        keys = frozenset({"kind", "name", "lower", "upper"})
        if kind == "continuous" and "scale" in item:
            keys = keys | {"scale"}
        _check_keys(item, keys, "parameter")
        if kind == "continuous":
            return Continuous(
                item["name"],
                item["lower"],
                item["upper"],
                scale=item.get("scale", "linear"),
            )
        return Integer(item["name"], item["lower"], item["upper"])
    if kind in ("discrete", "categorical"):
        _check_keys(item, frozenset({"kind", "name", "levels"}), "parameter")
        if kind == "discrete":
            return Discrete(item["name"], item["levels"])
        return Categorical(item["name"], item["levels"])
    if kind == "boolean":
        _check_keys(item, frozenset({"kind", "name"}), "parameter")
        return Boolean(item["name"])
    raise ValueError(f"expected a known parameter kind, got {kind!r}")


def _read_parameters(items: object) -> Space:
    if not isinstance(items, list):
        raise ValueError(f"expected a list of parameters, got {items!r}")
    return Space.from_parameters(tuple(_read_parameter(item) for item in items))


def _read_typed_points(space: Space, points: object) -> npt.NDArray[np.float64]:
    if not isinstance(points, list):
        raise ValueError(f"expected a list of points, got {points!r}")
    records = []
    for row in points:
        if not isinstance(row, list) or len(row) != space.n_dim:
            raise ValueError(f"expected {space.n_dim} columns, got {row!r}")
        records.append(dict(zip(space.names, row, strict=True)))
    return space.from_records(records)


def _check_keys(data: Mapping[Any, Any], expected: frozenset[str], what: str) -> None:
    keys = set(data)
    missing = sorted(expected - keys)
    unknown = sorted(map(str, keys - expected))
    if missing or unknown:
        raise ValueError(f"invalid {what} keys: missing {missing}, unknown {unknown}")


def _validate_versions(versions: object) -> Mapping[str, str]:
    if not isinstance(versions, Mapping):
        raise ValueError(
            f"expected versions to be a mapping, got {type(versions).__name__}"
        )
    copied = dict(versions)
    for key, value in copied.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(
                f"expected versions to map str to str, got {key!r}: {value!r}"
            )
    missing = [key for key in REQUIRED_VERSION_KEYS if key not in copied]
    if missing:
        raise ValueError(f"expected versions to include {missing}")
    return MappingProxyType(copied)
