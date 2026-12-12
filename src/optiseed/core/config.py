"""Sampling method names and their configuration dataclasses.

This module owns the *data* side of the method table: the method names, the
config dataclass of each method, and config (de)serialization and validation.
The pairing of each method name with its generator function lives in
:mod:`optiseed.strategies.registry`, which builds on :data:`CONFIG_TYPES`.
The split keeps ``core`` free of imports from ``strategies`` while
:meth:`optiseed.core.design.Design.from_dict` can still restore configs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final, Literal

from optiseed.core.validation import validate_bool, validate_positive_int

Method = Literal["sobol", "lhs", "gfp", "best-candidate", "maxpro"]
"""Name of a sampling method."""

METHODS: Final[tuple[Method, ...]] = (
    "sobol",
    "lhs",
    "gfp",
    "best-candidate",
    "maxpro",
)
"""All method names, in their canonical order."""

AUGMENT_METHODS: Final[tuple[Method, ...]] = ("gfp", "best-candidate", "maxpro")
"""Methods that can add points to an arbitrary existing point set.

Sobol' and Latin hypercube designs owe their quality to a global structure
(a digital net, one point per stratum) that points added around an arbitrary
set cannot keep.
"""

LHSOptimization = Literal["random-cd"]
"""Optimization scheme accepted by :class:`LHSConfig`."""


@dataclass(frozen=True)
class SobolConfig:
    """Configuration of the Sobol' sequence.

    Parameters
    ----------
    scramble : bool, default True
        Apply SciPy's linear matrix scrambling and digital random shift.

    Examples
    --------
    >>> SobolConfig()
    SobolConfig(scramble=True)
    """

    scramble: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "scramble", validate_bool(self.scramble, "scramble"))


@dataclass(frozen=True)
class LHSConfig:
    """Configuration of Latin hypercube sampling.

    Parameters
    ----------
    optimization : {"random-cd", None}, default "random-cd"
        Passed to :class:`scipy.stats.qmc.LatinHypercube`. ``None`` disables
        optimization.
    scramble : bool, default True
        Place each point uniformly within its cell; ``False`` places points at
        cell centers.

    Examples
    --------
    >>> LHSConfig(optimization=None)
    LHSConfig(optimization=None, scramble=True)
    """

    optimization: LHSOptimization | None = "random-cd"
    scramble: bool = True

    def __post_init__(self) -> None:
        if self.optimization is not None and not (
            isinstance(self.optimization, str) and self.optimization == "random-cd"
        ):
            raise ValueError(
                "expected optimization to be 'random-cd' or None, "
                f"got {self.optimization!r}"
            )
        object.__setattr__(self, "scramble", validate_bool(self.scramble, "scramble"))


@dataclass(frozen=True)
class GFPConfig:
    """Configuration of greedy farthest point sampling.

    Parameters
    ----------
    candidate_ratio : int, default 10
        Exactly ``candidate_ratio * n_samples`` uniform candidates are drawn.

    Examples
    --------
    >>> GFPConfig(candidate_ratio=20).candidate_ratio
    20
    """

    candidate_ratio: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_ratio",
            validate_positive_int(self.candidate_ratio, "candidate_ratio"),
        )


@dataclass(frozen=True)
class BestCandidateConfig:
    """Configuration of Mitchell's best candidate sampling.

    Parameters
    ----------
    candidates_per_point : int, default 10
        The k-th point is chosen from ``candidates_per_point * (k - 1)`` fresh
        uniform candidates.

    Examples
    --------
    >>> BestCandidateConfig().candidates_per_point
    10
    """

    candidates_per_point: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidates_per_point",
            validate_positive_int(self.candidates_per_point, "candidates_per_point"),
        )


_MAXPRO_SWAP_FACTOR: Final = 10
_MAXPRO_MIN_SWAPS: Final = 1000
_MAXPRO_MAX_SWAPS: Final = 60000


@dataclass(frozen=True)
class MaxProConfig:
    """Configuration of maximum projection (MaxPro) designs.

    Parameters
    ----------
    swap_iterations : int or None, default None
        Number of simulated annealing swap attempts (stage 1). A positive
        integer sets the budget directly. With ``None``, the budget is
        ``min(max(10 * n_free * n_dim, 1000), 60000)``, where ``n_free``
        is the number of points being placed and ``n_dim`` is the number of
        dimensions. Sampling uses ``n_samples`` and augmentation uses
        ``n_new`` for ``n_free``. The returned design records the resolved
        integer.
    continuous : bool, default True
        Run the continuous L-BFGS-B refinement (stage 2).
    max_iterations : int, default 200
        Maximum number of L-BFGS-B iterations in stage 2.

    Examples
    --------
    >>> MaxProConfig(continuous=False).continuous
    False
    """

    swap_iterations: int | None = None
    continuous: bool = True
    max_iterations: int = 200

    def __post_init__(self) -> None:
        if self.swap_iterations is not None:
            object.__setattr__(
                self,
                "swap_iterations",
                validate_positive_int(self.swap_iterations, "swap_iterations"),
            )
        object.__setattr__(
            self, "continuous", validate_bool(self.continuous, "continuous")
        )
        object.__setattr__(
            self,
            "max_iterations",
            validate_positive_int(self.max_iterations, "max_iterations"),
        )

    def _swap_budget(self, n_free: int, n_dim: int) -> int:
        """Return the annealing budget for the number of points being placed."""
        if self.swap_iterations is not None:
            return self.swap_iterations
        return min(
            max(_MAXPRO_SWAP_FACTOR * n_free * n_dim, _MAXPRO_MIN_SWAPS),
            _MAXPRO_MAX_SWAPS,
        )


Config = SobolConfig | LHSConfig | GFPConfig | BestCandidateConfig | MaxProConfig
"""Configuration of any sampling method."""

CONFIG_TYPES: Final[Mapping[Method, type[Config]]] = MappingProxyType(
    {
        "sobol": SobolConfig,
        "lhs": LHSConfig,
        "gfp": GFPConfig,
        "best-candidate": BestCandidateConfig,
        "maxpro": MaxProConfig,
    }
)
"""Config dataclass of each method (read-only)."""


SelectCriterion = Literal["maximin", "maxpro"]
"""Criterion accepted by :class:`SelectConfig`."""

SELECT_CRITERIA: Final[tuple[SelectCriterion, ...]] = ("maximin", "maxpro")
"""All selection criteria, in their canonical order."""


@dataclass(frozen=True)
class SelectConfig:
    """Configuration of the selection of points from a candidate set.

    Parameters
    ----------
    criterion : {"maximin", "maxpro"}, default "maximin"
        ``"maximin"`` selects by farthest-first traversal: each point is the
        candidate farthest from its nearest existing or already selected
        point. ``"maxpro"`` selects each point to minimize the MaxPro
        criterion of the existing and selected points, with discrete factor
        terms for dimensions whose candidate values repeat (a grid).

    Raises
    ------
    ValueError
        If ``criterion`` is not one of ``"maximin"`` and ``"maxpro"``.

    Examples
    --------
    >>> SelectConfig()
    SelectConfig(criterion='maximin')
    >>> SelectConfig(criterion="maxpro").criterion
    'maxpro'
    """

    criterion: SelectCriterion = "maximin"

    def __post_init__(self) -> None:
        for known in SELECT_CRITERIA:
            if isinstance(self.criterion, str) and self.criterion == known:
                object.__setattr__(self, "criterion", known)
                return
        raise ValueError(
            f"expected criterion to be one of {list(SELECT_CRITERIA)}, "
            f"got {self.criterion!r}"
        )


def validate_method(method: object) -> Method:
    """Return ``method`` if it is a known method name.

    Parameters
    ----------
    method : object
        Candidate method name.

    Returns
    -------
    Method
        The validated method name.

    Raises
    ------
    ValueError
        If ``method`` is not one of :data:`METHODS`.

    Examples
    --------
    >>> validate_method("lhs")
    'lhs'
    """
    for known in METHODS:
        if isinstance(method, str) and method == known:
            return known
    raise ValueError(f"unknown method {method!r}; expected one of {list(METHODS)}")


def validate_config(method: Method, config: object) -> Config:
    """Return ``config`` if it is the config dataclass of ``method``.

    Parameters
    ----------
    method : Method
        A validated method name.
    config : object
        Candidate config.

    Returns
    -------
    Config
        The validated config.

    Raises
    ------
    ValueError
        If ``config`` is not an instance of ``CONFIG_TYPES[method]``.

    Examples
    --------
    >>> validate_config("sobol", SobolConfig())
    SobolConfig(scramble=True)
    """
    expected = CONFIG_TYPES[method]
    if type(config) is not expected:
        raise ValueError(
            f"expected config of type {expected.__name__} for method {method!r}, "
            f"got {type(config).__name__}"
        )
    return config


def resolve_config_for_size(config: Config, *, n_free: int, n_dim: int) -> Config:
    """Resolve size-dependent settings in a validated config.

    Parameters
    ----------
    config : Config
        Validated config of a sampling method.
    n_free : int
        Number of points placed by sampling or augmentation.
    n_dim : int
        Number of dimensions.

    Returns
    -------
    Config
        Effective config with any automatic swap budget resolved.

    Examples
    --------
    >>> resolve_config_for_size(MaxProConfig(), n_free=34, n_dim=3)
    MaxProConfig(swap_iterations=1020, continuous=True, max_iterations=200)
    """
    if isinstance(config, MaxProConfig) and config.swap_iterations is None:
        return replace(config, swap_iterations=config._swap_budget(n_free, n_dim))
    return config


def config_to_dict(config: Config) -> dict[str, Any]:
    """Return the JSON-compatible field values of ``config``.

    Parameters
    ----------
    config : Config
        Any method config.

    Returns
    -------
    dict
        Mapping of field name to value.

    Examples
    --------
    >>> config_to_dict(LHSConfig())
    {'optimization': 'random-cd', 'scramble': True}
    """
    return dataclasses.asdict(config)


def config_from_dict(method: Method, data: object) -> Config:
    """Build the config of ``method`` from its field values.

    Parameters
    ----------
    method : Method
        A validated method name.
    data : Mapping
        Field values. Every field must be present and no other key may be.

    Returns
    -------
    Config
        The validated config.

    Raises
    ------
    ValueError
        If ``data`` is not a mapping, has missing or unknown keys, or holds an
        invalid value.

    Examples
    --------
    >>> config_from_dict("gfp", {"candidate_ratio": 5})
    GFPConfig(candidate_ratio=5)
    """
    config_type = CONFIG_TYPES[method]
    if not isinstance(data, Mapping):
        raise ValueError(f"expected config to be a mapping, got {type(data).__name__}")
    expected = {field.name for field in dataclasses.fields(config_type)}
    keys = set(data)
    if keys != expected:
        raise ValueError(
            f"expected config keys {sorted(expected)} for method {method!r}, "
            f"got missing {sorted(expected - keys)} and unknown "
            f"{sorted(map(str, keys - expected))}"
        )
    return config_type(**data)
