"""Registry pairing each method name with its config type and generator.

This is the single place where method names are bound to generator
functions. The method names and config dataclasses themselves are defined in
:mod:`optiseed.core.config` (``METHODS`` and ``CONFIG_TYPES``) so that the
``core`` layer can restore configs in
:meth:`optiseed.core.design.Design.from_dict` without importing this layer;
each :class:`MethodSpec` here reuses that config type, and the tests check
that both tables agree.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from optiseed.core.config import (
    BestCandidateConfig,
    Config,
    GFPConfig,
    LHSConfig,
    MaxProConfig,
    Method,
    SobolConfig,
    validate_config,
    validate_method,
)
from optiseed.core.space import Space
from optiseed.core.validation import validate_positive_int
from optiseed.strategies import best_candidate, gfp, lhs, maxpro, sobol


@dataclass(frozen=True)
class MethodSpec[
    ConfigT: (SobolConfig, LHSConfig, GFPConfig, BestCandidateConfig, MaxProConfig)
]:
    """Everything the library needs to know about one sampling method.

    Parameters
    ----------
    name : Method
        Method name.
    config_type : type
        Config dataclass of the method.
    generate : callable
        ``generate(n_samples, space, config, rng)`` returning points of shape
        ``(n_samples, space.n_dim)`` within the bounds.

    Examples
    --------
    >>> get_method("sobol").default_config
    SobolConfig(scramble=True)
    """

    name: Method
    config_type: type[ConfigT]
    generate: Callable[
        [int, Space, ConfigT, np.random.Generator], npt.NDArray[np.float64]
    ]

    @property
    def default_config(self) -> ConfigT:
        """Config used when none is given.

        Returns
        -------
        Config
            ``config_type()`` with every field at its default.
        """
        return self.config_type()


_REGISTRY: Final[Mapping[Method, MethodSpec[Any]]] = MappingProxyType(
    {
        "sobol": MethodSpec("sobol", SobolConfig, sobol.generate),
        "lhs": MethodSpec("lhs", LHSConfig, lhs.generate),
        "gfp": MethodSpec("gfp", GFPConfig, gfp.generate),
        "best-candidate": MethodSpec(
            "best-candidate", BestCandidateConfig, best_candidate.generate
        ),
        "maxpro": MethodSpec("maxpro", MaxProConfig, maxpro.generate),
    }
)


def list_methods() -> list[Method]:
    """Return the names of all registered methods.

    Returns
    -------
    list of Method
        Method names in canonical order.

    Examples
    --------
    >>> list_methods()
    ['sobol', 'lhs', 'gfp', 'best-candidate', 'maxpro']
    """
    return list(_REGISTRY)


def get_method(method: object) -> MethodSpec[Any]:
    """Return the registry entry of ``method``.

    Parameters
    ----------
    method : object
        Method name.

    Returns
    -------
    MethodSpec
        The entry.

    Raises
    ------
    ValueError
        If ``method`` is unknown.

    Examples
    --------
    >>> get_method("lhs").config_type.__name__
    'LHSConfig'
    """
    return _REGISTRY[validate_method(method)]


def resolve_config(method: object, config: object | None) -> Config:
    """Return ``config``, or the default config of ``method`` if it is ``None``.

    Parameters
    ----------
    method : object
        Method name.
    config : Config or None
        Candidate config.

    Returns
    -------
    Config
        The config to use.

    Raises
    ------
    ValueError
        If ``method`` is unknown or ``config`` does not belong to it.

    Examples
    --------
    >>> resolve_config("gfp", None)
    GFPConfig(candidate_ratio=10)
    """
    spec = get_method(method)
    if config is None:
        default: Config = spec.default_config
        return default
    return validate_config(spec.name, config)


def generate_points(
    method: object,
    n_samples: object,
    space: Space,
    config: object | None,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Validate the arguments and generate points with ``method``.

    Parameters
    ----------
    method : Method
        Method name.
    n_samples : int
        Positive number of points.
    space : Space
        Target search space.
    config : Config or None
        Method config; ``None`` selects the default config.
    rng : numpy.random.Generator
        The single source of randomness for this call.

    Returns
    -------
    numpy.ndarray
        Points of shape ``(n_samples, space.n_dim)`` within the bounds.

    Raises
    ------
    ValueError
        If any argument is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> space = Space([[0.0, 1.0], [-5.0, 5.0]])
    >>> points = generate_points("lhs", 4, space, None, np.random.default_rng(0))
    >>> points.shape
    (4, 2)
    """
    spec = get_method(method)
    count = validate_positive_int(n_samples, "n_samples")
    if not isinstance(space, Space):
        raise ValueError(f"expected space to be a Space, got {type(space).__name__}")
    resolved = resolve_config(spec.name, config)
    points: npt.NDArray[np.float64] = spec.generate(count, space, resolved, rng)
    return points
