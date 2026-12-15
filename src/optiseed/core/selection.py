"""Points selected from a user-supplied candidate set."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from optiseed.core.config import SelectConfig
from optiseed.core.space import Space
from optiseed.core.validation import validate_non_negative_int, validate_points


@dataclass(frozen=True, eq=False)
class Selection:
    """Points selected from a candidate set by :func:`optiseed.api.select`.

    Parameters
    ----------
    indices : numpy.ndarray
        Distinct non-negative row indices into the candidate set, in selection
        order, shape ``(n_samples,)``. Copied to a read-only integer
        (``numpy.intp``) array.
    points : numpy.ndarray
        The selected candidates ``candidates[indices]`` in the coordinates of
        ``space``, shape ``(n_samples, n_dim)``. Copied to a read-only
        ``float64`` array.
    space : Space
        The search space of the candidates.
    config : SelectConfig
        The selection config.
    n_existing : int
        Number of existing points that the selection took into account
        (``0`` when none were given). They are not part of ``points``.

    Raises
    ------
    ValueError
        If any field is invalid.

    Notes
    -----
    Selections are immutable and compare equal when all fields are equal
    (arrays via :func:`numpy.array_equal`). They are unhashable. There is no
    JSON format: a selection can be reproduced by calling
    :func:`optiseed.api.select` again with the same candidates, existing
    points, space, and config, since selection uses no randomness.

    Examples
    --------
    >>> selection = Selection(
    ...     indices=[2, 0],
    ...     points=[[1.0], [0.0]],
    ...     space=Space([[0.0, 1.0]]),
    ...     config=SelectConfig(),
    ...     n_existing=0,
    ... )
    >>> selection.indices.tolist(), selection.n_samples
    ([2, 0], 2)
    """

    indices: npt.NDArray[np.intp]
    points: npt.NDArray[np.float64]
    space: Space
    config: SelectConfig
    n_existing: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.space, Space):
            raise ValueError(
                f"expected space to be a Space, got {type(self.space).__name__}"
            )
        if not isinstance(self.config, SelectConfig):
            raise ValueError(
                "expected config to be a SelectConfig, "
                f"got {type(self.config).__name__}"
            )
        indices = _validate_indices(self.indices)
        points = validate_points(self.points, self.space.bounds)
        if points.shape[0] != indices.shape[0]:
            raise ValueError(
                f"expected one point per index ({indices.shape[0]}), "
                f"got {points.shape[0]} points"
            )
        indices.setflags(write=False)
        points.setflags(write=False)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "points", points)
        object.__setattr__(
            self,
            "n_existing",
            validate_non_negative_int(self.n_existing, "n_existing"),
        )

    @property
    def n_samples(self) -> int:
        """Number of selected points.

        Returns
        -------
        int
            ``indices.shape[0]``.

        Examples
        --------
        >>> Selection([1], [[0.5]], Space([[0.0, 1.0]]), SelectConfig()).n_samples
        1
        """
        return int(self.indices.shape[0])

    def to_records(self) -> list[dict[str, float]]:
        """Return the selected points as named parameters.

        Returns
        -------
        list of dict
            One dictionary per point in selection order, excluding existing points.

        Examples
        --------
        >>> selection = Selection([1], [[0.5]], Space([[0, 1]]), SelectConfig())
        >>> selection.to_records()
        [{'x0': 0.5}]
        """
        return self.space.to_records(self.points)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Selection):
            return NotImplemented
        return (
            self.space == other.space
            and self.config == other.config
            and self.n_existing == other.n_existing
            and np.array_equal(self.indices, other.indices)
            and np.array_equal(self.points, other.points)
        )


def _validate_indices(value: object) -> npt.NDArray[np.intp]:
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise ValueError(f"expected integer indices, got dtype {array.dtype}")
    if array.ndim != 1 or array.shape[0] < 1:
        raise ValueError(
            f"expected indices of shape (n_samples,) with n_samples >= 1, "
            f"got {array.shape}"
        )
    if np.any(array < 0):
        raise ValueError(
            f"expected non-negative indices, got {int(array[array < 0][0])}"
        )
    limit = np.iinfo(np.intp).max
    if np.any(array > limit):
        raise ValueError(
            f"expected indices <= {limit}, got {int(array[array > limit][0])}"
        )
    if np.unique(array).size != array.size:
        raise ValueError("expected distinct indices, got duplicates")
    return np.array(array, dtype=np.intp)
