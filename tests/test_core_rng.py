"""Tests for optiseed.core.rng."""

import numpy as np
import pytest

from optiseed.core.rng import RNG_NAME, make_generator, resolve_seed


@pytest.mark.parametrize("seed", [True, False, -1, 2**63, 2**64, 1.0, "1"])
def test_resolve_seed_rejects_invalid(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        resolve_seed(seed)


@pytest.mark.parametrize("seed", [0, 1, 2**63 - 1])
def test_resolve_seed_keeps_valid_seed(seed: int) -> None:
    assert resolve_seed(seed) == seed


def test_resolve_seed_accepts_numpy_integer() -> None:
    result = resolve_seed(np.uint64(5))
    assert result == 5
    assert type(result) is int


def test_resolve_none_returns_in_range_int() -> None:
    seeds = {resolve_seed(None) for _ in range(20)}
    for seed in seeds:
        assert type(seed) is int
        assert 0 <= seed < 2**63
    assert len(seeds) > 1


def test_make_generator_is_reproducible_pcg64() -> None:
    first = make_generator(0)
    second = make_generator(0)
    assert isinstance(first.bit_generator, np.random.PCG64)
    assert RNG_NAME == "PCG64"
    assert np.array_equal(first.random(5), second.random(5))
    assert not np.array_equal(make_generator(1).random(5), make_generator(0).random(5))


def test_make_generator_rejects_invalid_seed() -> None:
    with pytest.raises(ValueError, match="seed"):
        make_generator(-1)
