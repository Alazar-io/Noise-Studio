"""Deterministic random number generation and parameter sampling helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

import numpy as np

T = TypeVar("T")


def make_rng(seed: int | np.random.Generator | None = None) -> np.random.Generator:
    """Create or pass through a :class:`numpy.random.Generator`."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def spawn_rng(rng: np.random.Generator) -> np.random.Generator:
    """Derive an independent child generator from an existing generator."""
    child_seed = int(rng.integers(0, 2**63 - 1, dtype=np.int64))
    return np.random.default_rng(child_seed)


def derive_seed(base_seed: int, index: int | str) -> int:
    """Deterministically derive a 64-bit non-negative integer seed from base_seed and an item key."""
    if isinstance(index, int):
        seq = np.random.SeedSequence([abs(int(base_seed)), abs(int(index)), 0 if index >= 0 else 1])
    else:
        key_ints = [ord(ch) for ch in str(index)]
        seq = np.random.SeedSequence([abs(int(base_seed)), *key_ints])
    return int(seq.generate_state(1, dtype=np.uint64)[0] & 0x7FFFFFFFFFFFFFFF)


def sample_uniform(
    rng: np.random.Generator,
    bounds: float | tuple[float, float],
) -> float:
    """Sample uniformly from ``(low, high)``, or return scalar if bounds collapse."""
    if isinstance(bounds, (tuple, list)):
        low, high = float(bounds[0]), float(bounds[1])
    else:
        return float(bounds)
    if low == high:
        return low
    return float(rng.uniform(low, high))


def sample_int(
    rng: np.random.Generator,
    bounds: int | tuple[int, int],
) -> int:
    """Sample an inclusive integer from ``(low, high)``."""
    if isinstance(bounds, (tuple, list)):
        low, high = int(bounds[0]), int(bounds[1])
    else:
        return int(bounds)
    if low == high:
        return low
    return int(rng.integers(low, high + 1))


def sample_choice(rng: np.random.Generator, items: Sequence[T]) -> T:
    """Sample a single element from a non-empty sequence."""
    if not items:
        raise ValueError("Cannot sample from an empty sequence.")
    idx = int(rng.integers(0, len(items)))
    return items[idx]
