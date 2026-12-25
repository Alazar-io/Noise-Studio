"""Augmentation pipeline composition classes (Compose, OneOf, SomeOf)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import spawn_rng
from noise_studio.utils.validation import validate_range


def _normalize_transforms(transforms: Sequence[BaseAugmentation]) -> list[BaseAugmentation]:
    items = list(transforms)
    for item in items:
        if not isinstance(item, BaseAugmentation):
            raise TypeError(
                f"Pipeline transforms must inherit from BaseAugmentation, got {type(item).__name__}."
            )
    return items


class Compose(BaseAugmentation):
    """Apply a sequence of audio augmentations in order.

    Supports nested pipelines, probabilistic execution, deterministic seed
    propagation, augmentation history tracking, and JSON serialization.
    """

    def __init__(
        self,
        transforms: Sequence[BaseAugmentation],
        *,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        record_history: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.transforms = _normalize_transforms(transforms)
        self.record_history = bool(record_history)

    def __len__(self) -> int:
        return len(self.transforms)

    def __iter__(self) -> Iterator[BaseAugmentation]:
        return iter(self.transforms)

    def __getitem__(self, index: int) -> BaseAugmentation:
        return self.transforms[index]

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        current = audio
        track = record_history and self.record_history
        for transform in self.transforms:
            child_rng = spawn_rng(rng)
            current = transform(current, rng=child_rng, record_history=track)
        return current

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["record_history"] = self.record_history
        params["transforms"] = [t.to_dict() for t in self.transforms]
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Compose:
        """Reconstruct a pipeline from a dictionary created by :meth:`to_dict`."""
        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            return BaseAugmentation.from_dict(data)  # type: ignore[return-value]
        params = dict(data.get("params", {}))
        raw_transforms = params.pop("transforms", [])
        transforms = [BaseAugmentation.from_dict(item) for item in raw_transforms]
        return cls(transforms=transforms, **params)

    def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
        """Serialize pipeline configuration to a JSON string (and optionally write to disk)."""
        payload = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: str | Path) -> Compose:
        """Load a pipeline from a JSON string or file path."""
        if isinstance(source, Path) or (
            isinstance(source, str) and not source.lstrip().startswith("{")
        ):
            text = Path(source).read_text(encoding="utf-8")
        else:
            text = source
        data = json.loads(text)
        result = BaseAugmentation.from_dict(data)
        if not isinstance(result, Compose):
            raise TypeError(f"Expected Compose pipeline in JSON, got {type(result).__name__}.")
        return result


class OneOf(BaseAugmentation):
    """Randomly select and apply exactly one transform from a list."""

    def __init__(
        self,
        transforms: Sequence[BaseAugmentation],
        *,
        weights: Sequence[float] | None = None,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.transforms = _normalize_transforms(transforms)
        if not self.transforms:
            raise ValueError("OneOf requires at least one transform.")
        if weights is not None:
            if len(weights) != len(self.transforms):
                raise ValueError("weights length must match transforms length.")
            weight_arr = np.asarray(weights, dtype=np.float64)
            if np.any(weight_arr < 0) or np.sum(weight_arr) <= 0:
                raise ValueError("weights must be non-negative and sum to > 0.")
            self.weights: list[float] | None = [float(w) for w in weights]
        else:
            self.weights = None

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        if self.weights is not None:
            probs = np.asarray(self.weights, dtype=np.float64)
            probs = probs / np.sum(probs)
            idx = int(rng.choice(len(self.transforms), p=probs))
        else:
            idx = int(rng.integers(0, len(self.transforms)))
        chosen = self.transforms[idx]
        return chosen(audio, rng=spawn_rng(rng), record_history=record_history)  # type: ignore[no-any-return]

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["transforms"] = [t.to_dict() for t in self.transforms]
        if self.weights is not None:
            params["weights"] = list(self.weights)
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OneOf:
        params = dict(data.get("params", {}))
        raw_transforms = params.pop("transforms", [])
        transforms = [BaseAugmentation.from_dict(item) for item in raw_transforms]
        return cls(transforms=transforms, **params)


class SomeOf(BaseAugmentation):
    """Randomly select ``k`` (or a range ``(min_k, max_k)``) transforms and apply them in sequence."""

    def __init__(
        self,
        transforms: Sequence[BaseAugmentation],
        num_transforms: int | tuple[int, int] = (1, 2),
        *,
        replace: bool = False,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.transforms = _normalize_transforms(transforms)
        if not self.transforms:
            raise ValueError("SomeOf requires at least one transform.")
        low, high = validate_range(num_transforms, "num_transforms", min_val=0)
        self.num_transforms = (int(low), int(high))
        self.replace = bool(replace)
        if not self.replace and self.num_transforms[1] > len(self.transforms):
            raise ValueError(
                f"num_transforms upper bound ({self.num_transforms[1]}) cannot exceed "
                f"number of transforms ({len(self.transforms)}) when replace=False."
            )

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        low, high = self.num_transforms
        k = low if low == high else int(rng.integers(low, high + 1))
        if k == 0:
            return audio
        indices = rng.choice(len(self.transforms), size=k, replace=self.replace)
        current = audio
        for idx in indices:
            current = self.transforms[int(idx)](
                current, rng=spawn_rng(rng), record_history=record_history
            )
        return current

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["transforms"] = [t.to_dict() for t in self.transforms]
        params["num_transforms"] = list(self.num_transforms)
        params["replace"] = self.replace
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SomeOf:
        params = dict(data.get("params", {}))
        raw_transforms = params.pop("transforms", [])
        transforms = [BaseAugmentation.from_dict(item) for item in raw_transforms]
        nt = params.get("num_transforms")
        if isinstance(nt, list):
            params["num_transforms"] = tuple(nt)
        return cls(transforms=transforms, **params)
