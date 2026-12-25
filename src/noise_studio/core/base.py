"""Base class for all audio augmentations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.core.config import get_config
from noise_studio.core.random import make_rng
from noise_studio.utils.validation import (
    validate_probability,
    validate_sample_rate,
    validate_waveform,
)

_AUGMENTATION_REGISTRY: dict[str, type[BaseAugmentation]] = {}


def get_augmentation_class(type_name: str) -> type[BaseAugmentation]:
    """Look up a registered augmentation class by its class name."""
    if type_name not in _AUGMENTATION_REGISTRY:
        raise ValueError(f"Unknown augmentation type: {type_name!r}")
    return _AUGMENTATION_REGISTRY[type_name]


class BaseAugmentation(ABC):
    """Abstract base class for NOISE audio augmentations.

    All subclasses accept either an :class:`~noise_studio.core.audio.Audio` object or a
    NumPy waveform array (1D ``(samples,)`` or 2D ``(channels, samples)``) and
    return the same container type without mutating the input.
    """

    _registry_name: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _AUGMENTATION_REGISTRY[cls.__name__] = cls

    def __init__(
        self,
        *,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        self.p = validate_probability(p, "p")
        self.seed = seed
        self.sample_rate = (
            validate_sample_rate(sample_rate, "sample_rate") if sample_rate is not None else None
        )
        self.name = name or self.__class__.__name__

    def _resolve_rng(self, rng: np.random.Generator | int | None) -> tuple[np.random.Generator, int | None]:
        if self.seed is not None and rng is None:
            return make_rng(self.seed), self.seed
        if isinstance(rng, np.random.Generator):
            return rng, self.seed
        if isinstance(rng, int):
            return make_rng(rng), rng
        return make_rng(None), None

    def __call__(
        self,
        audio: Audio | np.ndarray,
        sample_rate: int | None = None,
        *,
        rng: np.random.Generator | int | None = None,
        record_history: bool = True,
    ) -> Any:
        """Apply this augmentation to an :class:`Audio` or NumPy array."""
        is_audio_obj = isinstance(audio, Audio)
        if is_audio_obj:
            assert isinstance(audio, Audio)
            working = audio.clone()
            input_ndim = working.samples.ndim
        else:
            raw = validate_waveform(audio)
            input_ndim = raw.ndim
            effective_sr = (
                sample_rate
                if sample_rate is not None
                else (self.sample_rate or get_config().default_sample_rate)
            )
            working = Audio(samples=raw, sample_rate=effective_sr)

        resolved_rng, used_seed = self._resolve_rng(rng)

        if self.p < 1.0 and float(resolved_rng.random()) >= self.p:
            if record_history:
                working.record_augmentation(
                    self.name,
                    {"applied": False, "p": self.p},
                    seed=used_seed,
                )
            return working if is_audio_obj else self._restore_shape(working.samples, input_ndim)

        result = self.apply(working, resolved_rng, record_history=record_history)
        return result if is_audio_obj else self._restore_shape(result.samples, input_ndim)

    @staticmethod
    def _restore_shape(samples: np.ndarray, input_ndim: int) -> np.ndarray:
        if input_ndim == 1 and samples.ndim == 2 and samples.shape[0] == 1:
            out: np.ndarray = samples[0]
            return out
        if input_ndim == 2 and samples.ndim == 1:
            out = samples[np.newaxis, :]
            return out
        return samples

    @abstractmethod
    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        """Apply the transformation to a cloned :class:`Audio` instance."""

    def get_params(self) -> dict[str, Any]:
        """Return serializable configuration parameters for this augmentation."""
        return {
            "p": self.p,
            "seed": self.seed,
            "sample_rate": self.sample_rate,
            "name": self.name,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this augmentation into a JSON-compatible dictionary."""
        return {
            "type": self.__class__.__name__,
            "params": self.get_params(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseAugmentation:
        """Reconstruct an augmentation from a dictionary created by :meth:`to_dict`."""
        aug_type = data.get("type")
        if not isinstance(aug_type, str):
            raise ValueError("Serialized augmentation must contain string field 'type'.")
        target_cls = get_augmentation_class(aug_type)
        if target_cls is not cls and "from_dict" in target_cls.__dict__:
            return target_cls.from_dict(data)
        params = dict(data.get("params", {}))
        return target_cls(**params)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{self.__class__.__name__}({params})"
