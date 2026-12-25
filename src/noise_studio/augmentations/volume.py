"""Volume, gain perturbation, and loudness normalization augmentations."""

from __future__ import annotations

from typing import Any

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_uniform
from noise_studio.utils.validation import validate_range


def db_to_linear(db: float) -> float:
    """Convert decibels (amplitude ratio) to a linear gain factor."""
    return float(10.0 ** (db / 20.0))


class Volume(BaseAugmentation):
    """Apply random gain in decibels to an audio waveform.

    Accepts either ``gain=(min_db, max_db)`` or ``min_gain`` / ``max_gain``
    keyword arguments for convenience.
    """

    def __init__(
        self,
        gain: float | tuple[float, float] | None = None,
        *,
        min_gain: float = -6.0,
        max_gain: float = 6.0,
        clip: bool = False,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if gain is not None:
            low, high = validate_range(gain, "gain")
        else:
            low, high = validate_range((min_gain, max_gain), "gain")
        self.min_gain = low
        self.max_gain = high
        self.clip = bool(clip)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        gain_db = sample_uniform(rng, (self.min_gain, self.max_gain))
        factor = db_to_linear(gain_db)
        out = audio.samples * np.asarray(factor, dtype=audio.samples.dtype)
        if self.clip:
            out = np.clip(out, -1.0, 1.0)
        result = audio.clone(samples=out)
        if record_history:
            result.record_augmentation(
                self.name,
                {"gain_db": round(gain_db, 4), "linear_gain": round(factor, 6)},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["min_gain"] = self.min_gain
        params["max_gain"] = self.max_gain
        params["clip"] = self.clip
        return params


class GainPerturbation(Volume):
    """Symmetric random gain perturbation around 0 dB."""

    def __init__(
        self,
        max_gain_db: float = 6.0,
        *,
        clip: bool = False,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        if max_gain_db < 0:
            raise ValueError(f"max_gain_db must be >= 0, got {max_gain_db}.")
        self.max_gain_db = float(max_gain_db)
        super().__init__(
            gain=(-self.max_gain_db, self.max_gain_db),
            clip=clip,
            p=p,
            seed=seed,
            sample_rate=sample_rate,
            name=name,
        )

    def get_params(self) -> dict[str, Any]:
        params = BaseAugmentation.get_params(self)
        params["max_gain_db"] = self.max_gain_db
        params["clip"] = self.clip
        return params


class Normalize(BaseAugmentation):
    """Normalize audio amplitude by peak or RMS level."""

    def __init__(
        self,
        mode: str = "peak",
        target_db: float = -1.0,
        *,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if mode not in ("peak", "rms"):
            raise ValueError(f"mode must be 'peak' or 'rms', got {mode!r}.")
        self.mode = mode
        self.target_db = float(target_db)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        target_amp = db_to_linear(self.target_db)
        current = audio.peak() if self.mode == "peak" else audio.rms()
        if current <= 1e-12:
            result = audio.clone()
            if record_history:
                result.record_augmentation(
                    self.name,
                    {"mode": self.mode, "target_db": self.target_db, "skipped_silent": True},
                    seed=self.seed,
                )
            return result

        scale = target_amp / current
        out = audio.samples * np.asarray(scale, dtype=audio.samples.dtype)
        result = audio.clone(samples=out)
        if record_history:
            result.record_augmentation(
                self.name,
                {"mode": self.mode, "target_db": self.target_db, "scale": round(scale, 6)},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["mode"] = self.mode
        params["target_db"] = self.target_db
        return params
