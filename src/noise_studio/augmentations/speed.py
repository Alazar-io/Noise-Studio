"""Speed perturbation augmentation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_choice, sample_uniform
from noise_studio.utils.validation import validate_range


class SpeedPerturbation(BaseAugmentation):
    """Perturb playback speed by resampling the waveform while keeping sample rate fixed.

    A speed factor > 1.0 speeds up the audio (shorter duration, higher pitch),
    and < 1.0 slows it down (longer duration, lower pitch).
    """

    def __init__(
        self,
        speed: float | tuple[float, float] = (0.9, 1.1),
        *,
        factors: Sequence[float] | None = None,
        preserve_duration: bool = False,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if factors is not None:
            factor_list = [float(f) for f in factors]
            if not factor_list or any(f <= 0.0 for f in factor_list):
                raise ValueError("All speed factors must be strictly positive.")
            self.factors: list[float] | None = factor_list
            self.speed_range = (min(factor_list), max(factor_list))
        else:
            self.factors = None
            self.speed_range = validate_range(speed, "speed", min_val=0.1, max_val=10.0)
        self.preserve_duration = bool(preserve_duration)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        factor = (
            sample_choice(rng, self.factors)
            if self.factors is not None
            else sample_uniform(rng, self.speed_range)
        )
        orig_len = audio.num_samples
        if abs(factor - 1.0) < 1e-6:
            result = audio.clone()
            if record_history:
                result.record_augmentation(self.name, {"speed": 1.0}, seed=self.seed)
            return result

        # Rational approximation with precision 1/1000
        down = 1000
        up = max(1, round(down / factor))
        resampled = resample_poly(audio.samples, up=up, down=down, axis=-1).astype(
            audio.samples.dtype, copy=False
        )

        if self.preserve_duration:
            cur_len = resampled.shape[-1]
            if cur_len > orig_len:
                resampled = resampled[..., :orig_len]
            elif cur_len < orig_len:
                pad_width = [(0, 0)] * (resampled.ndim - 1) + [(0, orig_len - cur_len)]
                resampled = np.pad(resampled, pad_width, mode="constant")

        result = audio.clone(samples=resampled)
        if record_history:
            result.record_augmentation(
                self.name,
                {"speed": round(factor, 4), "preserve_duration": self.preserve_duration},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        if self.factors is not None:
            params["factors"] = list(self.factors)
        else:
            params["speed"] = list(self.speed_range)
        params["preserve_duration"] = self.preserve_duration
        return params
