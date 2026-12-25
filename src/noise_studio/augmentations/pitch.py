"""Pitch shifting augmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import resample_poly

from noise_studio.augmentations.time_stretch import phase_vocoder_stretch
from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_uniform
from noise_studio.utils.validation import validate_range


class PitchShift(BaseAugmentation):
    """Shift audio pitch in semitones while preserving duration and sample rate."""

    def __init__(
        self,
        semitones: float | tuple[float, float] = (-2.0, 2.0),
        *,
        n_fft: int = 1024,
        hop_length: int = 256,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.semitones = validate_range(semitones, "semitones", min_val=-24.0, max_val=24.0)
        if n_fft < 16 or hop_length < 1 or hop_length >= n_fft:
            raise ValueError("Require n_fft >= 16 and 1 <= hop_length < n_fft.")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        shift_st = sample_uniform(rng, self.semitones)
        if abs(shift_st) < 1e-6:
            result = audio.clone()
            if record_history:
                result.record_augmentation(self.name, {"semitones": 0.0}, seed=self.seed)
            return result

        # Shift pitch up by 2^(st/12): time-stretch by rate=2^(-st/12) then resample back to orig_len
        pitch_ratio = float(2.0 ** (shift_st / 12.0))
        stretch_rate = 1.0 / pitch_ratio
        stretched = phase_vocoder_stretch(
            audio.samples, stretch_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )

        orig_len = audio.num_samples
        cur_len = stretched.shape[-1]
        if cur_len != orig_len:
            resampled = resample_poly(
                stretched, up=orig_len, down=max(1, cur_len), axis=-1
            ).astype(audio.samples.dtype, copy=False)
        else:
            resampled = stretched

        if resampled.shape[-1] > orig_len:
            resampled = resampled[..., :orig_len]
        elif resampled.shape[-1] < orig_len:
            pad_width = [(0, 0)] * (resampled.ndim - 1) + [(0, orig_len - resampled.shape[-1])]
            resampled = np.pad(resampled, pad_width, mode="constant")

        result = audio.clone(samples=resampled)
        if record_history:
            result.record_augmentation(
                self.name,
                {"semitones": round(shift_st, 4)},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["semitones"] = list(self.semitones)
        params["n_fft"] = self.n_fft
        params["hop_length"] = self.hop_length
        return params
