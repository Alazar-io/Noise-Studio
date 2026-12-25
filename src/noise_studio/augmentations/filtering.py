"""Frequency filtering augmentations (low-pass, high-pass, bandpass, telephone)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_uniform
from noise_studio.utils.audio_io import resample_audio
from noise_studio.utils.logging import get_logger
from noise_studio.utils.validation import validate_range

_logger = get_logger(__name__)


def _apply_sos_filter(
    samples: np.ndarray,
    sos: np.ndarray,
    *,
    zero_phase: bool = True,
) -> np.ndarray:
    num_samples = samples.shape[-1]
    padlen = 3 * (2 * sos.shape[0] + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    if zero_phase and num_samples > padlen + 1:
        filtered = sosfiltfilt(sos, samples.astype(np.float64), axis=-1)
    else:
        filtered = sosfilt(sos, samples.astype(np.float64), axis=-1)
    return np.asarray(filtered, dtype=samples.dtype)


class LowPassFilter(BaseAugmentation):
    """Apply a Butterworth low-pass filter to attenuate frequencies above a cutoff."""

    def __init__(
        self,
        cutoff_hz: float | tuple[float, float] = (2000.0, 6000.0),
        *,
        order: int = 4,
        zero_phase: bool = True,
        clamp_to_nyquist: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.cutoff_hz = validate_range(cutoff_hz, "cutoff_hz", min_val=1.0)
        if order < 1:
            raise ValueError(f"Filter order must be >= 1, got {order}.")
        self.order = int(order)
        self.zero_phase = bool(zero_phase)
        self.clamp_to_nyquist = bool(clamp_to_nyquist)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        nyquist = 0.5 * audio.sample_rate
        cutoff = sample_uniform(rng, self.cutoff_hz)
        if cutoff >= nyquist:
            if not self.clamp_to_nyquist:
                raise ValueError(
                    f"Low-pass cutoff ({cutoff} Hz) must be below Nyquist ({nyquist} Hz)."
                )
            cutoff = 0.95 * nyquist
            _logger.debug("Clamped low-pass cutoff to %.1f Hz (Nyquist %.1f Hz).", cutoff, nyquist)

        sos = butter(self.order, cutoff / nyquist, btype="lowpass", output="sos")
        out = _apply_sos_filter(audio.samples, sos, zero_phase=self.zero_phase)
        result = audio.clone(samples=out)
        if record_history:
            result.record_augmentation(
                self.name,
                {"cutoff_hz": round(cutoff, 2), "order": self.order},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["cutoff_hz"] = list(self.cutoff_hz)
        params["order"] = self.order
        params["zero_phase"] = self.zero_phase
        params["clamp_to_nyquist"] = self.clamp_to_nyquist
        return params


class HighPassFilter(BaseAugmentation):
    """Apply a Butterworth high-pass filter to attenuate frequencies below a cutoff."""

    def __init__(
        self,
        cutoff_hz: float | tuple[float, float] = (50.0, 300.0),
        *,
        order: int = 4,
        zero_phase: bool = True,
        clamp_to_nyquist: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.cutoff_hz = validate_range(cutoff_hz, "cutoff_hz", min_val=1.0)
        if order < 1:
            raise ValueError(f"Filter order must be >= 1, got {order}.")
        self.order = int(order)
        self.zero_phase = bool(zero_phase)
        self.clamp_to_nyquist = bool(clamp_to_nyquist)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        nyquist = 0.5 * audio.sample_rate
        cutoff = sample_uniform(rng, self.cutoff_hz)
        if cutoff >= nyquist:
            if not self.clamp_to_nyquist:
                raise ValueError(
                    f"High-pass cutoff ({cutoff} Hz) must be below Nyquist ({nyquist} Hz)."
                )
            cutoff = 0.90 * nyquist
            _logger.debug("Clamped high-pass cutoff to %.1f Hz (Nyquist %.1f Hz).", cutoff, nyquist)

        sos = butter(self.order, cutoff / nyquist, btype="highpass", output="sos")
        out = _apply_sos_filter(audio.samples, sos, zero_phase=self.zero_phase)
        result = audio.clone(samples=out)
        if record_history:
            result.record_augmentation(
                self.name,
                {"cutoff_hz": round(cutoff, 2), "order": self.order},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["cutoff_hz"] = list(self.cutoff_hz)
        params["order"] = self.order
        params["zero_phase"] = self.zero_phase
        params["clamp_to_nyquist"] = self.clamp_to_nyquist
        return params


class BandPassFilter(BaseAugmentation):
    """Apply a Butterworth bandpass filter."""

    def __init__(
        self,
        low_hz: float | tuple[float, float] = (200.0, 400.0),
        high_hz: float | tuple[float, float] = (3000.0, 4000.0),
        *,
        order: int = 4,
        zero_phase: bool = True,
        clamp_to_nyquist: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.low_hz = validate_range(low_hz, "low_hz", min_val=1.0)
        self.high_hz = validate_range(high_hz, "high_hz", min_val=2.0)
        if self.low_hz[0] >= self.high_hz[1]:
            raise ValueError("BandPassFilter low_hz must be less than high_hz.")
        if order < 1:
            raise ValueError(f"Filter order must be >= 1, got {order}.")
        self.order = int(order)
        self.zero_phase = bool(zero_phase)
        self.clamp_to_nyquist = bool(clamp_to_nyquist)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        nyquist = 0.5 * audio.sample_rate
        low = sample_uniform(rng, self.low_hz)
        high = sample_uniform(rng, self.high_hz)

        if high >= nyquist:
            if not self.clamp_to_nyquist:
                raise ValueError(
                    f"Band-pass high_hz ({high} Hz) must be below Nyquist ({nyquist} Hz)."
                )
            high = 0.95 * nyquist
        if low >= high:
            low = min(low, 0.5 * high)

        sos = butter(
            self.order,
            [low / nyquist, high / nyquist],
            btype="bandpass",
            output="sos",
        )
        out = _apply_sos_filter(audio.samples, sos, zero_phase=self.zero_phase)
        result = audio.clone(samples=out)
        if record_history:
            result.record_augmentation(
                self.name,
                {"low_hz": round(low, 2), "high_hz": round(high, 2), "order": self.order},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["low_hz"] = list(self.low_hz)
        params["high_hz"] = list(self.high_hz)
        params["order"] = self.order
        params["zero_phase"] = self.zero_phase
        params["clamp_to_nyquist"] = self.clamp_to_nyquist
        return params


class TelephoneBand(BaseAugmentation):
    """Simulate narrowband PSTN/telephony speech (300–3400 Hz bandpass + optional 8 kHz)."""

    def __init__(
        self,
        low_hz: float = 300.0,
        high_hz: float = 3400.0,
        *,
        order: int = 4,
        resample_8k: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if low_hz <= 0 or high_hz <= low_hz:
            raise ValueError(f"Invalid telephone band ({low_hz}, {high_hz}) Hz.")
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.order = int(order)
        self.resample_8k = bool(resample_8k)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        orig_sr = audio.sample_rate
        orig_len = audio.num_samples
        samples = audio.samples

        if self.resample_8k and orig_sr > 8000:
            samples = resample_audio(samples, orig_sr, 8000)
            working_sr = 8000
        else:
            working_sr = orig_sr

        nyquist = 0.5 * working_sr
        eff_high = min(self.high_hz, 0.95 * nyquist)
        eff_low = min(self.low_hz, 0.5 * eff_high)
        sos = butter(
            self.order,
            [eff_low / nyquist, eff_high / nyquist],
            btype="bandpass",
            output="sos",
        )
        filtered = _apply_sos_filter(samples, sos, zero_phase=True)

        if working_sr != orig_sr:
            filtered = resample_audio(filtered, working_sr, orig_sr)
            if filtered.shape[-1] > orig_len:
                filtered = filtered[..., :orig_len]
            elif filtered.shape[-1] < orig_len:
                pad_width = [(0, 0)] * (filtered.ndim - 1) + [(0, orig_len - filtered.shape[-1])]
                filtered = np.pad(filtered, pad_width, mode="constant")

        result = audio.clone(samples=filtered)
        if record_history:
            result.record_augmentation(
                self.name,
                {
                    "low_hz": round(eff_low, 2),
                    "high_hz": round(eff_high, 2),
                    "resample_8k": self.resample_8k,
                },
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["low_hz"] = self.low_hz
        params["high_hz"] = self.high_hz
        params["order"] = self.order
        params["resample_8k"] = self.resample_8k
        return params
