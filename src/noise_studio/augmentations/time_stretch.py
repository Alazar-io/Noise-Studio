"""Phase-vocoder time stretching augmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import istft, stft

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_uniform
from noise_studio.utils.validation import validate_range, validate_waveform


def _linear_stretch_channel(channel: np.ndarray, target_len: int, dtype: np.dtype[Any]) -> np.ndarray:
    num_samples = len(channel)
    if num_samples == 1:
        return np.full(target_len, channel[0], dtype=dtype)
    x_old = np.linspace(0.0, 1.0, num_samples)
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.asarray(np.interp(x_new, x_old, channel), dtype=dtype)


def phase_vocoder_stretch(
    samples: np.ndarray,
    rate: float,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Time-stretch a 1D or 2D (channels, samples) waveform without changing pitch.

    ``rate > 1.0`` makes the audio faster (shorter); ``rate < 1.0`` makes it slower.
    For empty inputs, raises :class:`~noise.exceptions.AudioValidationError`.
    For ultra-short waveforms (``< 16`` samples or fewer than 2 STFT frames) where
    STFT phase vocoding is ill-defined, falls back safely to linear interpolation.
    """
    if rate <= 0.0:
        raise ValueError(f"Time-stretch rate must be > 0, got {rate}.")

    target_dtype = (
        samples.dtype
        if isinstance(samples, np.ndarray) and np.issubdtype(samples.dtype, np.floating)
        else np.float32
    )
    validated = validate_waveform(samples, dtype=target_dtype)
    if abs(rate - 1.0) < 1e-6:
        copied: np.ndarray = validated.copy()
        return copied

    is_1d = validated.ndim == 1
    arr_2d = validated[np.newaxis, :] if is_1d else validated
    num_channels, num_samples = arr_2d.shape
    target_len = max(1, round(num_samples / rate))

    if num_samples < 16:
        # Phase vocoding requires an STFT window >= 16 samples; fall back to linear interpolation.
        stretched_short = [
            _linear_stretch_channel(arr_2d[ch], target_len, validated.dtype)
            for ch in range(num_channels)
        ]
        out_short = np.stack(stretched_short, axis=0)
        return out_short[0] if is_1d else out_short

    eff_n_fft = min(n_fft, max(16, 2 ** int(np.floor(np.log2(num_samples)))))
    eff_hop = min(hop_length, max(4, eff_n_fft // 4))
    noverlap = eff_n_fft - eff_hop

    stretched_channels: list[np.ndarray] = []

    for ch in range(num_channels):
        _, _, spec = stft(
            arr_2d[ch].astype(np.float64),
            nperseg=eff_n_fft,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )
        n_bins, n_frames = spec.shape
        if n_frames < 2:
            # Too short for phase vocoder; linear interpolation fallback
            stretched_channels.append(
                _linear_stretch_channel(arr_2d[ch], target_len, validated.dtype)
            )
            continue

        time_steps = np.arange(0.0, n_frames - 1, rate, dtype=np.float64)
        phase_advance = np.linspace(0.0, np.pi * eff_hop, n_bins, dtype=np.float64)
        phase_acc = np.angle(spec[:, 0]).copy()
        out_spec = np.zeros((n_bins, len(time_steps)), dtype=np.complex128)

        for idx, step in enumerate(time_steps):
            frame_idx = int(np.floor(step))
            frac = step - frame_idx
            next_idx = min(frame_idx + 1, n_frames - 1)

            col0 = spec[:, frame_idx]
            col1 = spec[:, next_idx]
            mag = (1.0 - frac) * np.abs(col0) + frac * np.abs(col1)

            dphi = np.angle(col1) - np.angle(col0) - phase_advance
            dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))

            out_spec[:, idx] = mag * np.exp(1j * phase_acc)
            phase_acc += phase_advance + dphi

        _, recon = istft(
            out_spec,
            nperseg=eff_n_fft,
            noverlap=noverlap,
            boundary=True,
        )
        if len(recon) > target_len:
            recon = recon[:target_len]
        elif len(recon) < target_len:
            recon = np.pad(recon, (0, target_len - len(recon)), mode="constant")
        stretched_channels.append(recon.astype(validated.dtype))

    out = np.stack(stretched_channels, axis=0)
    return out[0] if is_1d else out


class TimeStretch(BaseAugmentation):
    """Time-stretch audio without altering pitch using a phase vocoder."""

    def __init__(
        self,
        rate: float | tuple[float, float] = (0.85, 1.15),
        *,
        n_fft: int = 1024,
        hop_length: int = 256,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.rate = validate_range(rate, "rate", min_val=0.25, max_val=4.0)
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
        factor = sample_uniform(rng, self.rate)
        stretched = phase_vocoder_stretch(
            audio.samples, factor, n_fft=self.n_fft, hop_length=self.hop_length
        )
        result = audio.clone(samples=stretched)
        if record_history:
            result.record_augmentation(
                self.name,
                {"rate": round(factor, 4)},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["rate"] = list(self.rate)
        params["n_fft"] = self.n_fft
        params["hop_length"] = self.hop_length
        return params
