"""Environmental noise synthesis and SNR-controlled noise mixing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise.core.audio import Audio
from noise.core.base import BaseAugmentation
from noise.core.config import get_config
from noise.core.random import sample_choice, sample_uniform
from noise.utils.audio_io import load_audio
from noise.utils.logging import get_logger
from noise.utils.validation import validate_range, validate_snr, validate_waveform

_logger = get_logger(__name__)

_SYNTHETIC_NOISE_TYPES = ("white", "gaussian", "pink", "brown")
_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".au"}


def compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square energy of a waveform."""
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def generate_white_noise(
    num_samples: int,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Generate uniform white noise normalized to unit RMS."""
    if num_samples <= 0 or num_channels <= 0:
        raise ValueError("num_samples and num_channels must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    shape = (num_samples,) if num_channels == 1 else (num_channels, num_samples)
    raw = gen.uniform(-1.0, 1.0, size=shape)
    rms = compute_rms(raw)
    if rms > 0:
        raw = raw / rms
    return np.asarray(raw, dtype=dtype)


def generate_gaussian_noise(
    num_samples: int,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Generate zero-mean, unit-RMS Gaussian noise."""
    if num_samples <= 0 or num_channels <= 0:
        raise ValueError("num_samples and num_channels must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    shape = (num_samples,) if num_channels == 1 else (num_channels, num_samples)
    raw = gen.standard_normal(size=shape)
    rms = compute_rms(raw)
    if rms > 0:
        raw = raw / rms
    return np.asarray(raw, dtype=dtype)


def _generate_colored_noise(
    num_samples: int,
    exponent: float,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Generate 1/f^exponent colored noise in the frequency domain, unit-RMS."""
    if num_samples <= 0 or num_channels <= 0:
        raise ValueError("num_samples and num_channels must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    shape = (num_samples,) if num_channels == 1 else (num_channels, num_samples)
    white = gen.standard_normal(size=shape)
    if num_samples == 1:
        return np.asarray(white, dtype=dtype)

    freqs = np.fft.rfftfreq(num_samples)
    scale = np.ones_like(freqs, dtype=np.float64)
    nonzero = freqs > 0
    scale[nonzero] = np.power(freqs[nonzero], -exponent / 2.0)
    scale[0] = 0.0  # remove DC offset

    spectrum = np.fft.rfft(white, axis=-1) * scale
    colored = np.fft.irfft(spectrum, n=num_samples, axis=-1)
    rms = compute_rms(colored)
    if rms > 0:
        colored = colored / rms
    return np.asarray(colored, dtype=dtype)


def generate_pink_noise(
    num_samples: int,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Generate 1/f pink noise normalized to unit RMS."""
    return _generate_colored_noise(
        num_samples, exponent=1.0, num_channels=num_channels, rng=rng, dtype=dtype
    )


def generate_brown_noise(
    num_samples: int,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Generate 1/f^2 Brownian (red) noise normalized to unit RMS."""
    return _generate_colored_noise(
        num_samples, exponent=2.0, num_channels=num_channels, rng=rng, dtype=dtype
    )


def _fit_noise_length_and_channels(
    noise_arr: np.ndarray,
    target_channels: int,
    target_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Align noise channels and length (tile or random-crop) to match target shape."""
    arr = validate_waveform(noise_arr)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]

    if arr.shape[0] == 1 and target_channels > 1:
        arr = np.tile(arr, (target_channels, 1))
    elif arr.shape[0] != target_channels:
        mono = np.mean(arr, axis=0, keepdims=True)
        arr = np.tile(mono, (target_channels, 1))

    cur_len = arr.shape[1]
    if cur_len < target_samples:
        repeats = int(np.ceil(target_samples / cur_len))
        arr = np.tile(arr, (1, repeats))[:, :target_samples]
    elif cur_len > target_samples:
        offset = int(rng.integers(0, cur_len - target_samples + 1))
        arr = arr[:, offset : offset + target_samples]

    return arr


def mix_at_snr(
    signal: np.ndarray,
    noise_arr: np.ndarray,
    snr_db: float,
    *,
    rng: np.random.Generator | None = None,
    prevent_clipping: bool = False,
    clip_peak: float = 0.99,
    silent_signal_policy: str = "skip",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mix ``noise_arr`` into ``signal`` at an exact target SNR (dB).

    Uses the standard energy definition:
    ``SNR_dB = 20 * log10(RMS_signal / RMS_scaled_noise)``.
    """
    snr_val = validate_snr(snr_db)
    sig = validate_waveform(signal)
    gen = rng if rng is not None else np.random.default_rng()

    target_channels = 1 if sig.ndim == 1 else sig.shape[0]
    target_samples = sig.shape[-1]
    aligned_noise = _fit_noise_length_and_channels(
        noise_arr, target_channels=target_channels, target_samples=target_samples, rng=gen
    )
    if sig.ndim == 1:
        aligned_noise = aligned_noise[0]

    sig_rms = compute_rms(sig)
    noise_rms = compute_rms(aligned_noise)

    if sig_rms <= 1e-12:
        if silent_signal_policy == "raise":
            raise ValueError("Cannot mix noise at a target SNR into a silent signal.")
        _logger.debug("Skipping SNR noise mix because signal RMS is near zero (%.2e).", sig_rms)
        return sig.copy(), {
            "snr_db": snr_val,
            "skipped_silent_signal": True,
            "noise_scale": 0.0,
        }

    if noise_rms <= 1e-12:
        _logger.debug("Skipping SNR noise mix because noise RMS is near zero (%.2e).", noise_rms)
        return sig.copy(), {
            "snr_db": snr_val,
            "skipped_silent_noise": True,
            "noise_scale": 0.0,
        }

    desired_noise_rms = sig_rms / (10.0 ** (snr_val / 20.0))
    scale = desired_noise_rms / noise_rms
    mixed = sig.astype(np.float64) + aligned_noise.astype(np.float64) * scale

    peak_normalized = False
    if prevent_clipping:
        peak = float(np.max(np.abs(mixed)))
        if peak > clip_peak and peak > 0:
            mixed = mixed * (clip_peak / peak)
            peak_normalized = True

    return np.asarray(mixed, dtype=sig.dtype), {
        "snr_db": round(snr_val, 4),
        "noise_scale": round(float(scale), 6),
        "peak_normalized": peak_normalized,
    }


def _collect_audio_paths(paths: Sequence[str | Path]) -> list[Path]:
    collected: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_file():
            collected.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in _AUDIO_EXTENSIONS:
                    collected.append(child)
        else:
            raise FileNotFoundError(f"Noise path does not exist: {p}")
    if not collected:
        raise ValueError("No audio files found in the provided noise_paths.")
    return collected


class AddNoise(BaseAugmentation):
    """Add synthetic or recorded environmental noise at a target SNR (dB).

    Supports:
    - Synthetic noise: ``noise_type`` in ``{"white", "gaussian", "pink", "brown"}``.
    - Recorded noise files/directories via ``noise_paths``.
    - Registered resource collections via ``resource`` (e.g. ``"musan"`` or a custom
      registered noise directory).
    """

    def __init__(
        self,
        snr: float | tuple[float, float] = (5.0, 20.0),
        *,
        noise_type: str | None = "gaussian",
        noise_paths: Sequence[str | Path] | str | Path | None = None,
        resource: str | None = None,
        resource_category: str | None = "noise",
        prevent_clipping: bool | None = None,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.snr = validate_range(snr, "snr")
        self.resource = resource
        self.resource_category = resource_category
        self.prevent_clipping = prevent_clipping

        if noise_paths is not None:
            raw_paths = (
                [noise_paths] if isinstance(noise_paths, (str, Path)) else list(noise_paths)
            )
            self.noise_paths: list[str] | None = [str(p) for p in raw_paths]
            self._resolved_files: list[Path] | None = _collect_audio_paths(raw_paths)
            self.noise_type: str | None = None
        elif resource is not None:
            self.noise_paths = None
            self._resolved_files = None
            self.noise_type = None
        else:
            nt = (noise_type or "gaussian").lower()
            if nt not in _SYNTHETIC_NOISE_TYPES:
                raise ValueError(
                    f"noise_type must be one of {_SYNTHETIC_NOISE_TYPES}, got {noise_type!r}."
                )
            self.noise_type = nt
            self.noise_paths = None
            self._resolved_files = None

    def _sample_noise_waveform(
        self,
        audio: Audio,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, str, list[str]]:
        if self._resolved_files is not None:
            chosen = sample_choice(rng, self._resolved_files)
            noise_samples, _ = load_audio(chosen, target_sr=audio.sample_rate)
            return noise_samples, f"file:{chosen.name}", [str(chosen)]

        if self.resource is not None:
            from noise.resources.manager import resources as default_resources

            chosen = default_resources.sample_file(
                self.resource, category=self.resource_category, rng=rng
            )
            noise_samples, _ = load_audio(chosen, target_sr=audio.sample_rate)
            return noise_samples, f"resource:{self.resource}/{chosen.name}", [self.resource]

        num_samples = audio.num_samples
        num_channels = audio.num_channels
        if self.noise_type == "white":
            arr = generate_white_noise(num_samples, num_channels=num_channels, rng=rng)
        elif self.noise_type == "pink":
            arr = generate_pink_noise(num_samples, num_channels=num_channels, rng=rng)
        elif self.noise_type == "brown":
            arr = generate_brown_noise(num_samples, num_channels=num_channels, rng=rng)
        else:
            arr = generate_gaussian_noise(num_samples, num_channels=num_channels, rng=rng)
        return arr, f"synthetic:{self.noise_type}", []

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        snr_db = sample_uniform(rng, self.snr)
        noise_arr, source_desc, used_resources = self._sample_noise_waveform(audio, rng)
        cfg = get_config()
        anti_clip = cfg.prevent_clipping if self.prevent_clipping is None else self.prevent_clipping

        mixed, info = mix_at_snr(
            audio.samples,
            noise_arr,
            snr_db,
            rng=rng,
            prevent_clipping=anti_clip,
            clip_peak=cfg.clip_peak,
        )
        result = audio.clone(samples=mixed)
        if record_history:
            info["source"] = source_desc
            result.record_augmentation(
                self.name,
                info,
                seed=self.seed,
                resources=used_resources or None,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["snr"] = list(self.snr)
        params["noise_type"] = self.noise_type
        params["noise_paths"] = self.noise_paths
        params["resource"] = self.resource
        params["resource_category"] = self.resource_category
        params["prevent_clipping"] = self.prevent_clipping
        return params


class AddWhiteNoise(AddNoise):
    """Add uniform white noise at a target SNR."""

    def __init__(self, snr: float | tuple[float, float] = (5.0, 20.0), **kwargs: Any) -> None:
        kwargs.pop("noise_type", None)
        super().__init__(snr=snr, noise_type="white", **kwargs)


class AddGaussianNoise(AddNoise):
    """Add Gaussian noise at a target SNR."""

    def __init__(self, snr: float | tuple[float, float] = (5.0, 20.0), **kwargs: Any) -> None:
        kwargs.pop("noise_type", None)
        super().__init__(snr=snr, noise_type="gaussian", **kwargs)


class AddPinkNoise(AddNoise):
    """Add 1/f pink noise at a target SNR."""

    def __init__(self, snr: float | tuple[float, float] = (5.0, 20.0), **kwargs: Any) -> None:
        kwargs.pop("noise_type", None)
        super().__init__(snr=snr, noise_type="pink", **kwargs)


class AddBrownNoise(AddNoise):
    """Add 1/f^2 brown noise at a target SNR."""

    def __init__(self, snr: float | tuple[float, float] = (5.0, 20.0), **kwargs: Any) -> None:
        kwargs.pop("noise_type", None)
        super().__init__(snr=snr, noise_type="brown", **kwargs)


class BackgroundNoise(AddNoise):
    """Add recorded environmental background noise from files or a registered resource."""

    def __init__(
        self,
        noise_paths: Sequence[str | Path] | str | Path | None = None,
        *,
        resource: str | None = None,
        snr: float | tuple[float, float] = (5.0, 20.0),
        **kwargs: Any,
    ) -> None:
        if noise_paths is None and resource is None:
            raise ValueError("BackgroundNoise requires either noise_paths or resource.")
        super().__init__(snr=snr, noise_paths=noise_paths, resource=resource, **kwargs)
