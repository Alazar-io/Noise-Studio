"""Audio I/O and resampling utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from noise_studio.exceptions import AudioValidationError
from noise_studio.utils.validation import validate_sample_rate, validate_waveform


def resample_audio(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resample a 1D or 2D (channels, samples) waveform using polyphase filtering."""
    orig_sr = validate_sample_rate(orig_sr, "orig_sr")
    target_sr = validate_sample_rate(target_sr, "target_sr")
    arr = validate_waveform(samples)
    if orig_sr == target_sr:
        copied: np.ndarray = arr.copy()
        return copied

    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    resampled = resample_poly(arr, up=up, down=down, axis=-1)
    out: np.ndarray = np.asarray(resampled, dtype=arr.dtype)
    return out


def load_audio(
    path: str | Path,
    *,
    target_sr: int | None = None,
    mono: bool = False,
    dtype: str = "float32",
) -> tuple[np.ndarray, int]:
    """Load an audio file into a channels-first (or 1D mono) float array.

    Args:
        path: Path to the audio file.
        target_sr: Optional target sample rate to resample to.
        mono: If True, average multi-channel audio to 1D mono.
        dtype: Target floating-point dtype (``"float32"`` or ``"float64"``).

    Returns:
        Tuple of ``(samples, sample_rate)``. Mono audio has shape ``(N,)``;
        multi-channel audio has shape ``(C, N)``.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    data, sr = sf.read(str(file_path), dtype=dtype, always_2d=True)
    # soundfile returns (num_samples, channels); convert to channels-first
    samples = np.ascontiguousarray(data.T)

    if samples.shape[1] == 0:
        raise AudioValidationError(f"Audio file is empty: {file_path}")

    if mono and samples.shape[0] > 1:
        samples = np.mean(samples, axis=0, dtype=samples.dtype)
    elif samples.shape[0] == 1:
        samples = samples[0]

    sr_int = validate_sample_rate(sr)
    if target_sr is not None:
        target_sr_int = validate_sample_rate(target_sr, "target_sr")
        if target_sr_int != sr_int:
            samples = resample_audio(samples, sr_int, target_sr_int)
            sr_int = target_sr_int

    return samples, sr_int


def save_audio(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int,
    *,
    subtype: str | None = None,
) -> Path:
    """Save a 1D or 2D (channels, samples) waveform to disk."""
    sr = validate_sample_rate(sample_rate)
    arr = validate_waveform(samples)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # soundfile expects (num_samples,) or (num_samples, channels)
    to_write = arr.T if arr.ndim == 2 else arr
    sf.write(str(out_path), to_write, sr, subtype=subtype)
    return out_path


def get_audio_info(path: str | Path) -> dict[str, Any]:
    """Read metadata of an audio file without loading samples into memory."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    info = sf.info(str(file_path))
    return {
        "path": str(file_path),
        "sample_rate": int(info.samplerate),
        "num_channels": int(info.channels),
        "num_samples": int(info.frames),
        "duration": float(info.duration),
        "format": str(info.format),
        "subtype": str(info.subtype),
    }
