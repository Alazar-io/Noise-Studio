"""Validation utilities for waveforms, sample rates, and augmentation parameters."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from noise_studio.exceptions import AudioValidationError


def validate_sample_rate(sample_rate: Any, name: str = "sample_rate") -> int:
    """Validate that a sample rate is a positive integer."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise AudioValidationError(
            f"{name} must be a positive integer, got {type(sample_rate).__name__}."
        )
    sr = int(sample_rate)
    if sr <= 0:
        raise AudioValidationError(f"{name} must be > 0, got {sr}.")
    return sr


def validate_probability(p: Any, name: str = "p") -> float:
    """Validate that a probability lies in [0.0, 1.0]."""
    if isinstance(p, bool) or not isinstance(p, (int, float, np.number)):
        raise ValueError(f"{name} must be a float in [0.0, 1.0], got {type(p).__name__}.")
    val = float(p)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {val}.")
    return val


def validate_snr(snr: Any, name: str = "snr") -> float:
    """Validate a finite signal-to-noise ratio in dB."""
    if isinstance(snr, bool) or not isinstance(snr, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number (dB), got {type(snr).__name__}.")
    val = float(snr)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (dB), got {val}.")
    return val


def validate_range(
    value: float | int | tuple[float | int, float | int] | list[float | int],
    name: str = "value",
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    allow_equal: bool = True,
) -> tuple[float, float]:
    """Normalize and validate a scalar or (low, high) numeric range."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} sequence must have length 2, got {len(value)}.")
        raw_low, raw_high = value[0], value[1]
    else:
        raw_low = raw_high = value

    if isinstance(raw_low, bool) or isinstance(raw_high, bool):
        raise ValueError(f"{name} bounds must be numeric, not bool.")
    if not isinstance(raw_low, (int, float, np.number)) or not isinstance(
        raw_high, (int, float, np.number)
    ):
        raise ValueError(f"{name} bounds must be numeric.")

    low, high = float(raw_low), float(raw_high)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{name} bounds must be finite, got ({low}, {high}).")

    if allow_equal:
        if low > high:
            raise ValueError(f"{name} lower bound ({low}) cannot exceed upper bound ({high}).")
    else:
        if low >= high:
            raise ValueError(
                f"{name} lower bound ({low}) must be strictly less than upper bound ({high})."
            )

    if min_val is not None and low < min_val:
        raise ValueError(f"{name} lower bound ({low}) must be >= {min_val}.")
    if max_val is not None and high > max_val:
        raise ValueError(f"{name} upper bound ({high}) must be <= {max_val}.")

    return low, high


def validate_waveform(
    samples: Any,
    *,
    allow_empty: bool = False,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Validate and convert an audio waveform to a contiguous floating-point array.

    Supports 1D ``(num_samples,)`` or 2D ``(channels, num_samples)`` arrays.
    Integer PCM arrays (e.g., ``int16``, ``int32``, ``uint8``) are scaled into
    the canonical ``[-1.0, 1.0]`` floating-point range.
    """
    arr = np.asarray(samples)
    if arr.ndim not in (1, 2):
        raise AudioValidationError(
            f"Audio waveform must be 1D (samples,) or 2D (channels, samples), got shape {arr.shape}."
        )

    if arr.size == 0 or (arr.ndim == 2 and (arr.shape[0] == 0 or arr.shape[1] == 0)):
        if not allow_empty:
            raise AudioValidationError("Audio waveform cannot be empty.")
        return np.asarray(arr, dtype=dtype)

    if np.issubdtype(arr.dtype, np.bool_) or np.issubdtype(arr.dtype, np.complexfloating):
        raise AudioValidationError(f"Unsupported audio dtype: {arr.dtype}.")

    target_dtype = np.dtype(dtype)
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint8:
            arr = (arr.astype(target_dtype) - 128.0) / 128.0
        elif arr.dtype == np.int8:
            arr = arr.astype(target_dtype) / 128.0
        elif arr.dtype == np.int16:
            arr = arr.astype(target_dtype) / 32768.0
        elif arr.dtype == np.int32:
            arr = arr.astype(target_dtype) / 2147483648.0
        else:
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            arr = arr.astype(target_dtype) / scale
    elif np.issubdtype(arr.dtype, np.floating):
        arr = np.asarray(arr, dtype=target_dtype)
    else:
        raise AudioValidationError(f"Unsupported audio dtype: {arr.dtype}.")

    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("Audio waveform contains NaN or infinite values.")

    return np.ascontiguousarray(arr)
