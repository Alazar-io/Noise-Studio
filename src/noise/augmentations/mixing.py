"""Low-level multi-track audio alignment and mixing primitives."""

from __future__ import annotations

import numpy as np

from noise.augmentations.noise import compute_rms
from noise.augmentations.volume import db_to_linear
from noise.core.audio import Audio


def align_audio_channels_and_sr(audio: Audio, target_sr: int, target_channels: int) -> np.ndarray:
    """Resample and channel-match an :class:`Audio` into ``(target_channels, num_samples)``."""
    aligned = audio.resample(target_sr) if audio.sample_rate != target_sr else audio
    matched = aligned.match_channels(target_channels)
    return matched.as_2d().astype(np.float64)


def place_segment(
    canvas_samples: int,
    segment_2d: np.ndarray,
    start_sample: int,
) -> np.ndarray:
    """Place a ``(C, L)`` segment onto a zero canvas of shape ``(C, canvas_samples)``."""
    channels, seg_len = segment_2d.shape
    canvas = np.zeros((channels, canvas_samples), dtype=np.float64)
    if start_sample >= canvas_samples or start_sample + seg_len <= 0:
        return canvas

    dst_start = max(0, start_sample)
    src_start = max(0, -start_sample)
    copy_len = min(canvas_samples - dst_start, seg_len - src_start)
    if copy_len > 0:
        canvas[:, dst_start : dst_start + copy_len] = segment_2d[
            :, src_start : src_start + copy_len
        ]
    return canvas


def scale_to_relative_rms(
    reference_rms: float,
    track: np.ndarray,
    snr_db: float,
    gain_db: float = 0.0,
) -> np.ndarray:
    """Scale ``track`` so its RMS sits ``snr_db`` below ``reference_rms`` plus ``gain_db``."""
    track_rms = compute_rms(track)
    if track_rms <= 1e-12 or reference_rms <= 1e-12:
        return np.zeros_like(track, dtype=np.float64)
    target_rms = reference_rms / (10.0 ** (snr_db / 20.0))
    scaled: np.ndarray = track.astype(np.float64) * (target_rms / track_rms) * db_to_linear(gain_db)
    return scaled
