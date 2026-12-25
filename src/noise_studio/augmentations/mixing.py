"""Duration matching, seamless looping, crossfading, and multi-track mixing primitives."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.augmentations.volume import db_to_linear
from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.config import get_config
from noise_studio.core.random import make_rng, sample_choice, sample_uniform
from noise_studio.core.serialization import (
    MAX_INLINE_SERIALIZATION_BYTES,
    deserialize_audio,
    serialize_audio,
)
from noise_studio.utils.audio_io import load_audio, resample_audio
from noise_studio.utils.validation import (
    validate_range,
    validate_sample_rate,
    validate_snr,
    validate_waveform,
)


def compute_rms_energy(samples: np.ndarray) -> float:
    """Compute root-mean-square amplitude across all samples."""
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def compute_active_rms(
    samples: np.ndarray,
    *,
    threshold_db: float = -40.0,
    frame_samples: int = 400,
) -> float:
    """Compute RMS over active signal regions exceeding ``threshold_db`` below peak."""
    arr = samples.astype(np.float64)
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-12:
        return 0.0
    mono = np.mean(arr, axis=0) if arr.ndim == 2 else arr
    n = len(mono)
    if n <= frame_samples:
        return compute_rms_energy(arr)

    n_frames = n // frame_samples
    if n_frames == 0:
        return compute_rms_energy(arr)
    framed = mono[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    frame_rms = np.sqrt(np.mean(np.square(framed), axis=1))
    min_rms = peak * db_to_linear(threshold_db)
    active = frame_rms >= min_rms
    if not np.any(active):
        return compute_rms_energy(arr)
    active_samples = framed[active]
    return float(np.sqrt(np.mean(np.square(active_samples))))


def align_audio_channels_and_sr(audio: Audio, target_sr: int, target_channels: int) -> np.ndarray:
    """Resample and channel-match an :class:`Audio` into ``(target_channels, num_samples)``."""
    aligned = audio.resample(target_sr) if audio.sample_rate != target_sr else audio
    matched = aligned.match_channels(target_channels)
    return matched.as_2d().astype(np.float64)


def _apply_boundary_fades(segment: np.ndarray, fade_samples: int) -> np.ndarray:
    if fade_samples <= 1 or segment.shape[1] < 2 * fade_samples:
        return segment
    out: np.ndarray = segment.copy()
    t = np.linspace(0.0, 1.0, fade_samples, dtype=np.float64)
    fade_in = np.sin(0.5 * np.pi * t)
    fade_out = np.cos(0.5 * np.pi * t)
    out[:, :fade_samples] *= fade_in
    out[:, -fade_samples:] *= fade_out
    return out


def _crossfade_loop(segment: np.ndarray, target_samples: int, xfade: int) -> np.ndarray:
    """Repeat ``segment`` using constant-power cosine crossfades to reach ``target_samples``."""
    channels, seg_len = segment.shape
    out_dtype = np.float64 if segment.dtype == np.float64 else np.float32
    if xfade < 2 or seg_len <= 2 * xfade:
        repeats = int(np.ceil(target_samples / seg_len))
        return np.asarray(np.tile(segment, (1, repeats))[:, :target_samples], dtype=out_dtype)

    stride = seg_len - xfade
    n_repeats = int(np.ceil(max(0, target_samples - xfade) / stride))
    total_buf_len = max(target_samples, n_repeats * stride + xfade)
    canvas = np.zeros((channels, total_buf_len), dtype=out_dtype)

    t = np.linspace(0.0, 1.0, xfade, dtype=out_dtype)
    w_in = np.sin(0.5 * np.pi * t)
    w_out = np.cos(0.5 * np.pi * t)

    # First copy
    canvas[:, :seg_len] = segment
    cursor = stride
    while cursor < target_samples:
        # Crossfade tail of canvas[cursor : cursor + xfade] with head of segment[:, :xfade]
        canvas[:, cursor : cursor + xfade] = (
            canvas[:, cursor : cursor + xfade] * w_out + segment[:, :xfade] * w_in
        )
        rem_seg = seg_len - xfade
        end_pos = min(total_buf_len, cursor + seg_len)
        copy_body = end_pos - (cursor + xfade)
        if copy_body > 0:
            canvas[:, cursor + xfade : end_pos] = segment[
                :, xfade : xfade + min(rem_seg, copy_body)
            ]
        cursor += stride

    return np.asarray(canvas[:, :target_samples], dtype=out_dtype)


def fit_audio_duration(
    samples: np.ndarray,
    *,
    source_sr: int,
    target_sr: int,
    target_channels: int,
    target_samples: int,
    loop: bool = True,
    loop_mode: str = "crossfade",
    crossfade_sec: float = 0.05,
    random_start: bool = True,
    short_policy: str = "error",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align sample rate, channels, and exact sample count of a source waveform.

    Supports seamless crossfade looping, basic tiling, boundary fades, random
    start-offset cropping/phase-rotation, and explicit policies when ``loop=False``.
    """
    src_sr = validate_sample_rate(source_sr, "source_sr")
    tgt_sr = validate_sample_rate(target_sr, "target_sr")
    if target_channels < 1 or target_samples < 1:
        raise ValueError("target_channels and target_samples must be >= 1.")
    if loop_mode not in ("crossfade", "basic", "fade"):
        raise ValueError(f"loop_mode must be 'crossfade', 'basic', or 'fade', got {loop_mode!r}.")
    if short_policy not in ("error", "pad_zero", "pad_edge"):
        raise ValueError(
            f"short_policy must be 'error', 'pad_zero', or 'pad_edge', got {short_policy!r}."
        )
    if crossfade_sec < 0.0:
        raise ValueError(f"crossfade_sec must be >= 0, got {crossfade_sec}.")

    gen = rng if rng is not None else np.random.default_rng()
    arr = validate_waveform(samples)

    resampled = src_sr != tgt_sr
    if resampled:
        arr = resample_audio(arr, src_sr, tgt_sr)

    arr_2d = arr[np.newaxis, :] if arr.ndim == 1 else arr

    orig_channels = arr_2d.shape[0]
    channel_converted = orig_channels != target_channels
    if orig_channels == 1 and target_channels > 1:
        arr_2d = np.tile(arr_2d, (target_channels, 1))
    elif orig_channels != target_channels:
        mono = np.mean(arr_2d, axis=0, keepdims=True)
        arr_2d = np.tile(mono, (target_channels, 1))

    work_dtype = np.float64 if arr_2d.dtype == np.float64 else np.float32
    arr_2d = np.asarray(arr_2d, dtype=work_dtype)
    src_len = arr_2d.shape[1]
    meta: dict[str, Any] = {
        "source_sample_rate": src_sr,
        "target_sample_rate": tgt_sr,
        "resampled": resampled,
        "source_channels": orig_channels,
        "target_channels": target_channels,
        "channel_converted": channel_converted,
        "source_samples_aligned": src_len,
        "target_samples": target_samples,
        "loop": loop,
        "loop_mode": loop_mode if (loop and src_len < target_samples) else "none",
        "crossfade_sec": crossfade_sec,
        "random_start": random_start,
        "start_offset_samples": 0,
        "num_loops": 1.0,
    }

    if src_len == target_samples:
        return arr_2d, meta

    if src_len > target_samples:
        offset = int(gen.integers(0, src_len - target_samples + 1)) if random_start else 0
        meta["start_offset_samples"] = offset
        meta["action"] = "cropped"
        return arr_2d[:, offset : offset + target_samples].copy(), meta

    # Source is shorter than target
    if not loop:
        if short_policy == "error":
            raise ValueError(
                f"Source audio ({src_len} samples, {src_len / tgt_sr:.3f}s) is shorter than "
                f"target ({target_samples} samples, {target_samples / tgt_sr:.3f}s) and loop=False. "
                "Set loop=True or short_policy='pad_zero'/'pad_edge'."
            )
        meta["action"] = short_policy
        if short_policy == "pad_zero":
            canvas = np.zeros((target_channels, target_samples), dtype=work_dtype)
            offset = int(gen.integers(0, target_samples - src_len + 1)) if random_start else 0
            canvas[:, offset : offset + src_len] = arr_2d
            meta["start_offset_samples"] = offset
            return canvas, meta
        # pad_edge
        pad_right = target_samples - src_len
        return np.pad(arr_2d, ((0, 0), (0, pad_right)), mode="edge"), meta

    # loop=True
    offset = int(gen.integers(0, src_len)) if (random_start and src_len > 1) else 0
    meta["start_offset_samples"] = offset
    meta["action"] = "looped"
    meta["num_loops"] = round(target_samples / src_len, 3)

    need_len = target_samples + offset

    if loop_mode == "basic" or src_len < 8:
        repeats = int(np.ceil(need_len / src_len))
        return np.asarray(np.tile(arr_2d, (1, repeats))[:, offset:need_len], dtype=work_dtype), meta

    xfade = min(int(round(crossfade_sec * tgt_sr)), src_len // 4)
    if loop_mode == "fade":
        faded = _apply_boundary_fades(arr_2d, xfade) if xfade > 0 else arr_2d
        repeats = int(np.ceil(need_len / src_len))
        return np.asarray(np.tile(faded, (1, repeats))[:, offset:need_len], dtype=work_dtype), meta

    # loop_mode == "crossfade"
    looped = _crossfade_loop(arr_2d, need_len, xfade)
    if offset == 0:
        return np.asarray(looped, dtype=work_dtype), meta
    out_slice = np.array(looped[:, offset:need_len], dtype=work_dtype, copy=True)
    del looped
    return out_slice, meta


def apply_clipping_policy(
    mixed: np.ndarray,
    *,
    policy: str = "limit",
    clip_peak: float = 0.99,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply explicit post-mix clipping policy without silently altering SNR unless hard-clipping."""
    if policy not in ("limit", "normalize", "clip", "none"):
        raise ValueError(
            f"clipping policy must be 'limit', 'normalize', 'clip', or 'none', got {policy!r}."
        )
    if clip_peak <= 0.0:
        raise ValueError(f"clip_peak must be > 0, got {clip_peak}.")

    peak = float(np.max(np.abs(mixed)))
    if policy == "none":
        return mixed, {"clipping_policy": "none", "scale_factor": 1.0, "peak_limited": False}
    if policy == "clip":
        was_clipped = peak > clip_peak
        return np.clip(mixed, -clip_peak, clip_peak), {
            "clipping_policy": "clip",
            "scale_factor": 1.0,
            "hard_clipped": was_clipped,
        }
    if policy == "normalize":
        if peak > 1e-12:
            scale = clip_peak / peak
            return mixed * mixed.dtype.type(scale), {
                "clipping_policy": "normalize",
                "scale_factor": round(scale, 6),
                "peak_limited": True,
            }
        return mixed, {"clipping_policy": "normalize", "scale_factor": 1.0, "peak_limited": False}

    # policy == "limit" (uniform scale down ONLY if peak > clip_peak)
    if peak > clip_peak and peak > 1e-12:
        scale = clip_peak / peak
        return mixed * mixed.dtype.type(scale), {
            "clipping_policy": "limit",
            "scale_factor": round(scale, 6),
            "peak_limited": True,
        }
    return mixed, {"clipping_policy": "limit", "scale_factor": 1.0, "peak_limited": False}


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
    track_rms = compute_rms_energy(track)
    if track_rms <= 1e-12 or reference_rms <= 1e-12:
        return np.zeros_like(track, dtype=np.float64)
    target_rms = reference_rms / (10.0 ** (snr_db / 20.0))
    scaled: np.ndarray = track.astype(np.float64) * (target_rms / track_rms) * db_to_linear(gain_db)
    return scaled


def _apply_source_filter(
    samples_2d: np.ndarray,
    sample_rate: int,
    spec: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Apply optional per-source frequency filtering prior to level scaling."""
    from scipy.signal import butter

    from noise_studio.augmentations.filtering import _apply_sos_filter

    nyquist = 0.5 * sample_rate
    filter_spec = spec.get("filter")
    applied: dict[str, Any] | None = None
    out = samples_2d

    if filter_spec == "telephone":
        eff_high = min(3400.0, 0.95 * nyquist)
        eff_low = min(300.0, 0.5 * eff_high)
        sos = butter(4, [eff_low / nyquist, eff_high / nyquist], btype="bandpass", output="sos")
        out = _apply_sos_filter(out, sos, zero_phase=True)
        applied = {"type": "telephone", "low_hz": eff_low, "high_hz": eff_high}
    elif isinstance(filter_spec, dict):
        ftype = str(filter_spec.get("type", "")).lower()
        order = int(filter_spec.get("order", 4))
        if ftype == "lowpass":
            cutoff = min(float(filter_spec["cutoff_hz"]), 0.95 * nyquist)
            sos = butter(order, cutoff / nyquist, btype="lowpass", output="sos")
            out = _apply_sos_filter(out, sos, zero_phase=True)
            applied = {"type": "lowpass", "cutoff_hz": cutoff}
        elif ftype == "highpass":
            cutoff = min(float(filter_spec["cutoff_hz"]), 0.90 * nyquist)
            sos = butter(order, cutoff / nyquist, btype="highpass", output="sos")
            out = _apply_sos_filter(out, sos, zero_phase=True)
            applied = {"type": "highpass", "cutoff_hz": cutoff}
        elif ftype == "bandpass":
            low = float(filter_spec["low_hz"])
            high = min(float(filter_spec["high_hz"]), 0.95 * nyquist)
            low = min(low, 0.5 * high)
            sos = butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
            out = _apply_sos_filter(out, sos, zero_phase=True)
            applied = {"type": "bandpass", "low_hz": low, "high_hz": high}
        else:
            raise ValueError(f"Unsupported source filter type: {ftype!r}.")

    if "lowpass_hz" in spec and spec["lowpass_hz"] is not None:
        cutoff = min(float(spec["lowpass_hz"]), 0.95 * nyquist)
        sos = butter(4, cutoff / nyquist, btype="lowpass", output="sos")
        out = _apply_sos_filter(out, sos, zero_phase=True)
        applied = {"type": "lowpass", "cutoff_hz": cutoff}
    if "highpass_hz" in spec and spec["highpass_hz"] is not None:
        cutoff = min(float(spec["highpass_hz"]), 0.90 * nyquist)
        sos = butter(4, cutoff / nyquist, btype="highpass", output="sos")
        out = _apply_sos_filter(out, sos, zero_phase=True)
        applied = {"type": "highpass", "cutoff_hz": cutoff}
    if "bandpass_hz" in spec and spec["bandpass_hz"] is not None:
        low_raw, high_raw = spec["bandpass_hz"]
        high = min(float(high_raw), 0.95 * nyquist)
        low = min(float(low_raw), 0.5 * high)
        sos = butter(4, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
        out = _apply_sos_filter(out, sos, zero_phase=True)
        applied = {"type": "bandpass", "low_hz": low, "high_hz": high}

    return out, applied


def _normalize_source_spec(item: Any, default_snr_db: float) -> dict[str, Any]:
    if isinstance(item, dict):
        spec = dict(item)
        if "source" not in spec:
            if "category" in spec:
                spec["source"] = spec.pop("category")
            elif "noise" in spec:
                spec["source"] = spec.pop("noise")
            else:
                raise ValueError("Source dict must define 'source', 'category', or 'noise'.")
    else:
        spec = {"source": item}

    has_snr = spec.get("snr_db") is not None or spec.get("snr") is not None
    has_gain = spec.get("gain_db") is not None
    if has_snr and has_gain:
        raise ValueError(
            "A mixing source cannot specify both 'snr_db'/'snr' and 'gain_db'. Choose one."
        )
    if not has_snr and not has_gain:
        spec["snr_db"] = default_snr_db
    return spec


def _resolve_mixing_source(
    source_val: Any,
    *,
    target_sr: int,
    target_channels: int,
    target_samples: int,
    rng: np.random.Generator,
    default_repo_id: str | None = None,
    default_revision: str | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Resolve one source (Audio, Path, ResourceSelection, synthetic name, or Hub query)."""
    from noise_studio.augmentations.noise import (
        _SYNTHETIC_NOISE_TYPES,
        _collect_audio_paths,
        generate_brown_noise,
        generate_gaussian_noise,
        generate_pink_noise,
        generate_white_noise,
    )
    from noise_studio.resources.categories import ResourceSelection
    from noise_studio.resources.manager import resources as default_resources

    cfg = get_config()

    if isinstance(source_val, Audio):
        return source_val.samples, source_val.sample_rate, {"source": "in_memory"}

    if isinstance(source_val, ResourceSelection):
        if source_val.recordings:
            rec = source_val.sample_recording(rng=rng)
            repo_id = source_val.repo_id or default_repo_id or cfg.hub_repo_id
            revision = source_val.revision or default_revision or cfg.hub_revision
            chosen = default_resources.fetch_hub_recording(rec, repo_id=repo_id, revision=revision)
            arr, orig_sr = load_audio(chosen, target_sr=None)
            return (
                arr,
                orig_sr,
                {
                    "source": f"hub:{rec.recording_id}",
                    "resource_id": rec.recording_id,
                    "dataset": rec.dataset,
                    "repo_id": repo_id,
                    "revision": revision,
                    "source_path": rec.repo_path,
                    "taxonomy_main": rec.taxonomy_main,
                    "taxonomy_subcategory": rec.taxonomy_subcategory,
                    "taxonomy_sound_class": rec.taxonomy_sound_class,
                    "license_status": rec.license_status,
                },
            )
        chosen_file = source_val.sample_file(rng=rng)
        arr, orig_sr = load_audio(chosen_file, target_sr=None)
        return (
            arr,
            orig_sr,
            {
                "source": f"resource:{source_val.resource}/{chosen_file.name}",
                "resource": source_val.resource,
                "category": source_val.category,
                "source_path": str(chosen_file),
            },
        )

    if isinstance(source_val, Path) or (isinstance(source_val, str) and Path(source_val).exists()):
        files = _collect_audio_paths([source_val])
        chosen = sample_choice(rng, files)
        arr, orig_sr = load_audio(chosen, target_sr=None)
        return arr, orig_sr, {"source": f"file:{chosen.name}", "source_path": str(chosen)}

    if isinstance(source_val, str):
        lower_val = source_val.lower()
        if lower_val in _SYNTHETIC_NOISE_TYPES:
            if lower_val == "white":
                arr = generate_white_noise(target_samples, num_channels=target_channels, rng=rng)
            elif lower_val == "pink":
                arr = generate_pink_noise(target_samples, num_channels=target_channels, rng=rng)
            elif lower_val == "brown":
                arr = generate_brown_noise(target_samples, num_channels=target_channels, rng=rng)
            else:
                arr = generate_gaussian_noise(target_samples, num_channels=target_channels, rng=rng)
            return arr, target_sr, {"source": f"synthetic:{lower_val}"}

        if default_resources.has_resource(source_val) and source_val != "noise-resources":
            chosen = default_resources.sample_file(source_val, rng=rng)
            arr, orig_sr = load_audio(chosen, target_sr=None)
            return (
                arr,
                orig_sr,
                {
                    "source": f"resource:{source_val}/{chosen.name}",
                    "resource": source_val,
                    "source_path": str(chosen),
                },
            )

        repo_id = default_repo_id or cfg.hub_repo_id
        revision = default_revision or cfg.hub_revision
        rec = default_resources.resolve_hub_query(
            source_val, rng=rng, repo_id=repo_id, revision=revision
        )
        chosen = default_resources.fetch_hub_recording(rec, repo_id=repo_id, revision=revision)
        arr, orig_sr = load_audio(chosen, target_sr=None)
        return (
            arr,
            orig_sr,
            {
                "source": f"hub:{rec.recording_id}",
                "resource_id": rec.recording_id,
                "dataset": rec.dataset,
                "repo_id": repo_id,
                "revision": revision,
                "source_path": rec.repo_path,
                "taxonomy_main": rec.taxonomy_main,
                "taxonomy_subcategory": rec.taxonomy_subcategory,
                "taxonomy_sound_class": rec.taxonomy_sound_class,
                "license_status": rec.license_status,
            },
        )

    raise TypeError(f"Unsupported mixing source type: {type(source_val).__name__}.")


class MixSources(BaseAugmentation):
    """Mix multiple real and/or synthetic audio sources into a target recording.

    Each element of ``sources`` may be a string (Hub query such as
    ``"environmental.rain"``, synthetic noise name such as ``"pink"``, or file/dir path),
    a :class:`~pathlib.Path`, a :class:`~noise_studio.core.audio.Audio`, a
    :class:`~noise_studio.resources.categories.ResourceSelection`, or a configuration
    ``dict`` specifying per-source controls (``snr_db`` or ``gain_db``, ``loop``,
    ``loop_mode``, ``crossfade_sec``, ``random_start``, ``short_policy``, and
    optional ``filter`` / ``lowpass_hz`` / ``highpass_hz`` / ``bandpass_hz``).
    """

    def __init__(
        self,
        sources: Sequence[Any],
        *,
        default_snr_db: float = 10.0,
        loop: bool = True,
        loop_mode: str = "crossfade",
        crossfade_sec: float = 0.05,
        random_start: bool = True,
        short_policy: str = "error",
        clipping: str = "limit",
        clip_peak: float = 0.99,
        snr_mode: str = "full_rms",
        repo_id: str | None = None,
        revision: str | None = None,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if not sources:
            raise ValueError("MixSources requires at least one source.")
        if snr_mode not in ("full_rms", "active_rms"):
            raise ValueError(f"snr_mode must be 'full_rms' or 'active_rms', got {snr_mode!r}.")
        if loop_mode not in ("crossfade", "basic", "fade"):
            raise ValueError(
                f"loop_mode must be 'crossfade', 'basic', or 'fade', got {loop_mode!r}."
            )
        if short_policy not in ("error", "pad_zero", "pad_edge"):
            raise ValueError(
                f"short_policy must be 'error', 'pad_zero', or 'pad_edge', got {short_policy!r}."
            )
        if crossfade_sec < 0.0:
            raise ValueError(f"crossfade_sec must be >= 0, got {crossfade_sec}.")
        if clipping not in ("limit", "normalize", "clip", "none"):
            raise ValueError(
                f"clipping must be 'limit', 'normalize', 'clip', or 'none', got {clipping!r}."
            )

        self.sources = [_normalize_source_spec(item, default_snr_db) for item in sources]
        self.default_snr_db = float(default_snr_db)
        self.loop = bool(loop)
        self.loop_mode = loop_mode
        self.crossfade_sec = float(crossfade_sec)
        self.random_start = bool(random_start)
        self.short_policy = short_policy
        self.clipping = clipping
        self.clip_peak = float(clip_peak)
        self.snr_mode = snr_mode
        self.repo_id = repo_id
        self.revision = revision

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        target_2d = audio.as_2d()
        target_channels, target_samples = target_2d.shape
        work_dtype = np.float64 if audio.samples.dtype == np.float64 else np.float32
        target_rms = (
            compute_active_rms(target_2d)
            if self.snr_mode == "active_rms"
            else compute_rms_energy(target_2d)
        )

        noise_sum = np.zeros_like(target_2d, dtype=work_dtype)
        source_records: list[dict[str, Any]] = []
        used_resources: list[str] = []
        cached_active_rms: float | None = None

        for spec in self.sources:
            src_arr, src_sr, prov = _resolve_mixing_source(
                spec["source"],
                target_sr=audio.sample_rate,
                target_channels=target_channels,
                target_samples=target_samples,
                rng=rng,
                default_repo_id=spec.get("repo_id", self.repo_id),
                default_revision=spec.get("revision", self.revision),
            )
            src_loop = bool(spec.get("loop", self.loop))
            src_loop_mode = str(spec.get("loop_mode", self.loop_mode))
            src_xfade = float(spec.get("crossfade_sec", self.crossfade_sec))
            src_rand_start = bool(spec.get("random_start", self.random_start))
            src_short_policy = str(spec.get("short_policy", self.short_policy))

            aligned_2d, fit_info = fit_audio_duration(
                src_arr,
                source_sr=src_sr,
                target_sr=audio.sample_rate,
                target_channels=target_channels,
                target_samples=target_samples,
                loop=src_loop,
                loop_mode=src_loop_mode,
                crossfade_sec=src_xfade,
                random_start=src_rand_start,
                short_policy=src_short_policy,
                rng=rng,
            )
            aligned_2d, filter_info = _apply_source_filter(aligned_2d, audio.sample_rate, spec)
            aligned_2d = np.asarray(aligned_2d, dtype=work_dtype)
            shares_caller_audio = isinstance(spec["source"], Audio) and np.shares_memory(
                aligned_2d, src_arr
            )
            del src_arr

            src_rms = compute_rms_energy(aligned_2d)
            rec_entry: dict[str, Any] = {**prov, **fit_info}
            if filter_info is not None:
                rec_entry["filter"] = filter_info

            if spec.get("gain_db") is not None:
                gain_range = validate_range(spec["gain_db"], "gain_db")
                gain_val = sample_uniform(rng, gain_range)
                scale = db_to_linear(gain_val)
                if shares_caller_audio:
                    noise_sum += aligned_2d * work_dtype(scale)
                else:
                    aligned_2d *= work_dtype(scale)
                    noise_sum += aligned_2d
                rec_entry["gain_db"] = round(gain_val, 4)
                rec_entry["scale"] = round(float(scale), 6)
            else:
                snr_raw = spec.get("snr_db") if spec.get("snr_db") is not None else spec.get("snr")
                assert snr_raw is not None
                snr_range = validate_range(snr_raw, "snr_db")
                snr_val = validate_snr(sample_uniform(rng, snr_range))
                rec_entry["snr_db"] = round(snr_val, 4)
                rec_entry["snr_mode"] = str(spec.get("snr_mode", self.snr_mode))

                if rec_entry["snr_mode"] == "active_rms":
                    if cached_active_rms is None:
                        cached_active_rms = compute_active_rms(target_2d)
                    ref_rms = cached_active_rms
                else:
                    ref_rms = target_rms
                if ref_rms <= 1e-12:
                    rec_entry["skipped_silent_target"] = True
                    rec_entry["scale"] = 0.0
                elif src_rms <= 1e-12:
                    rec_entry["skipped_silent_source"] = True
                    rec_entry["scale"] = 0.0
                else:
                    desired_rms = ref_rms / (10.0 ** (snr_val / 20.0))
                    scale = desired_rms / src_rms
                    if shares_caller_audio:
                        noise_sum += aligned_2d * work_dtype(scale)
                    else:
                        aligned_2d *= work_dtype(scale)
                        noise_sum += aligned_2d
                    rec_entry["scale"] = round(float(scale), 6)
            del aligned_2d

            source_records.append(rec_entry)
            rid = prov.get("resource_id") or prov.get("resource") or prov.get("source_path")
            if isinstance(rid, str) and rid and rid not in used_resources:
                used_resources.append(rid)

        noise_sum += target_2d.astype(work_dtype, copy=False)
        mixed_2d, clip_info = apply_clipping_policy(
            noise_sum, policy=self.clipping, clip_peak=self.clip_peak
        )
        out = mixed_2d[0] if audio.samples.ndim == 1 else mixed_2d
        result = audio.clone(samples=np.asarray(out, dtype=audio.samples.dtype))

        if record_history:
            result.record_augmentation(
                self.name,
                {
                    "num_sources": len(source_records),
                    "sources": source_records,
                    **clip_info,
                },
                seed=self.seed,
                resources=used_resources or None,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        from noise_studio.resources.categories import ResourceSelection

        params = super().get_params()
        serialized_sources: list[dict[str, Any]] = []
        remaining_bytes = MAX_INLINE_SERIALIZATION_BYTES
        for spec in self.sources:
            entry = dict(spec)
            src = entry["source"]
            if isinstance(src, Audio):
                entry["source"] = serialize_audio(src, max_bytes=remaining_bytes)
                remaining_bytes -= src.samples.nbytes
            elif isinstance(src, Path):
                entry["source"] = str(src)
            elif isinstance(src, ResourceSelection):
                entry["source"] = {
                    "_type": "resource_selection",
                    "resource": src.resource,
                    "category": src.category,
                    "filename": src.filename,
                    "repo_id": src.repo_id,
                    "revision": src.revision,
                }
            serialized_sources.append(entry)

        params["sources"] = serialized_sources
        params["default_snr_db"] = self.default_snr_db
        params["loop"] = self.loop
        params["loop_mode"] = self.loop_mode
        params["crossfade_sec"] = self.crossfade_sec
        params["random_start"] = self.random_start
        params["short_policy"] = self.short_policy
        params["clipping"] = self.clipping
        params["clip_peak"] = self.clip_peak
        params["snr_mode"] = self.snr_mode
        if self.repo_id is not None:
            params["repo_id"] = self.repo_id
        if self.revision is not None:
            params["revision"] = self.revision
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MixSources:
        """Reconstruct a :class:`MixSources` instance from serialized parameters."""
        from noise_studio.resources.manager import resources as default_resources

        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            raise ValueError(f"Expected type {cls.__name__!r}, got {aug_type!r}.")
        params = dict(data.get("params", {}))
        rebuilt_sources: list[dict[str, Any]] = []
        for raw_entry in params.get("sources", []):
            entry = dict(raw_entry)
            src = entry.get("source")
            if isinstance(src, dict):
                if src.get("_type") == "resource_selection":
                    entry["source"] = default_resources.get(
                        str(src["resource"]),
                        category=src.get("category"),
                        filename=src.get("filename"),
                        repo_id=src.get("repo_id"),
                        revision=src.get("revision"),
                    )
                else:
                    entry["source"] = deserialize_audio(src)
            rebuilt_sources.append(entry)
        params["sources"] = rebuilt_sources
        return cls(**params)


def mix_audio_sources(
    audio: Audio | np.ndarray | str | Path,
    sources: Sequence[Any],
    *,
    sample_rate: int = 16000,
    default_snr_db: float = 10.0,
    loop: bool = True,
    loop_mode: str = "crossfade",
    crossfade_sec: float = 0.05,
    random_start: bool = True,
    short_policy: str = "error",
    clipping: str = "limit",
    clip_peak: float = 0.99,
    snr_mode: str = "full_rms",
    repo_id: str | None = None,
    revision: str | None = None,
    seed: int | None = None,
) -> Audio:
    """Mix one or more background/noise sources into ``audio`` with full provenance."""
    if isinstance(audio, Audio):
        audio_obj = audio
    elif isinstance(audio, (str, Path)):
        audio_obj = Audio.load(audio)
    else:
        audio_obj = Audio(samples=audio, sample_rate=sample_rate)

    transform = MixSources(
        sources=sources,
        default_snr_db=default_snr_db,
        loop=loop,
        loop_mode=loop_mode,
        crossfade_sec=crossfade_sec,
        random_start=random_start,
        short_policy=short_policy,
        clipping=clipping,
        clip_peak=clip_peak,
        snr_mode=snr_mode,
        repo_id=repo_id,
        revision=revision,
        seed=seed,
    )
    return transform.apply(audio_obj, make_rng(seed), record_history=True)
