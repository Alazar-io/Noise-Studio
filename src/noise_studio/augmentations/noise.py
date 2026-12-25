"""Environmental noise synthesis and SNR-controlled noise mixing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft as scipy_fft

from noise_studio.augmentations.mixing import (
    apply_clipping_policy,
    compute_active_rms,
    fit_audio_duration,
)
from noise_studio.augmentations.volume import db_to_linear
from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.config import get_config
from noise_studio.core.random import sample_choice, sample_uniform
from noise_studio.core.serialization import (
    MAX_INLINE_SERIALIZATION_BYTES,
    deserialize_audio,
    serialize_audio,
)
from noise_studio.resources.categories import ResourceSelection
from noise_studio.resources.hub import HubRecording
from noise_studio.utils.audio_io import load_audio
from noise_studio.utils.logging import get_logger
from noise_studio.utils.validation import validate_range, validate_snr, validate_waveform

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
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    """Generate uniform white noise normalized to unit RMS."""
    if num_samples <= 0 or num_channels <= 0:
        raise ValueError("num_samples and num_channels must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    shape = (num_samples,) if num_channels == 1 else (num_channels, num_samples)
    out_dtype = np.dtype(dtype)
    raw: np.ndarray
    if out_dtype == np.float32:
        raw = gen.random(size=shape, dtype=np.float32)
        raw *= np.float32(2.0)
        raw -= np.float32(1.0)
    else:
        raw = gen.uniform(-1.0, 1.0, size=shape)
    rms = compute_rms(raw)
    if rms > 0:
        raw /= out_dtype.type(rms)
    return np.asarray(raw, dtype=out_dtype)


def generate_gaussian_noise(
    num_samples: int,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    """Generate zero-mean, unit-RMS Gaussian noise."""
    if num_samples <= 0 or num_channels <= 0:
        raise ValueError("num_samples and num_channels must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    shape = (num_samples,) if num_channels == 1 else (num_channels, num_samples)
    out_dtype = np.dtype(dtype)
    raw = (
        gen.standard_normal(size=shape, dtype=np.float32)
        if out_dtype == np.float32
        else gen.standard_normal(size=shape)
    )
    rms = compute_rms(raw)
    if rms > 0:
        raw /= out_dtype.type(rms)
    return np.asarray(raw, dtype=out_dtype)


def _generate_colored_noise(
    num_samples: int,
    exponent: float,
    *,
    num_channels: int = 1,
    rng: np.random.Generator | None = None,
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    """Generate 1/f^exponent colored noise in the frequency domain, unit-RMS."""
    if num_samples <= 0 or num_channels <= 0:
        raise ValueError("num_samples and num_channels must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    shape = (num_samples,) if num_channels == 1 else (num_channels, num_samples)
    out_dtype = np.dtype(dtype)
    work_dtype = np.float32 if out_dtype == np.float32 else np.float64
    white = (
        gen.standard_normal(size=shape, dtype=np.float32)
        if work_dtype == np.float32
        else gen.standard_normal(size=shape)
    )
    if num_samples == 1:
        return np.asarray(white, dtype=out_dtype)

    freqs = scipy_fft.rfftfreq(num_samples).astype(work_dtype, copy=False)
    scale = np.ones_like(freqs, dtype=work_dtype)
    nonzero = freqs > 0
    scale[nonzero] = np.power(freqs[nonzero], -exponent / 2.0).astype(work_dtype, copy=False)
    scale[0] = 0.0  # remove DC offset
    del freqs, nonzero

    spectrum = scipy_fft.rfft(white, axis=-1, overwrite_x=True)
    del white
    spectrum *= scale
    del scale
    colored = scipy_fft.irfft(spectrum, n=num_samples, axis=-1, overwrite_x=True)
    del spectrum
    rms = compute_rms(colored)
    if rms > 0:
        colored /= out_dtype.type(rms)
    return np.asarray(colored, dtype=out_dtype)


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
    source_sr: int | None = None,
    target_sr: int | None = None,
    loop: bool = True,
    loop_mode: str = "crossfade",
    crossfade_sec: float = 0.05,
    random_start: bool = True,
    short_policy: str = "error",
    clipping: str | None = None,
    snr_mode: str = "full_rms",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mix ``noise_arr`` into ``signal`` at an exact target SNR (dB).

    Uses ``SNR_dB = 20 * log10(RMS_signal / RMS_scaled_noise)``, where
    ``RMS_signal`` uses either full duration (``"full_rms"``) or active frames
    (``"active_rms"``).
    """
    snr_val = validate_snr(snr_db)
    sig = validate_waveform(signal)
    gen = rng if rng is not None else np.random.default_rng()

    target_channels = 1 if sig.ndim == 1 else sig.shape[0]
    target_samples = sig.shape[-1]

    fit_info: dict[str, Any] = {}
    if source_sr is not None and target_sr is not None:
        aligned_noise, fit_info = fit_audio_duration(
            noise_arr,
            source_sr=source_sr,
            target_sr=target_sr,
            target_channels=target_channels,
            target_samples=target_samples,
            loop=loop,
            loop_mode=loop_mode,
            crossfade_sec=crossfade_sec,
            random_start=random_start,
            short_policy=short_policy,
            rng=gen,
        )
    elif loop_mode == "crossfade" and (loop or noise_arr.shape[-1] >= target_samples):
        sr_eff = target_sr or source_sr or 16000
        aligned_noise, fit_info = fit_audio_duration(
            noise_arr,
            source_sr=sr_eff,
            target_sr=sr_eff,
            target_channels=target_channels,
            target_samples=target_samples,
            loop=loop,
            loop_mode=loop_mode,
            crossfade_sec=crossfade_sec,
            random_start=random_start,
            short_policy=short_policy,
            rng=gen,
        )
    else:
        aligned_noise = _fit_noise_length_and_channels(
            noise_arr, target_channels=target_channels, target_samples=target_samples, rng=gen
        )

    if sig.ndim == 1:
        aligned_noise = aligned_noise[0]

    if snr_mode == "active_rms":
        sig_rms = compute_active_rms(sig)
    elif snr_mode == "full_rms":
        sig_rms = compute_rms(sig)
    else:
        raise ValueError(f"snr_mode must be 'full_rms' or 'active_rms', got {snr_mode!r}.")

    noise_rms = compute_rms(aligned_noise)

    if sig_rms <= 1e-12:
        if silent_signal_policy == "raise":
            raise ValueError("Cannot mix noise at a target SNR into a silent signal.")
        _logger.debug("Skipping SNR noise mix because signal RMS is near zero (%.2e).", sig_rms)
        return sig.copy(), {
            "snr_db": snr_val,
            "snr_mode": snr_mode,
            "skipped_silent_signal": True,
            "noise_scale": 0.0,
            **fit_info,
        }

    if noise_rms <= 1e-12:
        _logger.debug("Skipping SNR noise mix because noise RMS is near zero (%.2e).", noise_rms)
        return sig.copy(), {
            "snr_db": snr_val,
            "snr_mode": snr_mode,
            "skipped_silent_noise": True,
            "noise_scale": 0.0,
            **fit_info,
        }

    desired_noise_rms = sig_rms / (10.0 ** (snr_val / 20.0))
    scale = desired_noise_rms / noise_rms
    mixed = sig.astype(np.float64) + aligned_noise.astype(np.float64) * scale

    effective_policy = (
        clipping if clipping is not None else ("normalize" if prevent_clipping else "none")
    )
    mixed, clip_info = apply_clipping_policy(mixed, policy=effective_policy, clip_peak=clip_peak)

    return np.asarray(mixed, dtype=sig.dtype), {
        "snr_db": round(snr_val, 4),
        "snr_mode": snr_mode,
        "noise_scale": round(float(scale), 6),
        **fit_info,
        **clip_info,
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
    """Add synthetic or recorded environmental noise at a target SNR or gain (dB).

    Supports:
    - Synthetic noise: ``noise_type`` in ``{"white", "gaussian", "pink", "brown"}``.
    - Semantic Hugging Face Hub queries: ``"environmental.rain"``, ``"music.classical"``,
      ``"speech.librivox"``, etc. resolved lazily on first application.
    - Recorded noise files/directories via ``noise_paths`` or ``noise``.
    - Registered resource collections via ``resource`` or a
      :class:`~noise_studio.resources.categories.ResourceSelection` from
      ``noise_studio.resources.get(...)`` passed as ``noise``.
    """

    def __init__(
        self,
        snr: float | tuple[float, float] = (5.0, 20.0),
        *,
        snr_db: float | tuple[float, float] | None = None,
        gain_db: float | tuple[float, float] | None = None,
        noise: ResourceSelection
        | Audio
        | np.ndarray
        | Sequence[str | Path]
        | str
        | Path
        | None = None,
        noise_type: str | None = "gaussian",
        noise_paths: Sequence[str | Path] | str | Path | None = None,
        resource: str | None = None,
        resource_category: str | None = "noise",
        category: str | None = None,
        resource_filename: str | None = None,
        hub_query: str | None = None,
        hub_repo_id: str | None = None,
        hub_revision: str | None = None,
        prevent_clipping: bool | None = None,
        loop: bool = True,
        loop_mode: str = "crossfade",
        crossfade_sec: float = 0.05,
        random_start: bool = True,
        short_policy: str = "error",
        clipping: str | None = None,
        snr_mode: str = "full_rms",
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        snr_is_default = tuple(snr) == (5.0, 20.0) if isinstance(snr, (tuple, list)) else False
        if gain_db is not None and (snr_db is not None or not snr_is_default):
            raise ValueError("Specify either snr/snr_db or gain_db, not both.")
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
        if clipping is not None and clipping not in ("limit", "normalize", "clip", "none"):
            raise ValueError(
                f"clipping must be 'limit', 'normalize', 'clip', or 'none', got {clipping!r}."
            )

        effective_snr = snr_db if snr_db is not None else snr
        self.snr = validate_range(effective_snr, "snr")
        self.gain_db: tuple[float, float] | None = (
            validate_range(gain_db, "gain_db") if gain_db is not None else None
        )
        effective_category = category if category is not None else resource_category
        self.prevent_clipping = prevent_clipping
        self.loop = bool(loop)
        self.loop_mode = loop_mode
        self.crossfade_sec = float(crossfade_sec)
        self.random_start = bool(random_start)
        self.short_policy = short_policy
        self.clipping = clipping
        self.snr_mode = snr_mode

        self._selection: ResourceSelection | None = None
        self._memory_audio: Audio | None = None
        self.resource: str | None = resource
        self.resource_category: str | None = effective_category
        self.resource_filename: str | None = resource_filename
        self.hub_query: str | None = hub_query
        self.hub_repo_id: str | None = hub_repo_id
        self.hub_revision: str | None = hub_revision
        self.noise_paths: list[str] | None = None
        self._resolved_files: list[Path] | None = None
        self.noise_type: str | None = None

        if isinstance(noise, ResourceSelection):
            self._selection = noise
            self.resource = noise.resource
            self.resource_category = noise.category if category is None else category
            if resource_filename is None:
                self.resource_filename = noise.filename
            if noise.repo_id is not None and self.hub_repo_id is None:
                self.hub_repo_id = noise.repo_id
            if noise.revision is not None and self.hub_revision is None:
                self.hub_revision = noise.revision
        elif isinstance(noise, Audio):
            self._memory_audio = noise.clone()
        elif isinstance(noise, np.ndarray):
            self._memory_audio = Audio(
                samples=validate_waveform(noise),
                sample_rate=sample_rate or get_config().default_sample_rate,
            )
        elif hub_query is not None:
            self.hub_query = hub_query
        elif noise is not None and noise_paths is None and resource is None:
            if isinstance(noise, str) and not Path(noise).exists():
                lower_noise = noise.lower()
                from noise_studio.resources.manager import resources as default_resources

                if lower_noise in _SYNTHETIC_NOISE_TYPES:
                    self.noise_type = lower_noise
                elif default_resources.has_resource(noise):
                    self.resource = noise
                elif (
                    "/" in noise or "\\" in noise or Path(noise).suffix.lower() in _AUDIO_EXTENSIONS
                ):
                    raw_paths: list[str | Path] = [noise]
                    self.noise_paths = [str(p) for p in raw_paths]
                    self._resolved_files = _collect_audio_paths(raw_paths)
                else:
                    self.hub_query = noise
            else:
                raw_paths = [noise] if isinstance(noise, (str, Path)) else list(noise)
                self.noise_paths = [str(p) for p in raw_paths]
                self._resolved_files = _collect_audio_paths(raw_paths)
        elif noise_paths is not None:
            raw_paths = [noise_paths] if isinstance(noise_paths, (str, Path)) else list(noise_paths)
            self.noise_paths = [str(p) for p in raw_paths]
            self._resolved_files = _collect_audio_paths(raw_paths)
        elif resource is not None:
            self.resource = resource
        else:
            nt = (noise_type or "gaussian").lower()
            if nt not in _SYNTHETIC_NOISE_TYPES:
                raise ValueError(
                    f"noise_type must be one of {_SYNTHETIC_NOISE_TYPES}, got {noise_type!r}."
                )
            self.noise_type = nt

    def _recording_provenance(
        self, rec: HubRecording, repo_id: str | None, revision: str | None
    ) -> dict[str, Any]:
        cfg = get_config()
        return {
            "resource_id": rec.recording_id,
            "dataset": rec.dataset,
            "repo_id": repo_id or cfg.hub_repo_id,
            "revision": revision or cfg.hub_revision,
            "source_path": rec.repo_path,
            "taxonomy_main": rec.taxonomy_main,
            "taxonomy_subcategory": rec.taxonomy_subcategory,
            "taxonomy_sound_class": rec.taxonomy_sound_class,
            "license_status": rec.license_status,
        }

    def _sample_noise_waveform(
        self,
        audio: Audio,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, int, str, list[str], dict[str, Any]]:
        if self._memory_audio is not None:
            return (
                self._memory_audio.samples,
                self._memory_audio.sample_rate,
                "in_memory",
                [],
                {},
            )

        if self._resolved_files is not None:
            chosen = sample_choice(rng, self._resolved_files)
            noise_samples, orig_sr = load_audio(chosen, target_sr=None)
            return (
                noise_samples,
                orig_sr,
                f"file:{chosen.name}",
                [str(chosen)],
                {"source_path": str(chosen)},
            )

        if self._selection is not None and self._selection.recordings:
            from noise_studio.resources.manager import resources as default_resources

            rec = self._selection.sample_recording(rng=rng)
            repo_id = self.hub_repo_id or self._selection.repo_id
            revision = self.hub_revision or self._selection.revision
            chosen = default_resources.fetch_hub_recording(rec, repo_id=repo_id, revision=revision)
            noise_samples, orig_sr = load_audio(chosen, target_sr=None)
            prov = self._recording_provenance(rec, repo_id, revision)
            return (
                noise_samples,
                orig_sr,
                f"hub:{rec.recording_id}",
                [rec.recording_id],
                prov,
            )

        if self._selection is not None and self._selection.files:
            chosen = self._selection.sample_file(rng=rng)
            noise_samples, orig_sr = load_audio(chosen, target_sr=None)
            return (
                noise_samples,
                orig_sr,
                f"resource:{self.resource}/{chosen.name}",
                [self.resource or ""],
                {"source_path": str(chosen)},
            )

        if self.hub_query is not None:
            from noise_studio.resources.manager import resources as default_resources

            rec = default_resources.resolve_hub_query(
                self.hub_query,
                rng=rng,
                repo_id=self.hub_repo_id,
                revision=self.hub_revision,
            )
            chosen = default_resources.fetch_hub_recording(
                rec,
                repo_id=self.hub_repo_id,
                revision=self.hub_revision,
            )
            noise_samples, orig_sr = load_audio(chosen, target_sr=None)
            prov = self._recording_provenance(rec, self.hub_repo_id, self.hub_revision)
            return (
                noise_samples,
                orig_sr,
                f"hub:{rec.recording_id}",
                [rec.recording_id],
                prov,
            )

        if self.resource is not None:
            from noise_studio.resources.manager import resources as default_resources

            if self.resource == "noise-resources":
                rec = default_resources.resolve_hub_query(
                    self.resource_category or "environmental",
                    rng=rng,
                    repo_id=self.hub_repo_id,
                    revision=self.hub_revision,
                )
                chosen = default_resources.fetch_hub_recording(
                    rec,
                    repo_id=self.hub_repo_id,
                    revision=self.hub_revision,
                )
                noise_samples, orig_sr = load_audio(chosen, target_sr=None)
                prov = self._recording_provenance(rec, self.hub_repo_id, self.hub_revision)
                return (
                    noise_samples,
                    orig_sr,
                    f"hub:{rec.recording_id}",
                    [rec.recording_id],
                    prov,
                )

            chosen = default_resources.sample_file(
                self.resource,
                category=self.resource_category,
                filename=self.resource_filename,
                rng=rng,
            )
            noise_samples, orig_sr = load_audio(chosen, target_sr=None)
            return (
                noise_samples,
                orig_sr,
                f"resource:{self.resource}/{chosen.name}",
                [self.resource],
                {"source_path": str(chosen)},
            )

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
        return arr, audio.sample_rate, f"synthetic:{self.noise_type}", [], {}

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        noise_arr, orig_sr, source_desc, used_resources, provenance = self._sample_noise_waveform(
            audio, rng
        )
        cfg = get_config()
        anti_clip = cfg.prevent_clipping if self.prevent_clipping is None else self.prevent_clipping
        effective_clipping = (
            self.clipping if self.clipping is not None else ("normalize" if anti_clip else "none")
        )

        if self.gain_db is not None:
            gain_val = sample_uniform(rng, self.gain_db)
            target_channels = 1 if audio.samples.ndim == 1 else audio.samples.shape[0]
            aligned_noise, fit_info = fit_audio_duration(
                noise_arr,
                source_sr=orig_sr,
                target_sr=audio.sample_rate,
                target_channels=target_channels,
                target_samples=audio.num_samples,
                loop=self.loop,
                loop_mode=self.loop_mode,
                crossfade_sec=self.crossfade_sec,
                random_start=self.random_start,
                short_policy=self.short_policy,
                rng=rng,
            )
            aligned_arr = aligned_noise[0] if audio.samples.ndim == 1 else aligned_noise
            scale = db_to_linear(gain_val)
            mixed_f64 = audio.samples.astype(np.float64) + aligned_arr.astype(np.float64) * scale
            mixed_f64, clip_info = apply_clipping_policy(
                mixed_f64, policy=effective_clipping, clip_peak=cfg.clip_peak
            )
            mixed = np.asarray(mixed_f64, dtype=audio.samples.dtype)
            info: dict[str, Any] = {
                "gain_db": round(gain_val, 4),
                "noise_scale": round(float(scale), 6),
                **fit_info,
                **clip_info,
            }
        else:
            snr_db = sample_uniform(rng, self.snr)
            mixed, info = mix_at_snr(
                audio.samples,
                noise_arr,
                snr_db,
                rng=rng,
                prevent_clipping=anti_clip,
                clip_peak=cfg.clip_peak,
                source_sr=orig_sr,
                target_sr=audio.sample_rate,
                loop=self.loop,
                loop_mode=self.loop_mode,
                crossfade_sec=self.crossfade_sec,
                random_start=self.random_start,
                short_policy=self.short_policy,
                clipping=effective_clipping,
                snr_mode=self.snr_mode,
            )

        result = audio.clone(samples=mixed)
        if record_history:
            info["source"] = source_desc
            if self.resource is not None:
                info["resource"] = self.resource
                if self.resource_category is not None:
                    info["category"] = self.resource_category
            if self.hub_query is not None:
                info["hub_query"] = self.hub_query
            if provenance:
                info.update(provenance)
            result.record_augmentation(
                self.name,
                info,
                seed=self.seed,
                resources=used_resources or None,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        if self.gain_db is not None:
            params["gain_db"] = list(self.gain_db)
        else:
            params["snr"] = list(self.snr)
        params["noise_type"] = self.noise_type
        params["noise_paths"] = self.noise_paths
        params["resource"] = self.resource
        params["resource_category"] = self.resource_category
        if self.resource_filename is not None:
            params["resource_filename"] = self.resource_filename
        if self.hub_query is not None:
            params["hub_query"] = self.hub_query
        if self.hub_repo_id is not None:
            params["hub_repo_id"] = self.hub_repo_id
        if self.hub_revision is not None:
            params["hub_revision"] = self.hub_revision
        params["prevent_clipping"] = self.prevent_clipping
        params["loop"] = self.loop
        params["loop_mode"] = self.loop_mode
        params["crossfade_sec"] = self.crossfade_sec
        params["random_start"] = self.random_start
        params["short_policy"] = self.short_policy
        if self.clipping is not None:
            params["clipping"] = self.clipping
        params["snr_mode"] = self.snr_mode
        if self._memory_audio is not None:
            params["noise"] = serialize_audio(
                self._memory_audio, max_bytes=MAX_INLINE_SERIALIZATION_BYTES
            )
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AddNoise:
        """Reconstruct an :class:`AddNoise` instance from serialized parameters."""
        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            raise ValueError(f"Expected type {cls.__name__!r}, got {aug_type!r}.")
        params = dict(data.get("params", {}))
        raw_noise = params.get("noise")
        if isinstance(raw_noise, dict):
            params["noise"] = deserialize_audio(raw_noise)
        return cls(**params)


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
        noise_paths: ResourceSelection | Sequence[str | Path] | str | Path | None = None,
        *,
        noise: ResourceSelection | Sequence[str | Path] | str | Path | None = None,
        resource: str | None = None,
        snr: float | tuple[float, float] = (5.0, 20.0),
        snr_db: float | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(noise_paths, ResourceSelection) and noise is None:
            noise = noise_paths
            noise_paths = None
        if noise is None and noise_paths is None and resource is None:
            raise ValueError("BackgroundNoise requires noise, noise_paths, or resource.")
        super().__init__(
            snr=snr,
            snr_db=snr_db,
            noise=noise,
            noise_paths=noise_paths,  # type: ignore[arg-type]
            resource=resource,
            **kwargs,
        )
