"""Room impulse response (RIR) reverberation augmentation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from noise_studio.augmentations.noise import _collect_audio_paths
from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_choice, sample_uniform
from noise_studio.core.serialization import deserialize_ndarray, serialize_ndarray
from noise_studio.utils.audio_io import load_audio, resample_audio
from noise_studio.utils.validation import validate_range, validate_sample_rate, validate_waveform


def generate_synthetic_rir(
    sample_rate: int,
    *,
    rt60: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a synthetic diffuse exponential-decay room impulse response.

    Includes a direct-path impulse followed by early reflections and a late
    exponentially decaying diffuse tail parameterized by ``rt60`` (seconds).
    """
    sr = validate_sample_rate(sample_rate)
    if rt60 <= 0.0:
        raise ValueError(f"rt60 must be > 0, got {rt60}.")
    gen = rng if rng is not None else np.random.default_rng()

    length = max(32, int(round(rt60 * 1.2 * sr)))
    rir = np.zeros(length, dtype=np.float32)
    rir[0] = 1.0

    # Early reflections between 5 ms and 60 ms
    t = np.arange(length, dtype=np.float64) / sr
    decay = np.exp(-6.9078 * t / rt60)
    diffuse = gen.standard_normal(length) * decay * 0.25
    diffuse[0] = 1.0

    n_early = min(8, max(2, length // 200))
    early_min = min(length - 1, max(1, int(0.005 * sr)))
    early_max = min(length, max(early_min + 1, int(0.060 * sr)))
    for _ in range(n_early):
        idx = int(gen.integers(early_min, early_max))
        diffuse[idx] += float(gen.uniform(0.15, 0.45)) * float(decay[idx])

    norm = float(np.sqrt(np.sum(np.square(diffuse))))
    if norm > 0:
        diffuse = diffuse / norm
    return np.asarray(diffuse, dtype=np.float32)


class Reverb(BaseAugmentation):
    """Apply room reverberation via convolution with a Room Impulse Response (RIR).

    Supports:
    - User-provided RIR NumPy arrays (``rir``).
    - RIR files or directories (``rir_paths``).
    - Registered RIR resource collections (``resource``).
    - Built-in synthetic exponential RIR generation when no external RIR is provided.
    """

    def __init__(
        self,
        *,
        rir: np.ndarray | None = None,
        rir_sample_rate: int | None = None,
        rir_paths: Sequence[str | Path] | str | Path | None = None,
        resource: str | None = None,
        resource_category: str | None = "rir",
        rt60: float | tuple[float, float] = (0.2, 0.7),
        wet_dry: float | tuple[float, float] = (0.25, 0.85),
        align_direct_path: bool = True,
        normalize_energy: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.wet_dry = validate_range(wet_dry, "wet_dry", min_val=0.0, max_val=1.0)
        self.rt60 = validate_range(rt60, "rt60", min_val=0.05, max_val=5.0)
        self.align_direct_path = bool(align_direct_path)
        self.normalize_energy = bool(normalize_energy)
        self.resource = resource
        self.resource_category = resource_category
        self.rir_sample_rate: int | None = (
            validate_sample_rate(rir_sample_rate, "rir_sample_rate")
            if rir_sample_rate is not None
            else None
        )

        self._static_rir = validate_waveform(rir) if rir is not None else None
        if rir_paths is not None:
            raw_paths = [rir_paths] if isinstance(rir_paths, (str, Path)) else list(rir_paths)
            self.rir_paths: list[str] | None = [str(p) for p in raw_paths]
            self._resolved_files: list[Path] | None = _collect_audio_paths(raw_paths)
        else:
            self.rir_paths = None
            self._resolved_files = None

    def _get_rir(
        self, audio: Audio, rng: np.random.Generator
    ) -> tuple[np.ndarray, dict[str, Any], list[str]]:
        if self._static_rir is not None:
            rir_arr = self._static_rir
            if self.rir_sample_rate is not None and self.rir_sample_rate != audio.sample_rate:
                rir_arr = resample_audio(rir_arr, self.rir_sample_rate, audio.sample_rate)
            return rir_arr, {"source": "array"}, []

        if self._resolved_files is not None:
            chosen = sample_choice(rng, self._resolved_files)
            rir_arr, _ = load_audio(chosen, target_sr=audio.sample_rate, mono=False)
            return rir_arr, {"source": f"file:{chosen.name}"}, [str(chosen)]

        if self.resource is not None:
            from noise_studio.resources.manager import resources as default_resources

            chosen = default_resources.sample_file(
                self.resource, category=self.resource_category, rng=rng
            )
            rir_arr, _ = load_audio(chosen, target_sr=audio.sample_rate, mono=False)
            return rir_arr, {"source": f"resource:{self.resource}/{chosen.name}"}, [self.resource]

        rt60_val = sample_uniform(rng, self.rt60)
        rir_arr = generate_synthetic_rir(audio.sample_rate, rt60=rt60_val, rng=rng)
        return rir_arr, {"source": "synthetic", "rt60": round(rt60_val, 4)}, []

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        rir_arr, rir_info, used_resources = self._get_rir(audio, rng)
        rir_2d = rir_arr[np.newaxis, :] if rir_arr.ndim == 1 else rir_arr
        dry_2d = audio.as_2d().astype(np.float64)
        n_target_ch = dry_2d.shape[0]
        if rir_2d.shape[0] == n_target_ch:
            matched_rir = rir_2d
        else:
            mono_rir = np.mean(rir_2d, axis=0, keepdims=True)
            matched_rir = np.tile(mono_rir, (n_target_ch, 1))

        if self.align_direct_path and matched_rir.shape[1] > 1:
            direct_idx = int(np.argmax(np.max(np.abs(matched_rir), axis=0)))
            if direct_idx > 0:
                matched_rir = matched_rir[:, direct_idx:]

        energies = np.sqrt(np.sum(np.square(matched_rir, dtype=np.float64), axis=1, keepdims=True))
        if float(np.max(energies)) <= 1e-12:
            return audio.clone()
        safe_energies = np.where(energies > 1e-12, energies, 1.0)
        rir_norm = matched_rir.astype(np.float64) / safe_energies

        wet_ratio = sample_uniform(rng, self.wet_dry)
        orig_len = audio.num_samples
        wet_channels: list[np.ndarray] = []

        for ch in range(n_target_ch):
            conv = fftconvolve(dry_2d[ch], rir_norm[ch], mode="full")[:orig_len]
            wet_channels.append(conv)
        wet_2d = np.stack(wet_channels, axis=0)

        if self.normalize_energy:
            dry_rms = float(np.sqrt(np.mean(np.square(dry_2d))))
            wet_rms = float(np.sqrt(np.mean(np.square(wet_2d))))
            if dry_rms > 1e-12 and wet_rms > 1e-12:
                wet_2d = wet_2d * (dry_rms / wet_rms)

        mixed_2d = (1.0 - wet_ratio) * dry_2d + wet_ratio * wet_2d
        peak = float(np.max(np.abs(mixed_2d)))
        if peak > 0.99:
            mixed_2d = mixed_2d * (0.99 / peak)

        out = mixed_2d[0] if audio.samples.ndim == 1 else mixed_2d
        result = audio.clone(samples=out.astype(audio.samples.dtype))
        if record_history:
            rir_info["wet_dry"] = round(wet_ratio, 4)
            result.record_augmentation(
                self.name,
                rir_info,
                seed=self.seed,
                resources=used_resources or None,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["wet_dry"] = list(self.wet_dry)
        params["rt60"] = list(self.rt60)
        params["align_direct_path"] = self.align_direct_path
        params["normalize_energy"] = self.normalize_energy
        params["rir_paths"] = self.rir_paths
        params["resource"] = self.resource
        params["resource_category"] = self.resource_category
        if self.rir_sample_rate is not None:
            params["rir_sample_rate"] = self.rir_sample_rate
        if self._static_rir is not None:
            params["rir"] = serialize_ndarray(self._static_rir)
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Reverb:
        """Reconstruct a :class:`Reverb` instance, validating inline RIR arrays if present."""
        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            raise ValueError(f"Expected type {cls.__name__!r}, got {aug_type!r}.")
        params = dict(data.get("params", {}))
        if "rir" in params and params["rir"] is not None:
            params["rir"] = deserialize_ndarray(params["rir"])
        return cls(**params)


class Echo(BaseAugmentation):
    """Apply discrete acoustic echo reflections with configurable delay and decay."""

    def __init__(
        self,
        delay_ms: float | tuple[float, float] = (80.0, 220.0),
        decay: float | tuple[float, float] = (0.25, 0.55),
        *,
        num_echoes: int = 2,
        wet_dry: float | tuple[float, float] = 0.5,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        self.delay_ms = validate_range(delay_ms, "delay_ms", min_val=5.0, max_val=2000.0)
        self.decay = validate_range(decay, "decay", min_val=0.01, max_val=0.95)
        if num_echoes < 1 or num_echoes > 16:
            raise ValueError(f"num_echoes must be in [1, 16], got {num_echoes}.")
        self.num_echoes = int(num_echoes)
        self.wet_dry = validate_range(wet_dry, "wet_dry", min_val=0.0, max_val=1.0)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        delay_val = sample_uniform(rng, self.delay_ms)
        decay_val = sample_uniform(rng, self.decay)
        wet_val = sample_uniform(rng, self.wet_dry)

        delay_samples = max(1, int(round((delay_val / 1000.0) * audio.sample_rate)))
        dry_2d = audio.as_2d().astype(np.float64)
        orig_len = dry_2d.shape[1]
        echo_bed = np.zeros_like(dry_2d, dtype=np.float64)

        for tap in range(1, self.num_echoes + 1):
            offset = tap * delay_samples
            if offset >= orig_len:
                break
            attenuation = decay_val**tap
            echo_bed[:, offset:] += dry_2d[:, : orig_len - offset] * attenuation

        mixed_2d = dry_2d + wet_val * echo_bed
        peak = float(np.max(np.abs(mixed_2d)))
        if peak > 0.99:
            mixed_2d = mixed_2d * (0.99 / peak)

        out = mixed_2d[0] if audio.samples.ndim == 1 else mixed_2d
        result = audio.clone(samples=out.astype(audio.samples.dtype))
        if record_history:
            result.record_augmentation(
                self.name,
                {
                    "delay_ms": round(delay_val, 2),
                    "decay": round(decay_val, 4),
                    "num_echoes": self.num_echoes,
                    "wet_dry": round(wet_val, 4),
                },
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["delay_ms"] = list(self.delay_ms)
        params["decay"] = list(self.decay)
        params["num_echoes"] = self.num_echoes
        params["wet_dry"] = list(self.wet_dry)
        return params
