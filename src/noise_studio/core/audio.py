"""Core Audio container and waveform helpers."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.utils.audio_io import load_audio, resample_audio, save_audio
from noise_studio.utils.validation import validate_sample_rate, validate_waveform


@dataclass
class Audio:
    """Container for audio samples, sample rate, transcripts, and augmentation history.

    Samples may be 1D ``(num_samples,)`` for mono or 2D ``(channels, num_samples)``
    for multi-channel audio, stored as floating-point arrays.
    """

    samples: np.ndarray
    sample_rate: int
    transcript: str | None = None
    transcript_valid: bool = True
    speakers: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.samples = validate_waveform(self.samples)
        self.sample_rate = validate_sample_rate(self.sample_rate)

    @property
    def num_channels(self) -> int:
        """Number of audio channels."""
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[0])

    @property
    def num_samples(self) -> int:
        """Number of samples per channel."""
        return int(self.samples.shape[-1])

    @property
    def duration(self) -> float:
        """Audio duration in seconds."""
        return float(self.num_samples / self.sample_rate)

    @property
    def is_mono(self) -> bool:
        """Whether the waveform has a single channel."""
        return self.num_channels == 1

    def as_2d(self) -> np.ndarray:
        """Return waveform as a 2D ``(channels, num_samples)`` array view."""
        if self.samples.ndim == 1:
            return self.samples[np.newaxis, :]
        return self.samples

    def rms(self) -> float:
        """Compute root-mean-square amplitude across all samples."""
        return float(np.sqrt(np.mean(np.square(self.samples, dtype=np.float64))))

    def peak(self) -> float:
        """Compute maximum absolute amplitude."""
        return float(np.max(np.abs(self.samples)))

    def is_silent(self, threshold: float = 1e-7) -> bool:
        """Return True when the waveform RMS is at or below ``threshold``."""
        return self.rms() <= threshold

    def to_mono(self) -> Audio:
        """Return a mono ``(num_samples,)`` copy of this Audio."""
        if self.samples.ndim == 1:
            mono_samples = self.samples.copy()
        elif self.samples.shape[0] == 1:
            mono_samples = self.samples[0].copy()
        else:
            mono_samples = np.mean(self.samples, axis=0, dtype=self.samples.dtype)
        return self.clone(samples=mono_samples)

    def match_channels(self, target_channels: int) -> Audio:
        """Return a copy adjusted to ``target_channels`` (1 -> N broadcast, or N -> 1 downmix)."""
        if target_channels <= 0:
            raise ValueError(f"target_channels must be >= 1, got {target_channels}.")
        if self.num_channels == target_channels:
            return self.clone()
        if target_channels == 1:
            return self.to_mono()
        if self.num_channels == 1:
            mono = self.samples if self.samples.ndim == 1 else self.samples[0]
            tiled = np.tile(mono[np.newaxis, :], (target_channels, 1))
            return self.clone(samples=tiled)
        # Downmix to mono then broadcast to target_channels
        mono = np.mean(self.as_2d(), axis=0, dtype=self.samples.dtype)
        tiled = np.tile(mono[np.newaxis, :], (target_channels, 1))
        return self.clone(samples=tiled)

    def resample(self, target_sr: int) -> Audio:
        """Return a copy resampled to ``target_sr``."""
        target_sr = validate_sample_rate(target_sr, "target_sr")
        if target_sr == self.sample_rate:
            return self.clone()
        resampled = resample_audio(self.samples, self.sample_rate, target_sr)
        return self.clone(samples=resampled, sample_rate=target_sr)

    def clone(
        self,
        *,
        samples: np.ndarray | None = None,
        sample_rate: int | None = None,
        transcript: str | None = None,
        transcript_valid: bool | None = None,
    ) -> Audio:
        """Create an independent copy, optionally overriding core fields."""
        new_samples = self.samples.copy() if samples is None else validate_waveform(samples)
        return Audio(
            samples=new_samples,
            sample_rate=self.sample_rate if sample_rate is None else sample_rate,
            transcript=self.transcript if transcript is None else transcript,
            transcript_valid=(
                self.transcript_valid if transcript_valid is None else transcript_valid
            ),
            speakers=copy.deepcopy(self.speakers),
            metadata=copy.deepcopy(self.metadata),
            history=copy.deepcopy(self.history),
        )

    def record_augmentation(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        *,
        seed: int | None = None,
        resources: list[str] | None = None,
    ) -> None:
        """Append an augmentation event to ``history``."""
        entry: dict[str, Any] = {
            "name": name,
            "params": copy.deepcopy(params) if params is not None else {},
            "sample_rate": self.sample_rate,
            "num_channels": self.num_channels,
            "duration": round(self.duration, 6),
        }
        if seed is not None:
            entry["seed"] = int(seed)
        if resources:
            entry["resources"] = list(resources)
        self.history.append(entry)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        target_sr: int | None = None,
        mono: bool = False,
        transcript: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Audio:
        """Load an :class:`Audio` instance from disk."""
        samples, sr = load_audio(path, target_sr=target_sr, mono=mono)
        meta = dict(metadata) if metadata else {}
        meta.setdefault("source_path", str(path))
        return cls(samples=samples, sample_rate=sr, transcript=transcript, metadata=meta)

    def save(self, path: str | Path, *, subtype: str | None = None) -> Path:
        """Save the audio waveform to disk."""
        return save_audio(path, self.samples, self.sample_rate, subtype=subtype)
