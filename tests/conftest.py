"""Shared synthetic audio fixtures for NOISE tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from noise_studio.core.audio import Audio
from noise_studio.utils.audio_io import save_audio


def make_sine(
    freq_hz: float = 440.0,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.4,
) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sample_rate)), dtype=np.float32) / sample_rate
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def make_speech_like(
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    fundamental_hz: float = 140.0,
    amplitude: float = 0.35,
) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sample_rate)), dtype=np.float32) / sample_rate
    sig = (
        0.5 * np.sin(2.0 * np.pi * fundamental_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * 2.0 * fundamental_hz * t)
        + 0.2 * np.sin(2.0 * np.pi * 3.0 * fundamental_hz * t)
    )
    envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.0 * t)
    return (amplitude * sig * envelope).astype(np.float32)


@pytest.fixture
def mono_sine() -> Audio:
    return Audio(samples=make_sine(440.0, 1.0, 16000), sample_rate=16000, transcript="hello world")


@pytest.fixture
def stereo_sine() -> Audio:
    left = make_sine(440.0, 1.0, 16000)
    right = make_sine(660.0, 1.0, 16000)
    return Audio(
        samples=np.stack([left, right], axis=0),
        sample_rate=16000,
        transcript="stereo test",
    )


@pytest.fixture
def silent_audio() -> Audio:
    return Audio(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000, transcript="")


@pytest.fixture
def temp_audio_dir(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "audio_files"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for idx, freq in enumerate([220.0, 440.0, 880.0]):
        wav = make_speech_like(0.8, 16000, fundamental_hz=freq)
        wav_path = audio_dir / f"clip_{idx}.wav"
        save_audio(wav_path, wav, 16000)
        wav_path.with_suffix(".txt").write_text(f"utterance {idx}", encoding="utf-8")
    return audio_dir
