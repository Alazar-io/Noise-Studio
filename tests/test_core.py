"""Unit tests for core Audio container, validation, RNG, and Compose pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import noise_studio
from noise_studio.core.audio import Audio
from noise_studio.core.pipeline import Compose, OneOf, SomeOf
from noise_studio.exceptions import AudioValidationError


def test_audio_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(AudioValidationError):
        Audio(samples=np.array([], dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.zeros((2, 2, 100), dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.array([0.0, np.nan, 0.1], dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.array([0.0, np.inf], dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.zeros(100, dtype=np.float32), sample_rate=0)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.zeros(100, dtype=np.float32), sample_rate=-16000)


def test_audio_integer_pcm_scaling() -> None:
    pcm = np.array([0, 16384, -32768], dtype=np.int16)
    audio = Audio(samples=pcm, sample_rate=16000)
    assert audio.samples.dtype == np.float32
    assert np.allclose(audio.samples, [0.0, 0.5, -1.0], atol=1e-5)


def test_audio_properties_and_conversions(stereo_sine: Audio, tmp_path: Path) -> None:
    assert stereo_sine.num_channels == 2
    assert stereo_sine.num_samples == 16000
    assert pytest.approx(stereo_sine.duration) == 1.0
    assert not stereo_sine.is_mono
    assert not stereo_sine.is_silent()

    mono = stereo_sine.to_mono()
    assert mono.is_mono
    assert mono.samples.ndim == 1

    resampled = mono.resample(8000)
    assert resampled.sample_rate == 8000
    assert resampled.num_samples == 8000

    out_path = tmp_path / "saved.wav"
    mono.save(out_path)
    loaded = Audio.load(out_path, transcript="loaded")
    assert loaded.sample_rate == 16000
    assert loaded.num_samples == 16000
    assert loaded.transcript == "loaded"


def test_pipeline_numpy_and_audio_io_shapes(mono_sine: Audio, stereo_sine: Audio) -> None:
    pipeline = Compose(
        [
            noise_studio.AddNoise(snr=(10, 15), noise_type="white"),
            noise_studio.Volume(min_gain=-3, max_gain=3),
            noise_studio.Reverb(),
        ],
        seed=123,
    )

    out_audio = pipeline(mono_sine)
    assert isinstance(out_audio, Audio)
    assert out_audio.samples.shape == mono_sine.samples.shape
    assert len(out_audio.history) == 3
    assert [h["name"] for h in out_audio.history] == ["AddNoise", "Volume", "Reverb"]
    # Input should not be mutated
    assert len(mono_sine.history) == 0

    arr_1d = mono_sine.samples.copy()
    out_1d = pipeline(arr_1d, sample_rate=16000)
    assert isinstance(out_1d, np.ndarray)
    assert out_1d.shape == arr_1d.shape
    assert np.allclose(out_1d, out_audio.samples)

    out_stereo = pipeline(stereo_sine)
    assert isinstance(out_stereo, Audio)
    assert out_stereo.samples.shape == stereo_sine.samples.shape


def test_pipeline_reproducibility_and_serialization(mono_sine: Audio, tmp_path: Path) -> None:
    nested = Compose(
        [
            noise_studio.AddNoise(snr=(5, 20), noise_type="pink"),
            OneOf([noise_studio.Volume(min_gain=-6, max_gain=6), noise_studio.LowPassFilter(cutoff_hz=3000)]),
            SomeOf(
                [noise_studio.Clipping(threshold=0.7), noise_studio.HighPassFilter(cutoff_hz=120)],
                num_transforms=(1, 2),
            ),
        ],
        seed=99,
    )

    out1 = nested(mono_sine)
    out2 = nested(mono_sine)
    assert np.allclose(out1.samples, out2.samples)

    json_path = tmp_path / "pipeline.json"
    nested.to_json(json_path)
    reloaded = Compose.from_json(json_path)
    out3 = reloaded(mono_sine)
    assert np.allclose(out1.samples, out3.samples)


def test_probability_zero_skips_transform(mono_sine: Audio) -> None:
    aug = noise_studio.Volume(min_gain=12, max_gain=12, p=0.0, seed=42)
    out = aug(mono_sine)
    assert np.allclose(out.samples, mono_sine.samples)
    assert out.history[0]["params"]["applied"] is False
