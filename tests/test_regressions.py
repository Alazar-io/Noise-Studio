"""Regression tests for short-waveform phase vocoding and pipeline serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import noise_studio
from noise_studio.augmentations.time_stretch import phase_vocoder_stretch
from noise_studio.core.audio import Audio
from noise_studio.core.pipeline import Compose
from noise_studio.core.serialization import MAX_INLINE_SERIALIZATION_BYTES
from noise_studio.exceptions import AudioValidationError
from noise_studio.utils.audio_io import save_audio
from tests.conftest import make_sine, make_speech_like

# ---------------------------------------------------------------------------
# Bug 1: TimeStretch and PitchShift on empty and ultra-short waveforms
# ---------------------------------------------------------------------------


def test_phase_vocoder_rejects_empty_input() -> None:
    empty_1d = np.array([], dtype=np.float32)
    empty_2d = np.zeros((2, 0), dtype=np.float32)

    with pytest.raises(AudioValidationError):
        phase_vocoder_stretch(empty_1d, rate=0.9)
    with pytest.raises(AudioValidationError):
        phase_vocoder_stretch(empty_2d, rate=1.1)
    with pytest.raises(AudioValidationError):
        noise_studio.TimeStretch(rate=0.85)(empty_1d, sample_rate=16000)
    with pytest.raises(AudioValidationError):
        noise_studio.PitchShift(semitones=2.0)(empty_1d, sample_rate=16000)


@pytest.mark.parametrize("num_samples", [1, 10, 15, 16, 320])
@pytest.mark.parametrize("num_channels", [1, 2])
def test_time_stretch_and_pitch_shift_short_waveforms(
    num_samples: int, num_channels: int
) -> None:
    t = np.arange(num_samples, dtype=np.float32) / 16000.0
    mono = (0.3 * np.cos(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    samples = mono if num_channels == 1 else np.stack([mono, mono * 0.5], axis=0)
    audio = Audio(samples=samples, sample_rate=16000)

    ts = noise_studio.TimeStretch(rate=0.85, seed=1)
    stretched = ts(audio)
    assert stretched.num_channels == num_channels
    assert stretched.samples.ndim == samples.ndim
    assert stretched.sample_rate == 16000
    assert stretched.num_samples == max(1, round(num_samples / 0.85))
    assert np.all(np.isfinite(stretched.samples))

    ps = noise_studio.PitchShift(semitones=2.0, seed=2)
    shifted = ps(audio)
    assert shifted.num_channels == num_channels
    assert shifted.samples.ndim == samples.ndim
    assert shifted.sample_rate == 16000
    assert shifted.num_samples == num_samples
    assert np.all(np.isfinite(shifted.samples))


def test_time_stretch_and_pitch_shift_normal_length_preserved() -> None:
    tone = Audio(samples=make_sine(440.0, 2.0, 16000), sample_rate=16000)

    stretched = noise_studio.TimeStretch(rate=0.8, seed=1)(tone)
    assert stretched.num_samples == pytest.approx(round(tone.num_samples / 0.8), abs=2)

    shifted = noise_studio.PitchShift(semitones=2.0, seed=1)(tone)
    assert shifted.num_samples == tone.num_samples
    freqs = np.fft.rfftfreq(shifted.num_samples, 1.0 / 16000)
    mag = np.abs(np.fft.rfft(shifted.samples))
    peak_hz = float(freqs[int(np.argmax(mag))])
    assert peak_hz == pytest.approx(440.0 * (2.0 ** (2.0 / 12.0)), abs=5.0)


# ---------------------------------------------------------------------------
# Bug 2: Serialization for Reverb and Speech Mixing (file, resource, in-memory)
# ---------------------------------------------------------------------------


def test_reverb_serialization_file_resource_and_in_memory(
    mono_sine: Audio, tmp_path: Path
) -> None:
    rir_arr = np.zeros(400, dtype=np.float32)
    rir_arr[0] = 1.0
    rir_arr[120] = 0.45
    rir_arr[260] = 0.2

    rir_dir = tmp_path / "rirs"
    rir_dir.mkdir()
    rir_file = rir_dir / "room.wav"
    save_audio(rir_file, rir_arr, 16000)

    # 1. File-path-backed Reverb
    rev_file = noise_studio.Reverb(rir_paths=[rir_file], wet_dry=0.6, seed=7)
    rev_file_2 = noise_studio.BaseAugmentation.from_dict(rev_file.to_dict())
    assert isinstance(rev_file_2, noise_studio.Reverb)
    assert np.allclose(rev_file(mono_sine).samples, rev_file_2(mono_sine).samples)

    # 2. Resource-backed Reverb
    noise_studio.resources.register("reg_rir_test", rir_dir, category="rir", persist=False)
    try:
        rev_res = noise_studio.Reverb(resource="reg_rir_test", wet_dry=0.6, seed=7)
        rev_res_2 = Compose.from_json(Compose([rev_res], seed=5).to_json())[0]
        assert isinstance(rev_res_2, noise_studio.Reverb)
        assert np.allclose(rev_res(mono_sine).samples, rev_res_2(mono_sine).samples)
    finally:
        noise_studio.resources.unregister("reg_rir_test")

    # 3. In-memory RIR array Reverb
    rev_mem = noise_studio.Reverb(rir=rir_arr, wet_dry=0.6, seed=7)
    rev_mem_dict = rev_mem.to_dict()
    rev_mem_2 = noise_studio.BaseAugmentation.from_dict(rev_mem_dict)
    assert isinstance(rev_mem_2, noise_studio.Reverb)
    assert rev_mem_2._static_rir is not None
    assert np.allclose(rev_mem_2._static_rir, rir_arr)
    assert np.allclose(rev_mem(mono_sine).samples, rev_mem_2(mono_sine).samples)

    # JSON round-trip via Compose
    pipe = Compose([rev_mem], seed=11)
    pipe_2 = Compose.from_json(pipe.to_json())
    assert np.allclose(pipe(mono_sine).samples, pipe_2(mono_sine).samples)

    # 4. Backward-compatible raw list RIR in dict
    compat_dict = {
        "type": "Reverb",
        "params": {"rir": rir_arr.tolist(), "wet_dry": [0.6, 0.6], "seed": 7},
    }
    rev_compat = noise_studio.BaseAugmentation.from_dict(compat_dict)
    assert isinstance(rev_compat, noise_studio.Reverb)
    assert rev_compat._static_rir is not None
    assert np.allclose(rev_compat(mono_sine).samples, rev_mem(mono_sine).samples)


def test_speech_mixing_serialization_file_resource_and_in_memory(
    mono_sine: Audio, temp_audio_dir: Path
) -> None:
    wav_files = sorted(temp_audio_dir.glob("*.wav"))

    # 1. File-path-backed BackgroundSpeech and AddBackgroundBabble
    bg_file = noise_studio.BackgroundSpeech([wav_files[0]], snr=10.0, seed=4)
    bg_file_2 = Compose.from_json(Compose([bg_file], seed=9).to_json())[0]
    assert np.allclose(bg_file(mono_sine).samples, bg_file_2(mono_sine).samples)

    bab_file = noise_studio.AddBackgroundBabble(wav_files, num_speakers=2, snr=8.0, seed=4)
    bab_file_2 = noise_studio.BaseAugmentation.from_dict(bab_file.to_dict())
    assert np.allclose(bab_file(mono_sine).samples, bab_file_2(mono_sine).samples)

    # 2. Resource-backed BackgroundSpeech and AddBackgroundBabble
    noise_studio.resources.register("reg_speech_test", temp_audio_dir, category="speech", persist=False)
    try:
        bg_res = noise_studio.BackgroundSpeech(resource="reg_speech_test", snr=10.0, seed=4)
        bg_res_2 = Compose.from_json(Compose([bg_res], seed=9).to_json())[0]
        assert np.allclose(bg_res(mono_sine).samples, bg_res_2(mono_sine).samples)

        bab_res = noise_studio.AddBackgroundBabble(
            resource="reg_speech_test", num_speakers=2, snr=8.0, seed=4
        )
        bab_res_2 = noise_studio.BaseAugmentation.from_dict(bab_res.to_dict())
        assert np.allclose(bab_res(mono_sine).samples, bab_res_2(mono_sine).samples)
    finally:
        noise_studio.resources.unregister("reg_speech_test")

    # 3. In-memory BackgroundSpeech & AddBackgroundBabble (Audio + (ndarray, sr) tuple)
    bg_audio = Audio(
        samples=make_speech_like(0.5, 8000, 170.0),
        sample_rate=8000,
        transcript="bg",
        metadata={"tag": "mem"},
    )
    bg_tuple = (make_speech_like(0.5, 16000, 220.0), 16000)

    bg_mem = noise_studio.BackgroundSpeech([bg_audio, bg_tuple], snr=10.0, seed=4)
    bg_mem_2 = Compose.from_json(Compose([bg_mem], seed=9).to_json())[0]
    assert np.allclose(bg_mem(mono_sine).samples, bg_mem_2(mono_sine).samples)

    bab_mem = noise_studio.AddBackgroundBabble([bg_audio, bg_tuple], num_speakers=2, snr=6.0, seed=4)
    bab_mem_2 = Compose.from_json(Compose([bab_mem], seed=9).to_json())[0]
    assert np.allclose(bab_mem(mono_sine).samples, bab_mem_2(mono_sine).samples)

    # 4. MultiSpeakerMix in-memory Audio round-trip (dict + JSON)
    spk1 = Audio(
        samples=make_speech_like(0.4, 16000, 150.0),
        sample_rate=16000,
        transcript="first reply",
        metadata={"speaker_id": "s1"},
    )
    spk2 = Audio(
        samples=make_speech_like(0.4, 16000, 210.0),
        sample_rate=16000,
        transcript="second reply",
        metadata={"speaker_id": "s2"},
    )
    mix = noise_studio.MultiSpeakerMix([spk1, spk2], overlap_ratio=0.25, seed=12)
    pipe = Compose([mix], seed=12)
    pipe_2 = Compose.from_json(pipe.to_json())

    out_orig = pipe(mono_sine)
    out_restored = pipe_2(mono_sine)
    assert np.allclose(out_orig.samples, out_restored.samples)
    assert out_orig.transcript == out_restored.transcript
    assert out_orig.speakers == out_restored.speakers


def test_serialization_rejects_oversized_invalid_and_unsupported_objects() -> None:
    # 1. Oversized inline RIR array exceeds MAX_INLINE_SERIALIZATION_BYTES
    n_floats = (MAX_INLINE_SERIALIZATION_BYTES // 4) + 100
    huge_rir = np.ones(n_floats, dtype=np.float32) * 0.01
    with pytest.raises(ValueError, match="exceeds safe JSON serialization limit"):
        noise_studio.Reverb(rir=huge_rir).to_dict()

    # 2. Unsupported metadata inside Audio passed to MultiSpeakerMix
    bad_audio = Audio(
        samples=make_sine(220.0, 0.2, 16000),
        sample_rate=16000,
        transcript="ok",
        metadata={"unserializable": object()},
    )
    with pytest.raises(ValueError, match="Cannot safely serialize"):
        noise_studio.MultiSpeakerMix([bad_audio]).to_dict()

    # 3. Unsupported object in BackgroundSpeech speech_sources
    bad_bg = noise_studio.BackgroundSpeech([12345])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="Cannot serialize speech source"):
        bad_bg.to_dict()

    # 4. Malformed stored representation rejected during deserialization
    bad_reverb_dict = {
        "type": "Reverb",
        "params": {
            "rir": {
                "__noise_type__": "ndarray",
                "dtype": "float32",
                "shape": [10],
                "data_b64": "AAAA",  # 3 bytes != 40 expected bytes
            }
        },
    }
    with pytest.raises(ValueError, match="byte length mismatch"):
        noise_studio.BaseAugmentation.from_dict(bad_reverb_dict)

    with pytest.raises(ValueError, match="non-empty 'speakers'"):
        noise_studio.BaseAugmentation.from_dict({"type": "MultiSpeakerMix", "params": {}})
