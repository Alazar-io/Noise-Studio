"""Tests for speech mixing, babble generation, and transcript-safety guarantees."""

from __future__ import annotations

import pytest

import noise_studio
from noise_studio.core.audio import Audio
from noise_studio.exceptions import TranscriptIntegrityError
from tests.conftest import make_speech_like


def test_background_speech_preserves_target_transcript(mono_sine: Audio) -> None:
    bg = Audio(samples=make_speech_like(0.6, 8000, 180.0), sample_rate=8000, transcript="bg talk")
    aug = noise_studio.BackgroundSpeech([bg], snr=10.0, seed=7)
    out = aug(mono_sine)

    assert out.transcript == "hello world"
    assert out.transcript_valid is True
    assert len(out.metadata["background_speakers"]) == 1
    assert out.metadata["background_speakers"][0]["is_target_speech"] is False


def test_babble_generation_multiple_speakers(mono_sine: Audio) -> None:
    pool = [
        Audio(samples=make_speech_like(0.8, 16000, f), sample_rate=16000)
        for f in (120.0, 165.0, 210.0)
    ]
    babble = noise_studio.AddBackgroundBabble(pool, num_speakers=3, snr=6.0, seed=11)
    out = babble(mono_sine)

    assert out.transcript == mono_sine.transcript
    assert out.transcript_valid is True
    assert len(out.metadata["background_speakers"]) == 3
    assert out.num_samples == mono_sine.num_samples


def test_multi_speaker_mix_updates_transcript_and_annotations() -> None:
    spk0 = Audio(
        samples=make_speech_like(0.5, 16000, 130.0),
        sample_rate=16000,
        transcript="good morning",
        metadata={"speaker_id": "alice"},
    )
    spk1 = Audio(
        samples=make_speech_like(0.5, 16000, 210.0),
        sample_rate=16000,
        transcript="how are you",
        metadata={"speaker_id": "bob"},
    )

    mixer = noise_studio.MultiSpeakerMix([spk1], overlap_ratio=0.2, seed=42)
    mixed = mixer(spk0)

    assert mixed.transcript_valid is True
    assert mixed.transcript == "good morning how are you"
    assert len(mixed.speakers) == 2
    assert mixed.speakers[0]["speaker_id"] == "alice"
    assert mixed.speakers[1]["speaker_id"] == "bob"
    assert mixed.duration > spk0.duration


def test_multi_speaker_mix_prevents_silent_transcript_corruption() -> None:
    spk0 = Audio(samples=make_speech_like(0.4, 16000), sample_rate=16000, transcript="only me")
    spk_unlabeled = Audio(samples=make_speech_like(0.4, 16000), sample_rate=16000, transcript=None)

    strict_mixer = noise_studio.MultiSpeakerMix([spk_unlabeled], on_missing_transcript="raise")
    with pytest.raises(TranscriptIntegrityError):
        strict_mixer(spk0)

    safe_invalidate = noise_studio.MultiSpeakerMix([spk_unlabeled], transcript_mode="invalidate")
    out = safe_invalidate(spk0)
    assert out.transcript is None
    assert out.transcript_valid is False
