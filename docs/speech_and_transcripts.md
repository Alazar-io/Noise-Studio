# Transcript Safety in Speech Augmentation

Automatic Speech Recognition (ASR) pipelines break silently when speech augmentation alters what is spoken without updating reference labels. NOISE enforces a strict separation between **non-target background interference** and **multi-speaker target mixing**:

## 1. Background Speech & Babble (`BackgroundSpeech`, `AddBackgroundBabble`)
- Intended to simulate cocktail-party background chatter or distant interfering speakers.
- Mixed at a controlled SNR below the primary speaker.
- `audio.transcript` is preserved and `audio.transcript_valid` stays `True`.
- Added tracks are recorded under `audio.metadata["background_speakers"]` with `is_target_speech=False`.

## 2. Multi-Speaker Target Mixing (`MultiSpeakerMix`)
- Combines multiple target utterances with randomized overlap and per-speaker gains.
- Records structured speaker timeline metadata in `audio.speakers`:
  `{speaker_id, start_sec, end_sec, gain_db, transcript}`.
- Two explicit `transcript_mode` policies:
  - `"concatenate"` (default): orders speakers by `start_sec` and concatenates transcripts. Raises `TranscriptIntegrityError` if any target speaker lacks a transcript when `on_missing_transcript="raise"`.
  - `"invalidate"`: clears `audio.transcript = None` and sets `audio.transcript_valid = False` so downstream training scripts know a single-string transcript is not available.
