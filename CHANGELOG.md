# Changelog

All notable changes to **NOISE** (`noise-audio`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22

### Added
- Core `Audio` container, deterministic `RNG` management, `NoiseConfig`, and `Compose` / `OneOf` / `SomeOf` pipeline engine with JSON serialization and augmentation history tracking.
- Environmental noise synthesis (`white`, `pink`, `brown`, `gaussian`) and SNR-controlled mixing with recorded noise files and registered resources.
- Waveform transformations: `Volume`, `GainPerturbation`, `Normalize`, `SpeedPerturbation`, `PitchShift`, `TimeStretch`, `LowPassFilter`, `HighPassFilter`, `BandPassFilter`, and `TelephoneBand`.
- Room impulse response `Reverb` with file/array/resource RIR loading, synthetic RIR fallback, direct-path alignment, and wet/dry mixing.
- Recording and codec simulation: `MicrophoneProfile`, `Clipping`, `Quantization`, `BitDepthReduction`, `SampleRateDegradation`, and `CodecSimulation` (G.711 mu-law/A-law plus optional `ffmpeg` codec round-trip).
- Transcript-safe speech mixing: `BackgroundSpeech`, `AddBackgroundBabble`, and `MultiSpeakerMix` with explicit transcript integrity guards.
- Resource management system (`noise.resources`) with dataset registry, license/source attribution, resumable HTTP downloads, SHA-256 verification, safe archive extraction, cache inspection/cleanup, and custom directory registration.
- Offline `DatasetGenerator` with streaming processing, JSONL manifests, deterministic per-item seeding, and resume support.
- Optional PyTorch (`noise.integrations.torch`) and Hugging Face `datasets` (`noise.integrations.huggingface`) adapters.
- Comprehensive unit and integration test suite, GitHub Actions CI, documentation, and examples.
