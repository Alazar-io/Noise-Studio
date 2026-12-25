# Changelog

All notable changes to **Noise Studio** (`noise-studio`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0rc1] - 2026-12-26

### Added
- Renamed PyPI distribution to `noise-studio` and Python import namespace to `noise_studio` (`import noise_studio`).
- Hosted Hugging Face Hub resource catalog and on-demand single-file retrieval (`AlazarW/noise-resources` with pinned commit revision `69de018220729cf932d3143f696367d92b5254ee`) via `hf_hub_download()`, SHA-256 verification, thread-safe retries, cache management, and offline mode (`NOISE_OFFLINE=1`), with optional `[huggingface]` extra.
- `HubCatalog` & `HubRecording` (`noise_studio.resources.hub`) with strict duplicate/malformed CSV validation and non-invented ESC-50 / MUSAN taxonomy filtering (`available()`, `browse()`, `install()`, `remove()`, `status()`, `load()`).
- Top-level six-category functional API (`noise_studio.load`, `noise_studio.generate`, `noise_studio.apply`, `noise_studio.add_noise`, `noise_studio.mix`, `noise_studio.generate_babble`).
- `Echo` room-acoustics transform and multi-source background mixer `MixSources` (`mix_audio_sources`) with per-source `snr_db` / `gain_db`, optional per-source filtering, `full_rms` vs. `active_rms` SNR modes, and explicit clipping policies (`limit`, `normalize`, `clip`, `none`).
- Intelligent duration matching and constant-power cosine crossfade looping (`fit_audio_duration`) with `loop=True/False`, `loop_mode` (`crossfade`, `basic`, `fade`), `short_policy` (`error`, `pad_zero`, `pad_edge`), sample-rate conversion, and mono/stereo alignment.

### Fixed & Improved
- Reduced 30-minute multi-source mixing peak memory by ~74% (`1,771.8 MB` -> `453.2 MB`) by avoiding redundant `float64` full-track allocations and using in-place `scipy.fft` buffers for colored noise generation while keeping `float64` RMS energy accuracy.
- Fixed `Reverb` / `noise_studio.apply("room.rir", ...)` to preserve stereo RIR channels and resample mismatched-SR `Audio` impulse responses (`rir_sample_rate`).
- Fixed `fit_audio_duration` so `random_start=True` with `loop_mode="crossfade"` crossfades across all loop boundaries before slicing.
- Fixed `AddNoise` / `noise_studio.add_noise` to support in-memory `Audio` and NumPy waveform inputs with full `to_dict()` / `from_dict()` round-trip serialization.
- Fixed `MixSources.apply` so equal-length in-memory caller `Audio` buffers are never mutated in place.
- Fixed `ResourceManager.load` to raise `FileNotFoundError` for missing local audio paths instead of falling back to Hub category lookup.

## [0.1.0] - 2026-12-22

### Added
- Core `Audio` container, deterministic `RNG` management, `NoiseConfig`, and `Compose` / `OneOf` / `SomeOf` pipeline engine with JSON serialization and augmentation history tracking.
- Environmental noise synthesis (`white`, `pink`, `brown`, `gaussian`) and SNR-controlled mixing with recorded noise files and registered resources.
- Waveform transformations: `Volume`, `GainPerturbation`, `Normalize`, `SpeedPerturbation`, `PitchShift`, `TimeStretch`, `LowPassFilter`, `HighPassFilter`, `BandPassFilter`, and `TelephoneBand`.
- Room impulse response `Reverb` with file/array/resource RIR loading, synthetic RIR fallback, direct-path alignment, and wet/dry mixing.
- Recording and codec simulation: `MicrophoneProfile`, `Clipping`, `Quantization`, `BitDepthReduction`, `SampleRateDegradation`, and `CodecSimulation` (G.711 mu-law/A-law plus optional `ffmpeg` codec round-trip).
- Transcript-safe speech mixing: `BackgroundSpeech`, `AddBackgroundBabble`, and `MultiSpeakerMix` with explicit transcript integrity guards.
- Resource management system (`noise_studio.resources`) with dataset registry, license/source attribution, resumable HTTP downloads, SHA-256 verification, safe archive extraction, cache inspection/cleanup, and custom directory registration.
- Offline `DatasetGenerator` with streaming processing, JSONL manifests, deterministic per-item seeding, and resume support.
- Optional PyTorch (`noise_studio.integrations.torch`) and Hugging Face `datasets` (`noise_studio.integrations.huggingface`) adapters.
- Comprehensive unit and integration test suite, GitHub Actions CI, documentation, and examples.
