# Noise Studio Architecture

NOISE is structured into five decoupled layers:

1. **Utilities (`noise_studio.utils`)**: Waveform validation, integer-PCM normalization, `soundfile` I/O, polyphase rational resampling, and logging.
2. **Core (`noise_studio.core`)**: `Audio` container (waveforms, sample rate, transcripts, speaker annotations, history), deterministic `numpy.random.Generator` utilities, `NoiseConfig`, `BaseAugmentation`, and `Compose` / `OneOf` / `SomeOf` pipelines.
3. **Augmentations (`noise_studio.augmentations`)**:
   - Environmental noise synthesis (`white`, `gaussian`, `pink`, `brown`) and exact-SNR mixing.
   - Waveform transforms (`Volume`, `GainPerturbation`, `Normalize`, `SpeedPerturbation`, `TimeStretch`, `PitchShift`).
   - Filtering (`LowPassFilter`, `HighPassFilter`, `BandPassFilter`, `TelephoneBand`).
   - Room acoustics (`Reverb` with RIR arrays, files, resources, or synthetic exponential RIRs).
   - Recording & codec simulation (`MicrophoneProfile`, `Clipping`, `Quantization`, `SampleRateDegradation`, `CodecSimulation`).
   - Speech mixing (`BackgroundSpeech`, `AddBackgroundBabble`, `MultiSpeakerMix`).
4. **Resource Management (`noise_studio.resources`)**: Dataset registry with provenance/licensing, `CacheManager`, resumable HTTP downloader with SHA-256 verification and zip-slip-safe archive extraction, and custom directory registration.
5. **Dataset Engine & Integrations (`noise_studio.datasets`, `noise_studio.integrations`)**: Streaming offline dataset generator with crash-safe JSONL manifests and resume support, plus lazy-imported PyTorch and Hugging Face `datasets` adapters.
