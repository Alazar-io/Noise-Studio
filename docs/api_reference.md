# API Reference

## Core (`noise.core`)
- `Audio(samples, sample_rate, transcript=None, transcript_valid=True, speakers=..., metadata=..., history=...)`
  - `.load(path, target_sr=None, mono=False, transcript=None, metadata=None) -> Audio`
  - `.save(path, subtype=None) -> Path`
  - `.resample(target_sr) -> Audio`
  - `.to_mono() -> Audio`
  - `.match_channels(target_channels) -> Audio`
  - `.rms() -> float`, `.peak() -> float`, `.is_silent(threshold=1e-7) -> bool`
- `BaseAugmentation(p=1.0, seed=None, sample_rate=None, name=None)`
- `Compose(transforms, p=1.0, seed=None, sample_rate=None, record_history=True)`
- `OneOf(transforms, weights=None, p=1.0, seed=None)`
- `SomeOf(transforms, num_transforms=(1, 2), replace=False, p=1.0, seed=None)`
- `NoiseConfig`, `get_config()`, `set_config()`

## Augmentations (`noise.augmentations`)
- **Noise**: `AddNoise`, `AddWhiteNoise`, `AddGaussianNoise`, `AddPinkNoise`, `AddBrownNoise`, `BackgroundNoise`, `mix_at_snr`, `compute_rms`
- **Volume & Dynamics**: `Volume`, `GainPerturbation`, `Normalize`
- **Time & Pitch**: `SpeedPerturbation`, `TimeStretch`, `PitchShift`
- **Filtering**: `LowPassFilter`, `HighPassFilter`, `BandPassFilter`, `TelephoneBand`
- **Reverberation**: `Reverb`, `generate_synthetic_rir`
- **Recording & Codec**: `MicrophoneProfile`, `Clipping`, `Quantization`, `BitDepthReduction`, `SampleRateDegradation`, `CodecSimulation`
- **Speech Mixing**: `BackgroundSpeech`, `AddBackgroundBabble`, `MultiSpeakerMix`

## Resources (`noise.resources`)
- `resources` (default `ResourceManager` instance)
  - `.list(downloaded_only=False)`
  - `.info(name)`
  - `.download(name, force=False, verify=True)`
  - `.register(name, path, category="noise", license="custom", ...)`
  - `.unregister(name)`
  - `.get_files(name, category=None)`
  - `.sample_file(name, category=None, rng=None)`
  - `.cache_info()`, `.clear_cache(name=None)`

## Datasets (`noise.datasets`)
- `DatasetGenerator(pipeline, output_dir, seed=42, target_sr=None, mono=False, num_copies=1, output_format="wav", resume=True, fail_fast=False)`
- `DatasetItem`, `ManifestEntry`, `DatasetManifest`, `AudioProcessor`, `ResumeTracker`

## Integrations (`noise.integrations`)
- `noise.integrations.torch`: `TorchAudioTransform`, `AugmentedAudioDataset`
- `noise.integrations.huggingface`: `HFAudioAugmenter`, `augment_hf_dataset`
