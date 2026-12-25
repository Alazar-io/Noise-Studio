# API Reference

## Top-Level Functional API (`noise_studio.api` / `noise_studio`)
- `noise_studio.load(source, *, seed=None, sample_rate=None, mono=False, repo_id=None, revision=None) -> Audio`
- `noise_studio.generate(kind="white", *, duration=10.0, sample_rate=16000, num_channels=1, seed=None, rms_level=None, amplitude=None, speakers=3, **kwargs) -> Audio`
- `noise_studio.apply(effect, audio, *, impulse_response=None, seed=None, sample_rate=16000, **kwargs) -> Audio`
- `noise_studio.add_noise(audio, noise="environmental", *, snr_db=None, snr=(5.0, 20.0), gain_db=None, loop=True, loop_mode="crossfade", crossfade_sec=0.05, random_start=True, short_policy="error", clipping="limit", snr_mode="full_rms", sample_rate=16000, seed=None, **kwargs) -> Audio`
- `noise_studio.mix(audio, sources, *, sample_rate=16000, default_snr_db=10.0, loop=True, loop_mode="crossfade", crossfade_sec=0.05, random_start=True, short_policy="error", clipping="limit", clip_peak=0.99, snr_mode="full_rms", repo_id=None, revision=None, seed=None) -> Audio`
- `noise_studio.generate_babble(speakers=3, *, duration=10.0, sample_rate=16000, num_channels=1, speech_sources=None, resource="speech", speaker_gain_jitter_db=(-4.0, 4.0), loop=True, loop_mode="crossfade", crossfade_sec=0.05, reverb=False, rms_level=0.1, clipping="limit", clip_peak=0.99, seed=None) -> Audio`

## Core (`noise_studio.core`)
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

## Augmentations (`noise_studio.augmentations`)
- **Noise**: `AddNoise`, `AddWhiteNoise`, `AddGaussianNoise`, `AddPinkNoise`, `AddBrownNoise`, `BackgroundNoise`, `mix_at_snr`, `compute_rms`
- **Mixing & Looping**: `MixSources`, `mix_audio_sources`, `fit_audio_duration`, `apply_clipping_policy`, `compute_active_rms`
- **Volume & Dynamics**: `Volume`, `GainPerturbation`, `Normalize`
- **Time & Pitch**: `SpeedPerturbation`, `TimeStretch`, `PitchShift`
- **Filtering**: `LowPassFilter`, `HighPassFilter`, `BandPassFilter`, `TelephoneBand`
- **Reverberation & Echo**: `Reverb`, `Echo`, `generate_synthetic_rir`
- **Recording & Codec**: `MicrophoneProfile`, `Clipping`, `Quantization`, `BitDepthReduction`, `SampleRateDegradation`, `CodecSimulation`
- **Speech Mixing**: `BackgroundSpeech`, `AddBackgroundBabble`, `MultiSpeakerMix`, `generate_babble`

## Resources (`noise_studio.resources`)
- `resources` (default `ResourceManager` instance)
  - `.available() -> list[str]`
  - `.catalog(*, repo_id=None, revision=None, refresh=False) -> HubCatalog`
  - `.browse(query=None, *, dataset=None, taxonomy_main=None, taxonomy_subcategory=None, taxonomy_sound_class=None, tag=None, license_status=None, min_duration=None, max_duration=None) -> list[HubRecording]`
  - `.load(source, *, seed=None, sample_rate=None, mono=False, repo_id=None, revision=None) -> Audio`
  - `.install(target="noise-resources", *, query=None, limit=None, revision=None, force=False, verify=True)`
  - `.remove(target=None) -> int`
  - `.status() -> dict[str, Any]`
  - `.list(downloaded_only=False)`
  - `.info(name)`
  - `.categories(name) -> list[str]`
  - `.get(name, category=None, filename=None, repo_id=None, revision=None) -> ResourceSelection`
  - `.download(name, force=False, verify=True)`
  - `.register(name, path, category="noise", license="custom", subcategories=None, metadata_csv=None, ...)`
  - `.register_spec(spec: ResourceSpec)`
  - `.unregister(name)`
  - `.get_files(name, category=None, filename=None)`
  - `.sample_file(name, category=None, filename=None, rng=None)`
  - `.cache_info()`, `.clear_cache(name=None)`
- `ResourceSelection(resource, category=None, filename=None, files=(), recordings=(), license="", source_url="", repo_id=None, revision=None)`
- `HubCatalog`, `HubRecording`, `download_hf_file`

## Datasets (`noise_studio.datasets`)
- `DatasetGenerator(pipeline, output_dir, seed=42, target_sr=None, mono=False, num_copies=1, output_format="wav", resume=True, fail_fast=False)`
- `DatasetItem`, `ManifestEntry`, `DatasetManifest`, `AudioProcessor`, `ResumeTracker`

## Integrations (`noise_studio.integrations`)
- `noise_studio.integrations.torch`: `TorchAudioTransform`, `AugmentedAudioDataset`
- `noise_studio.integrations.huggingface`: `HFAudioAugmenter`, `augment_hf_dataset`
