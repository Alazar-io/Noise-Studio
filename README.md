# NOISE

**NOISE** (`noise-audio`) is a comprehensive, resource-aware Python audio augmentation toolkit for Automatic Speech Recognition (ASR), speech AI, and audio machine learning.

NOISE unifies waveform transformations, mathematically exact SNR noise mixing, room impulse response (RIR) reverberation, transcript-safe speech and babble mixing, recording/codec simulation, dataset resource management, deterministic offline dataset generation, and optional PyTorch / Hugging Face integrations into one clean library.

---

## Key Capabilities

- **Core Pipeline Engine**: `Compose`, `OneOf`, and `SomeOf` with nested pipelines, probabilistic execution, deterministic `numpy.random.Generator` seed propagation, JSON serialization, and per-sample augmentation history tracking.
- **Environmental Noise**: Synthetic `white`, `gaussian`, `pink` ($1/f$), and `brown` ($1/f^2$) noise plus recorded environmental audio and registered resource datasets mixed at exact target SNR (dB), with safe handling of silent audio, mismatched sample rates, and mono/stereo channels.
- **Waveform & Spectral Transforms**: `Volume`, `GainPerturbation`, `Normalize`, `SpeedPerturbation`, `TimeStretch` (phase vocoder), `PitchShift`, `LowPassFilter`, `HighPassFilter`, `BandPassFilter`, and `TelephoneBand`.
- **Reverberation**: `Reverb` via FFT convolution with user RIR arrays/files, registered RIR datasets, or built-in synthetic exponential RIRs, with direct-path alignment and wet/dry mixing.
- **Transcript-Safe Speech Mixing**:
  - `BackgroundSpeech` and `AddBackgroundBabble` mix interfering non-target speakers while preserving target ASR transcripts (`transcript_valid=True`).
  - `MultiSpeakerMix` mixes multiple target speakers, records time-aligned speaker annotations (`audio.speakers`), and explicitly updates or invalidates transcripts rather than silently corrupting labels.
- **Recording & Codec Simulation**: `MicrophoneProfile` (approximate spectral EQ curves), `Clipping`, `Quantization` / `BitDepthReduction`, `SampleRateDegradation`, and `CodecSimulation` (pure-NumPy G.711 `mulaw`/`alaw` plus optional `ffmpeg` round-trips for `mp3`/`opus`/`aac`).
- **Resource Manager (`noise.resources`)**: Centralized registry with license/source provenance, resumable HTTP downloads, SHA-256 verification, safe archive extraction, cache inspection/cleanup, and local directory registration.
- **Offline Dataset Engine (`noise.datasets`)**: Streaming directory or JSONL/CSV manifest ingestion, crash-safe JSONL output manifests, deterministic per-item seeding, error isolation, and automatic resume after interruption.
- **Framework Integrations (`noise.integrations`)**: Optional adapters for PyTorch (`TorchAudioTransform`, `AugmentedAudioDataset`) and Hugging Face `datasets` (`HFAudioAugmenter`, `augment_hf_dataset`). Core `noise` has **zero dependency** on PyTorch or Hugging Face.

---

## Installation

> **Package Name Note**: The PyPI distribution name `noise` is held by an unrelated Perlin-noise package. Install NOISE using `noise-audio`, and import it as `import noise`.

### Core Library

```bash
pip install noise-audio
```

### Optional Extras

```bash
# Resource download helpers (requests, tqdm)
pip install "noise-audio[resources]"

# PyTorch integration
pip install "noise-audio[torch]"

# Hugging Face datasets integration
pip install "noise-audio[hf]"

# Everything
pip install "noise-audio[all]"
```

### From Source (Development)

```bash
git clone https://github.com/Alazar-io/Noise.git
cd Noise
pip install -e ".[dev]"
```

---

## Quick Start

```python
import numpy as np
import noise

# Works directly with NumPy arrays...
sr = 16000
t = np.arange(sr, dtype=np.float32) / sr
waveform = 0.3 * np.sin(2 * np.pi * 440.0 * t)

pipeline = noise.Compose(
    [
        noise.AddNoise(snr=(5, 20), noise_type="pink"),
        noise.Volume(min_gain=-6, max_gain=6),
        noise.Reverb(wet_dry=(0.2, 0.6)),
    ],
    sample_rate=sr,
    seed=42,
)

augmented = pipeline(waveform)
```

Using the `Audio` container also preserves sample rate, transcripts, speaker annotations, and full augmentation history:

```python
audio = noise.Audio(samples=waveform, sample_rate=16000, transcript="turn on the lights")
augmented_audio = pipeline(audio)

print(augmented_audio.transcript)       # "turn on the lights"
print(augmented_audio.transcript_valid) # True
print(augmented_audio.history)          # Detailed list of applied transforms and parameters
```

---

## Augmentation Examples

### 1. Environmental Noise & SNR Control

```python
import noise

# Synthetic colored noise at 10 dB SNR
aug = noise.AddNoise(snr=10.0, noise_type="brown", seed=7)
noisy = aug(audio)

# Recorded environmental noise from a folder
env_aug = noise.AddNoise(snr=(5.0, 15.0), noise_paths=["./my_noise_clips"])
noisy_env = env_aug(audio)
```

### 2. Composition Pipeline with Probabilities & Serialization

```python
import noise

pipeline = noise.Compose(
    [
        noise.OneOf(
            [
                noise.AddNoise(snr=(5, 20), noise_type="gaussian"),
                noise.AddNoise(snr=(5, 20), noise_type="pink"),
            ],
            p=0.8,
        ),
        noise.SpeedPerturbation(factors=[0.9, 1.0, 1.1], p=0.5),
        noise.TelephoneBand(p=0.3),
        noise.CodecSimulation(codec="mulaw", p=0.3),
    ],
    seed=2026,
)

pipeline.to_json("asr_pipeline.json")
restored = noise.Compose.from_json("asr_pipeline.json")
```

### 3. Background Babble vs. Multi-Speaker Mixing

NOISE enforces an explicit distinction between **background interference** and **target speakers**:

```python
import noise

# Background babble: original transcript remains valid
babble = noise.AddBackgroundBabble(
    speech_sources=["./interfering_speakers"],
    num_speakers=(2, 4),
    snr=(3.0, 12.0),
    seed=11,
)
clean = noise.Audio.load("utterance.wav", transcript="open the pod bay doors")
with_babble = babble(clean)
assert with_babble.transcript == "open the pod bay doors"
assert with_babble.transcript_valid is True

# Multi-speaker target mix: transcripts & speaker segments are updated
spk2 = noise.Audio.load("speaker2.wav", transcript="i am sorry dave")
mixer = noise.MultiSpeakerMix([spk2], overlap_ratio=0.25, transcript_mode="concatenate")
multi = mixer(clean)
print(multi.transcript)  # "open the pod bay doors i am sorry dave"
print(multi.speakers)    # [{'speaker_id': ..., 'start_sec': ..., 'end_sec': ..., 'transcript': ...}, ...]
```

If a target speaker in `MultiSpeakerMix` is missing a transcript when `transcript_mode="concatenate"` and `on_missing_transcript="raise"`, NOISE raises `TranscriptIntegrityError` rather than silently producing an incomplete label.

### 4. Reverberation

```python
import noise

# Synthetic room impulse response
reverb = noise.Reverb(rt60=(0.2, 0.6), wet_dry=(0.3, 0.7))

# Or real RIR files / registered OpenSLR 28 RIRs
real_reverb = noise.Reverb(rir_paths=["./room_rirs"], wet_dry=0.5)
```

---

## Resource Management

NOISE never downloads datasets during `pip install`. External datasets are fetched only on demand and tracked with source URLs, licenses, and checksums:

```python
import noise

# Inspect available datasets and license metadata
print(noise.resources.list())
print(noise.resources.info("rir"))

# Download OpenSLR RIRs (Apache-2.0) or MUSAN (CC-BY-4.0)
noise.resources.download("rir")
noise.resources.download("musan")

# Use a downloaded resource directly in augmentations
aug = noise.AddNoise(snr=(5, 18), resource="musan", resource_category="noise")

# Or register your own local audio collection
noise.resources.register("office_ambience", "/path/to/office_wavs", category="noise", license="internal")

# Inspect and manage cache
print(noise.resources.cache_info())
noise.resources.clear_cache("musan")
```

---

## Offline Dataset Generation

Generate reproducible augmented ASR datasets from a directory tree (reading optional sidecar `.txt` transcripts) or a JSONL/CSV manifest, with automatic crash-safe resume:

```python
from noise import Compose, AddNoise, Volume, Reverb
from noise.datasets import DatasetGenerator

pipeline = Compose(
    [
        AddNoise(snr=(5, 20), noise_type="pink"),
        Volume(min_gain=-4, max_gain=4),
        Reverb(wet_dry=(0.2, 0.5)),
    ]
)

generator = DatasetGenerator(
    pipeline=pipeline,
    output_dir="./augmented_librispeech",
    seed=42,
    num_copies=2,
    resume=True,
)

summary = generator.generate("./clean_wavs")
print(summary)
```

Each line in `manifest.jsonl` records `original_id`, `output_id`, `original_path`, `output_path`, `transcript`, `transcript_valid`, `speakers`, `augmentations`, `parameters`, `seed`, `sample_rate`, `num_channels`, `duration`, `resources`, and `status`.

---

## PyTorch & Hugging Face Integration

### PyTorch

```python
from torch.utils.data import DataLoader
import noise
from noise.integrations.torch import AugmentedAudioDataset, TorchAudioTransform

pipeline = noise.Compose([noise.AddNoise(snr=(5, 20)), noise.Volume()])

# Tensor transform
tensor_aug = TorchAudioTransform(pipeline, sample_rate=16000)

# Dataset + DataLoader
dataset = AugmentedAudioDataset(
    items=[("clip1.wav", "hello"), ("clip2.wav", "world")],
    transform=pipeline,
    sample_rate=16000,
    seed=42,
    deterministic_per_index=True,
)
loader = DataLoader(dataset, batch_size=2)
```

### Hugging Face `datasets`

```python
import noise
from noise.integrations.huggingface import augment_hf_dataset

pipeline = noise.Compose([noise.AddNoise(snr=(8, 18), noise_type="gaussian")])
augmented_ds = augment_hf_dataset(hf_dataset, pipeline, audio_column="audio", transcript_column="text", seed=42)
```

---

## Supported Audio Formats & Dependencies

- **Core dependencies**: `numpy >= 1.24`, `scipy >= 1.11`, `soundfile >= 0.12`.
- **Audio formats**: WAV, FLAC, OGG, AIFF, AU (via `libsndfile` / `soundfile`); MP3/Opus/AAC codec simulation optionally uses `ffmpeg` if installed on `PATH`.
- **Python versions**: 3.10 – 3.14.

## Known Limitations

- `MicrophoneProfile` applies an approximate FFT magnitude EQ curve and does not model nonlinear microphone diaphragm physics or spatial polar patterns.
- `CodecSimulation` supports `mulaw` and `alaw` natively; `mp3`, `opus`, and `aac` require an external `ffmpeg` binary on `PATH`.
- Large external corpus checksums (`musan`, `rir`, `esc50`) are verified when SHA-256 digests are registered; `chime3_noise` requires manual download due to challenge registration terms.
- Dataset generation currently executes single-process streaming; multi-process worker pools are planned for a future milestone.

## Roadmap

- Multi-process parallel dataset generation workers.
- Built-in CLI (`noise augment`, `noise dataset`, `noise resources`).
- Additional acoustic room simulation (image-source geometric RIR modeling) and packet-loss concealment (PLC) simulation.
- Expanded Hugging Face Hub dataset adapters and streaming benchmarks.

## Contributing & License

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and testing instructions.

Licensed under the [Apache License 2.0](LICENSE).
