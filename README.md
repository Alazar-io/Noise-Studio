# Noise Studio

**Noise Studio** (`noise-studio`) is a comprehensive, resource-aware Python audio augmentation toolkit for Automatic Speech Recognition (ASR), speech AI, and audio machine learning.

NOISE unifies **on-demand Hugging Face resource retrieval**, **six core audio augmentation categories**, **intelligent duration matching & crossfade looping**, **multi-source SNR/gain mixing**, waveform transformations, RIR reverberation, transcript-safe speech mixing, offline dataset generation, and optional PyTorch / Hugging Face integrations into one clean library.

---

## Key Capabilities

- **Six Augmentation Categories**:
  1. **Environmental Sounds** (real recordings from `AlazarW/noise-resources`: ESC-50's 50 classes across 5 groups + MUSAN environmental noise `free_sound`/`sound_bible`)
  2. **Music** (real MUSAN music across `fma`, `fma_western_art`, `hd_classical`, `jamendo`, `rfm` and source-verified genres)
  3. **Synthetic Noise** (local, offline `white`, `gaussian`, `pink`, `brown` noise via `noise_studio.generate`)
  4. **Room Acoustics** (local `room.reverb`, `room.echo`, `room.rir` convolution and user-provided impulse responses)
  5. **Telephone & Channel Effects** (local `channel.telephone`, `channel.low_quality`, `channel.clipping`, `channel.resampling`, `channel.quantization`, `channel.bandpass`, `channel.microphone`, `channel.codec`, `channel.mono`/`stereo`)
  6. **Background Speech** (real MUSAN `speech/librivox` & `speech/us_gov` plus `noise_studio.generate_babble`)
- **On-Demand Hugging Face Resource Retrieval (`AlazarW/noise-resources`)**: Fetches individual audio files via `hf_hub_download()` at a pinned repository revision without downloading the full 12 GB dataset; caches locally and supports offline execution (`NOISE_OFFLINE=1`).
- **Intelligent Duration Matching & Looping**: Automatically aligns sample rates, channels, and durations—covering arbitrarily long targets with constant-power crossfade looping (`loop=True`, `loop_mode="crossfade"|"basic"|"fade"`), random start offsets, or explicit non-looping policies (`error`, `pad_zero`, `pad_edge`).
- **Multi-Source Mixing (`noise_studio.mix`, `MixSources`)**: Combine multiple real and synthetic sources with independent per-source `snr_db` or `gain_db`, optional per-source filtering, `full_rms` vs. `active_rms` SNR measurement, explicit clipping policies (`limit`, `normalize`, `clip`, `none`), and full provenance tracking.
- **Core Pipeline Engine**: `Compose`, `OneOf`, and `SomeOf` with nested pipelines, probabilistic execution, deterministic `numpy.random.Generator` seed propagation, JSON serialization, and per-sample augmentation history tracking.
- **Transcript-Safe Speech Mixing**:
  - `BackgroundSpeech`, `AddBackgroundBabble`, and `generate_babble` mix interfering non-target speakers while preserving target ASR transcripts (`transcript_valid=True`).
  - `MultiSpeakerMix` mixes multiple target speakers, records time-aligned speaker annotations (`audio.speakers`), and explicitly updates or invalidates transcripts rather than silently corrupting labels.
- **Resource Manager (`noise_studio.resources`)**: Centralized discovery (`available()`, `browse()`, `list()`, `status()`, `info()`), on-demand `install()`, `remove()`, SHA-256 verification, license/source provenance, and local directory registration.
- **Offline Dataset Engine (`noise_studio.datasets`)**: Streaming directory or JSONL/CSV manifest ingestion, crash-safe JSONL output manifests, deterministic per-item seeding, error isolation, and automatic resume after interruption.
- **Framework Integrations (`noise_studio.integrations`)**: Optional adapters for PyTorch (`TorchAudioTransform`, `AugmentedAudioDataset`) and Hugging Face `datasets` (`HFAudioAugmenter`, `augment_hf_dataset`). Core `noise_studio` has **zero dependency** on PyTorch, `huggingface_hub`, or Hugging Face `datasets`.

---

## Installation

> **Package Name Note**: **Noise Studio** is published as `noise-studio` and imported in Python as `import noise_studio`.

### Core Library

```bash
pip install noise-studio
```

### Optional Extras

```bash
# Resource download helpers (requests, tqdm)
pip install "noise-studio[resources]"

# Hugging Face Hub on-demand audio resources (`huggingface-hub`)
pip install "noise-studio[huggingface]"

# PyTorch integration
pip install "noise-studio[torch]"

# Hugging Face datasets + Hub integration
pip install "noise-studio[hf]"

# Everything
pip install "noise-studio[all]"
```

### From Source (Development)

```bash
git clone https://github.com/Alazar-io/Noise-Studio.git
cd Noise-Studio
pip install -e ".[dev]"
```

---

## Quick Start

```python
import numpy as np
import noise_studio

# Works directly with NumPy arrays...
sr = 16000
t = np.arange(sr, dtype=np.float32) / sr
waveform = 0.3 * np.sin(2 * np.pi * 440.0 * t)

pipeline = noise_studio.Compose(
    [
        noise_studio.AddNoise(snr=(5, 20), noise_type="pink"),
        noise_studio.Volume(min_gain=-6, max_gain=6),
        noise_studio.Reverb(wet_dry=(0.2, 0.6)),
    ],
    sample_rate=sr,
    seed=42,
)

augmented = pipeline(waveform)
```

Using the `Audio` container also preserves sample rate, transcripts, speaker annotations, and full augmentation history:

```python
audio = noise_studio.Audio(samples=waveform, sample_rate=16000, transcript="turn on the lights")
augmented_audio = pipeline(audio)

print(augmented_audio.transcript)       # "turn on the lights"
print(augmented_audio.transcript_valid) # True
print(augmented_audio.history)          # Detailed list of applied transforms and parameters
```

---

## Augmentation Examples

### 1. Environmental Noise & SNR Control

```python
import noise_studio

# Synthetic colored noise at 10 dB SNR
aug = noise_studio.AddNoise(snr=10.0, noise_type="brown", seed=7)
noisy = aug(audio)

# Recorded environmental noise from a folder
env_aug = noise_studio.AddNoise(snr=(5.0, 15.0), noise_paths=["./my_noise_clips"])
noisy_env = env_aug(audio)
```

### 2. Composition Pipeline with Probabilities & Serialization

```python
import noise_studio

pipeline = noise_studio.Compose(
    [
        noise_studio.OneOf(
            [
                noise_studio.AddNoise(snr=(5, 20), noise_type="gaussian"),
                noise_studio.AddNoise(snr=(5, 20), noise_type="pink"),
            ],
            p=0.8,
        ),
        noise_studio.SpeedPerturbation(factors=[0.9, 1.0, 1.1], p=0.5),
        noise_studio.TelephoneBand(p=0.3),
        noise_studio.CodecSimulation(codec="mulaw", p=0.3),
    ],
    seed=2026,
)

pipeline.to_json("asr_pipeline.json")
restored = noise_studio.Compose.from_json("asr_pipeline.json")
```

### 3. Background Babble vs. Multi-Speaker Mixing

NOISE enforces an explicit distinction between **background interference** and **target speakers**:

```python
import noise_studio

# Background babble: original transcript remains valid
babble = noise_studio.AddBackgroundBabble(
    speech_sources=["./interfering_speakers"],
    num_speakers=(2, 4),
    snr=(3.0, 12.0),
    seed=11,
)
clean = noise_studio.Audio.load("utterance.wav", transcript="open the pod bay doors")
with_babble = babble(clean)
assert with_babble.transcript == "open the pod bay doors"
assert with_babble.transcript_valid is True

# Multi-speaker target mix: transcripts & speaker segments are updated
spk2 = noise_studio.Audio.load("speaker2.wav", transcript="i am sorry dave")
mixer = noise_studio.MultiSpeakerMix([spk2], overlap_ratio=0.25, transcript_mode="concatenate")
multi = mixer(clean)
print(multi.transcript)  # "open the pod bay doors i am sorry dave"
print(multi.speakers)    # [{'speaker_id': ..., 'start_sec': ..., 'end_sec': ..., 'transcript': ...}, ...]
```

If a target speaker in `MultiSpeakerMix` is missing a transcript when `transcript_mode="concatenate"` and `on_missing_transcript="raise"`, NOISE raises `TranscriptIntegrityError` rather than silently producing an incomplete label.

### 4. Reverberation

```python
import noise_studio

# Synthetic room impulse response
reverb = noise_studio.Reverb(rt60=(0.2, 0.6), wet_dry=(0.3, 0.7))

# Or real RIR files / registered OpenSLR 28 RIRs
real_reverb = noise_studio.Reverb(rir_paths=["./room_rirs"], wet_dry=0.5)
```

### 5. Six Categories & Functional API

```python
import noise_studio

target = noise_studio.Audio.load("utterance.wav")

# 1. Environmental Sounds (on-demand from AlazarW/noise-resources, cached locally)
rain = noise_studio.load("environmental.rain", seed=42)
dog = noise_studio.load("environmental.animals.dog", seed=42)

# 2. Music (source-verified MUSAN music hierarchy & genres)
classical = noise_studio.load("music.classical", seed=42)

# 3. Synthetic Noise (local, offline, reproducible)
pink = noise_studio.generate("pink", duration=10.0, sample_rate=16000, rms_level=0.05, seed=7)

# 4. Room Acoustics (local reverb, echo, and user RIR convolution)
reverb_audio = noise_studio.apply("room.reverb", target, wet_dry=0.4, seed=7)
echo_audio = noise_studio.apply("room.echo", target, delay_ms=110.0, decay=0.35, num_echoes=3)

# 5. Telephone & Channel Effects (local)
phone_audio = noise_studio.apply("channel.telephone", target)
degraded_audio = noise_studio.apply("channel.low_quality", target)

# 6. Background Speech & Multi-Speaker Babble
bg_speech = noise_studio.load("speech.librivox", seed=42)
babble = noise_studio.generate_babble(speakers=3, duration=10.0, sample_rate=16000, reverb=0.2, seed=42)
```

### 6. Automatic Duration Matching, Crossfade Looping & Multi-Source Mixing

Short noise or music clips are automatically resampled, channel-matched, and repeated using smooth constant-power cosine crossfades so a 120 s speech recording is completely covered even if a rain clip is 5–15 s:

```python
import noise_studio

# Single-source SNR mixing with crossfade looping (default)
noisy = noise_studio.add_noise(
    audio=target,
    noise="environmental.rain",
    snr_db=12.0,
    loop=True,
    loop_mode="crossfade",
    crossfade_sec=0.05,
    snr_mode="full_rms",  # or "active_rms" for speech with long pauses
    seed=2026,
)

# Multi-source mixing with independent SNR / gain controls and clipping protection
mixed = noise_studio.mix(
    audio=target,
    sources=[
        {"source": "environmental.rain", "snr_db": 10.0, "loop": True},
        {"source": "environmental.wind", "snr_db": 15.0, "loop": True},
        {"source": "music.classical", "gain_db": -18.0, "loop": True},
        {"source": "pink", "snr_db": 22.0, "lowpass_hz": 2500.0},
    ],
    clipping="limit",  # "limit" | "normalize" | "clip" | "none"
    seed=2026,
)

# Inspect exact resource IDs, Hub revision, and mixing parameters recorded for reproducibility
print(mixed.history[-1]["params"]["sources"])
```

---

## Resource Management & Environmental Noise Datasets

NOISE never downloads datasets during `pip install`. External datasets are fetched only on demand and tracked with source URLs, pinned revisions, SHA-256 checksums, and license metadata.

### Built-in Environmental & Speech Datasets

| Resource ID | Description | License | Notes |
|---|---|---|---|
| `noise-resources` | Hosted Hub collection `AlazarW/noise-resources` (2,016 MUSAN + 2,000 ESC-50) | Mixed (`CC-BY-NC-3.0` ESC-50, `CC-BY-4.0` MUSAN) | On-demand single-file retrieval via `hf_hub_download()`; pinned commit revision |
| `musan` | MUSAN corpus (`noise/free-sound`, `noise/sound-bible`, `speech`, `music`) | `CC-BY-4.0` | OpenSLR 17 (~11 GB archive) |
| `esc50` | ESC-50 Environmental Sound Classification (50 classes, 2000 clips) | `CC-BY-NC-3.0` | Non-commercial license; indexed via `meta/esc50.csv` |
| `rir` | Room Impulse Response & Noise Database (OpenSLR 28) | `Apache-2.0` | Simulated RIRs, real RIRs, and point-source noises |
| `librispeech_dev_clean` | LibriSpeech `dev-clean` speech corpus (OpenSLR 12) | `CC-BY-4.0` | English read speech |
| `chime3_noise` | CHiME-3 noisy environment recordings | Challenge Terms | Manual download required; register local folder via `register()` |

> **Dataset Licensing vs. NOISE Software License**: The NOISE Python codebase (`noise-studio`) is licensed under Apache-2.0. External audio datasets (whether streamed from `AlazarW/noise-resources` or downloaded from upstream archives) remain governed by their respective upstream licenses and attribution terms: **ESC-50 is non-commercial (`CC-BY-NC-3.0`)**, whereas **MUSAN (`CC-BY-4.0`)** and **OpenSLR 28 RIR (`Apache-2.0`)** include per-source attribution/license files. OpenSLR 28 RIR recordings are not bundled in `AlazarW/noise-resources`. Do not treat hosted third-party recordings as uniformly cleared for unrestricted commercial redistribution.

### Resource Discovery, On-Demand Install, Cache & Offline Mode

```python
import noise_studio

# Inspect available datasets/categories without downloading audio
print(noise_studio.resources.available())
print(noise_studio.resources.browse("environmental.rain")[:3])
print(noise_studio.resources.status())

# Install only a targeted subset (or let noise_studio.load / noise_studio.add_noise fetch lazily on demand)
noise_studio.resources.install("environmental.rain", limit=5)

# Offline mode: reuse previously cached Hub files without network requests
noise_studio.set_config(noise_studio.NoiseConfig(offline_mode=True))  # or export NOISE_OFFLINE=1

# Remove cached Hub or downloaded files
noise_studio.resources.remove("noise-resources")
```

### Downloading, Selecting Categories, and Augmenting

```python
import noise_studio

# Inspect available datasets, categories, and license metadata
print(noise_studio.resources.list())
print(noise_studio.resources.categories("esc50"))

# Download datasets explicitly on demand (resumable if interrupted)
noise_studio.resources.download("musan")
noise_studio.resources.download("esc50")

# Select environmental subsets by category (or specific filename)
wind_noise = noise_studio.resources.get("esc50", category="wind")
traffic_noise = noise_studio.resources.get("esc50", category="traffic")
musan_noise = noise_studio.resources.get("musan", category="noise")

# Use ResourceSelection directly in AddNoise or BackgroundNoise
pipeline = noise_studio.Compose(
    [
        noise_studio.AddNoise(noise=wind_noise, snr_db=15),
        noise_studio.AddNoise(noise=musan_noise, snr_db=(8, 18)),
    ],
    seed=42,
)

# Register your own directory (subfolders like traffic/, wind/, indoor/ are auto-discovered)
noise_studio.resources.register(
    "my_env_noise",
    "/path/to/env_audio",
    category="noise",
    license="internal",
)

# Or use directly with DatasetGenerator (pipelines serialize resource references, not audio)
from noise_studio.datasets import DatasetGenerator
summary = DatasetGenerator(pipeline, "./augmented_asr", seed=42).generate("./clean_wavs")

# Inspect and manage cache
print(noise_studio.resources.cache_info())
noise_studio.resources.clear_cache("musan")
```

### Supported ESC-50 Categories

- **Native ESC-50 classes (50):** `rain`, `wind`, `thunderstorm`, `sea_waves`, `water_drops`, `pouring_water`, `car_horn`, `engine`, `siren`, `train`, `airplane`, `helicopter`, `keyboard_typing`, `mouse_click`, `vacuum_cleaner`, `washing_machine`, `clock_alarm`, `clock_tick`, `door_wood_knock`, `door_wood_creaks`, `glass_breaking`, `clapping`, `footsteps`, `laughing`, `dog`, etc.
- **Semantic group aliases:** `traffic` (`car_horn`, `engine`, `siren`, `train`), `vehicles`, `water`, `weather`, `indoor` / `household`, `human_activity`, `urban`, `natural`, `animals`, `environmental` / `noise`.
- Missing categories (for example requesting `"crowd"` on `esc50`) raise `ResourceNotFoundError` rather than silently substituting unrelated recordings.

---

## Offline Dataset Generation

Generate reproducible augmented ASR datasets from a directory tree (reading optional sidecar `.txt` transcripts) or a JSONL/CSV manifest, with automatic crash-safe resume:

```python
from noise_studio import Compose, AddNoise, Volume, Reverb
from noise_studio.datasets import DatasetGenerator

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
import noise_studio
from noise_studio.integrations.torch import AugmentedAudioDataset, TorchAudioTransform

pipeline = noise_studio.Compose([noise_studio.AddNoise(snr=(5, 20)), noise_studio.Volume()])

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
import noise_studio
from noise_studio.integrations.huggingface import augment_hf_dataset

pipeline = noise_studio.Compose([noise_studio.AddNoise(snr=(8, 18), noise_type="gaussian")])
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
