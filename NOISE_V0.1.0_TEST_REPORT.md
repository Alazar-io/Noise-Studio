# NOISE v0.1.0 Test & Readiness Report

**Date:** 2026-12-24  
**Repository:** `https://github.com/Alazar-io/Noise.git` (local workspace: `D:\NOISE`)  
**Tested Version:** `noise-audio` `0.1.0` (`8afa921` on `main`)

---

## 1. Environment Information

- **Operating System:** Windows (`win32`)
- **Python Version:** `3.14.2`
- **Core Dependencies:**
  - `numpy`: `2.4.4`
  - `scipy`: `1.18.1`
  - `soundfile`: `0.14.0`
- **Optional & Development Dependencies Installed:**
  - `torch`: `2.13.0`
  - `datasets`: `5.0.0`
  - `huggingface_hub`: `1.21.0`
  - `requests`: `2.32.5`
  - `tqdm`: `4.67.1`
  - `pytest`: `8.3.2`
  - `ruff`: `0.17.8`
  - `mypy`: `2.5.0`
  - `build`: `1.6.1`
  - `twine`: `7.0.0`
  - `ffmpeg`: `C:\ffmpeg-2026-07-16-git-ceabc9b306-full_build\bin\ffmpeg.exe`
- **Notes:** Tested in the existing Python environment without creating a new virtual environment. All generated test datasets and outputs were written to isolated `tempfile.TemporaryDirectory` paths.

---

## 2. Git and Package Version Information

- **Package Version:** `0.1.0` (`noise.__version__`)
- **Import Location:** `D:\NOISE\src\noise\__init__.py` (editable install `noise-audio==0.1.0`)
- **Distribution Name:** `noise-audio` (in `pyproject.toml`)
- **Git Branch:** `main` (tracking `origin/main`)
- **Latest Commit:** `8afa921` (`Simplify resume condition in ResumeTracker`)
- **Working Tree Status (prior to writing this report):** `nothing to commit, working tree clean`

---

## 3. Existing Quality Check Results

| Check | Command | Exit Code | Result |
|---|---|---:|---|
| Unit & integration tests | `pytest -v` | `0` | **PASS** — `31 passed` in `13.59s` (`1213 warnings` from `pytest-asyncio` on Python 3.14) |
| Linter | `ruff check src tests` | `0` | **PASS** — `All checks passed!` |
| Type checker | `mypy src/noise` | `0` | **PASS** — `Success: no issues found in 39 source files` |
| Package build | `python -m build` | `0` | **PASS** — built `dist/noise_audio-0.1.0.tar.gz` and `dist/noise_audio-0.1.0-py3-none-any.whl` (with `setuptools` deprecation warnings on `[project.license]` table / license classifier) |
| Package metadata check | `twine check dist/*` | `0` | **PASS** — both `.whl` and `.tar.gz` passed |

---

## 4. Feature-by-Feature Test Results

All functional tests used synthetic temporary WAV files covering clean speech-like 16 kHz audio (`2.5 s`), short (`20 ms`, `320 samples`), ultra-short (`10` and `15` samples), longer (`12.0 s`), mono across `8 kHz` / `16 kHz` / `44.1 kHz` / `48 kHz`, stereo `(2, N)`, and all-zero silent audio.

### 4.1 Audio Handling

| Feature | Status | Details |
|---|---|---|
| Loading & saving WAV files (`load_audio`, `save_audio`, `Audio.load`, `Audio.save`, `get_audio_info`) | **PASS** | Stereo & mono round-trips succeeded (`max_err=0.00e+00` for float->WAV->float32); `get_audio_info` read `WAV/PCM_16`, `16000` Hz, `2.5` s accurately. |
| Audio validation (`validate_waveform`, `validate_sample_rate`) | **PASS** | Raised `AudioValidationError` on empty arrays, 3D arrays, `NaN`, `Inf`, `sample_rate=0`, `sample_rate=-8000`, and `sample_rate=True`. |
| Mono/stereo conversion (`to_mono`, `match_channels`) | **PASS** | Stereo `(2, N)` downmixed cleanly to 1D `(N,)`; mono broadcast cleanly to `(2, N)`. |
| Resampling (`resample_audio`, `Audio.resample`) | **PASS** | `48 kHz -> 16 kHz` and `8 kHz -> 16 kHz` produced exact expected sample counts (`24000` for `1.5 s`). |
| RMS, peak, and silence detection | **PASS** | `silent_16k.is_silent() is True` (`rms=0.0`, `peak=0.0`); non-silent audio returned expected positive values. |
| Integer PCM normalization | **PASS** | `int16` `[0, 16384, -32768]` normalized to `[0.0, 0.5, -1.0]`; `uint8` `[128, 255, 0]` normalized to `[0.0, 127/128, -1.0]`. |

### 4.2 Noise Augmentation

| Feature | Status | Details |
|---|---|---|
| White noise (`AddNoise(noise_type="white")`) | **PASS** | SNR error `< 0.05 dB` across `-5, 0, 10, 20 dB`; stereo, silent, and 10-sample inputs handled without NaN/Inf. |
| Pink noise (`AddNoise(noise_type="pink")`) | **PASS** | SNR error `< 0.05 dB` across `-5, 0, 10, 20 dB`; stereo, silent, and 10-sample inputs handled safely. |
| Brown noise (`AddNoise(noise_type="brown")`) | **PASS** | SNR error `< 0.05 dB` across `-5, 0, 10, 20 dB`; stereo, silent, and 10-sample inputs handled safely. |
| Gaussian noise (`AddNoise(noise_type="gaussian")`) | **PASS** | SNR error `< 0.05 dB` across `-5, 0, 10, 20 dB`; stereo, silent, and 10-sample inputs handled safely. |
| Background noise from audio files & directories | **PASS** | Mixed 8 kHz mono noise into 16 kHz mono (`SNR=10.00 dB`), 16 kHz stereo, 48 kHz mono, and tiled 1 s noise across 12 s speech cleanly. |
| SNR-controlled mixing (`mix_at_snr`) | **PASS** | Exact RMS scaling verified across negative, zero, and positive SNRs; silent targets safely skipped without division-by-zero. |

### 4.3 Other Augmentations

| Feature | Status | Details |
|---|---|---|
| `Volume` & `GainPerturbation` | **PASS** | `+6.0 dB` increased RMS by `10^(6/20)` (`< 1e-4` rel err); stereo shapes preserved. |
| `Normalize` (peak & RMS) | **PASS** | Peak `-3 dB` and RMS `-20 dB` accurate; silent audio safely returned zeros. |
| `SpeedPerturbation` | **PASS** | `speed=1.2` scaled `2.5 s` duration to `2.5 / 1.2` s at fixed `16000` Hz; `preserve_duration=True` maintained exact `num_samples`. |
| `TimeStretch` | **FAIL** (edge case) | **PASS** for `>= 16` samples (`16`, `32`, `320`, `24000` samples; `rate=0.85` scaled duration accurately on mono & stereo). **FAIL** for `< 16` samples (`10` and `15` samples raise `ValueError` in `phase_vocoder_stretch`). See Bug #1. |
| `PitchShift` | **FAIL** (edge case) | **PASS** for `>= 16` samples (`+2.0` semitones shifted `440 Hz` peak to `494.00 Hz`, expected `493.88 Hz`, preserving exact duration). **FAIL** for `< 16` samples (`10` and `15` samples raise `ValueError`). See Bug #1. |
| Butterworth filters (`LowPassFilter`, `HighPassFilter`, `BandPassFilter`) | **PASS** | Preserved sample counts, sample rates, and channels across `8 kHz`, `16 kHz`, `48 kHz`, stereo, and `10`-sample audio without NaN/Inf. |
| `TelephoneBand` | **PASS** | Preserved sample counts and sample rates across `8 kHz`, `16 kHz`, `48 kHz`, and stereo. |
| `Reverb` | **PASS** | Verified with synthetic RIR, array RIR, directory of `16 kHz`/`48 kHz` RIR files, `wet_dry=0.0` (matches dry), stereo, and silent audio. *(Note: in-memory `rir` array is dropped on `to_dict()`/`from_dict()` serialization; see Bug #2 / Caveat).* |
| `MicrophoneProfile` | **PASS** | All 5 presets (`smartphone`, `laptop`, `headset`, `distant`, `telephone`) and custom `(freqs_hz, gains_db)` preserved duration and finite output. |
| `Clipping`, `Quantization` / `BitDepthReduction` | **PASS** | Hard/soft clipping and 6/8-bit quantization (with & without TPDF dither) preserved duration and finite values. |
| `SampleRateDegradation` | **PASS** | `restore_sr=True` preserved `16000` Hz & sample count; `restore_sr=False` downsampled cleanly (`8000` Hz, `20000` samples for `2.5 s`). |
| `CodecSimulation` | **PASS** | Built-in ITU-T G.711 `mulaw` and `alaw` passed; `ffmpeg`-backed `mp3`, `opus`, and `aac` round-trips also passed. |

### 4.4 Speech Mixing

| Feature | Status | Details |
|---|---|---|
| `BackgroundSpeech` | **PASS** | Mixed `8 kHz` background speech into `16 kHz` target; preserved `transcript` and `transcript_valid=True`; silent target remained finite. *(In-memory serialization fails; see Bug #2).* |
| `AddBackgroundBabble` | **PASS** | Mixed 3 speakers with independent gains; preserved `transcript` and `transcript_valid=True`. *(In-memory serialization fails; see Bug #2).* |
| `MultiSpeakerMix` | **PASS** | Mixed target speakers with randomized selection/order (`'selam new dehna negn indemin neh'`), recorded sorted `audio.speakers` segments (`start_sec`, `end_sec`, `gain_db`, `transcript`), and updated duration. *(In-memory serialization fails; see Bug #2).* |
| Transcript integrity protection | **PASS** | Raised `TranscriptIntegrityError` when `on_missing_transcript="raise"` and a target speaker lacked a transcript; `transcript_mode="invalidate"` set `transcript=None` and `transcript_valid=False`. |

### 4.5 Augmentation Pipelines

| Feature | Status | Details |
|---|---|---|
| `Compose`, `OneOf`, `SomeOf` | **PASS** | Sequential, weighted choice, and subset composition worked seamlessly on `Audio` and NumPy inputs. |
| Transform probabilities (`p`) | **PASS** | `p=0.0` skipped deterministically; `p=0.5` applied `43/100` times across seeds `0..99`. |
| Deterministic seeding | **PASS** | Fixed `seed` on `Compose` produced identical waveforms across repeated calls and after JSON reload. |
| Pipeline serialization (`to_dict`/`from_dict`/`to_json`/`from_json`) | **FAIL** (partial) | **PASS** for standard transforms and path/resource-backed `BackgroundSpeech`. **FAIL** for `MultiSpeakerMix`, and for `BackgroundSpeech` / `AddBackgroundBabble` initialized with in-memory `Audio` objects. `Reverb(rir=np_array)` silently loses its array on round-trip. See Bug #2. |
| Per-step augmentation history | **PASS** | `audio.history` recorded transform names, sampled parameters, sample rate, channels, duration, and resource IDs. |

---

## 5. `DatasetGenerator` Test Results

| Check | Status | Details |
|---|---|---|
| Folder input + nested folders + `.txt` sidecars | **PASS** | Processed all 9 files (including `nested/stereo_16k.wav`) while preserving nested relative output paths under `output_dir/audio/...` and reading sidecar `.txt` transcripts. |
| JSONL manifest input | **PASS** | Processed valid entries and recorded failed entries cleanly. |
| CSV manifest input | **PASS** | Processed valid entries and recorded failed entries cleanly. |
| Multiple copies (`num_copies=2`) | **PASS** | Generated `18` distinct outputs (`__aug_000`, `__aug_001`) with distinct deterministic per-copy seeds. |
| Streaming behavior | **PASS** | `iter_directory_items` and `iter_manifest_items` are both Python generator functions; peak Python heap during 60-clip generation was `2.44 MiB`. |
| Deterministic per-item seeding | **PASS** | Two independent `DatasetGenerator` runs with `seed=42` produced identical seeds and bitwise-matching waveforms across all `18` outputs. |
| Output structure & generated `manifest.jsonl` | **PASS** | Recorded `original_id`, `output_id`, `original_path`, `output_path`, `transcript`, `transcript_valid`, `augmentations`, `parameters`, `seed`, `sample_rate`, `num_channels`, `duration`, `resources`, `speakers`, and `status`. |
| Resume functionality | **PASS** | Deleted 3 output WAVs and truncated 3 manifest lines; re-running with `resume=True` skipped `15` completed items, regenerated the missing `3`, and matched uninterrupted outputs. |
| Invalid or missing audio files | **PASS** | Missing files and corrupt WAV headers were isolated with `status="failed"` and error messages in `manifest.jsonl` when `fail_fast=False`. |
| Original input preservation | **PASS** | SHA-256 digests of all input WAV and `.txt` files were identical before and after generation. |
| **Exact percentage of dataset augmentation** | **NOT SUPPORTED** | `DatasetGenerator.__init__` accepts `(pipeline, output_dir, seed, target_sr, mono, num_copies, output_format, subtype, resume, fail_fast, on_progress)`. It does **not** support selecting an exact percentage/fraction of items (e.g., augmenting exactly 30% of rows). Probabilities `p` apply only independently per item/transform (binomial/Bernoulli sampling, not exact quota). |

---

## 6. Optional Integration Results

| Integration | Status | Details |
|---|---|---|
| PyTorch (`TorchAudioTransform`, `AugmentedAudioDataset`, `DataLoader`) | **PASS** | Verified tensor shape/dtype preservation, deterministic per-index loading, and `DataLoader(..., batch_size=2)` batching on `torch==2.13.0`. |
| Hugging Face Datasets (`HFAudioAugmenter`, `augment_hf_dataset`) | **PASS** | Verified `dataset.map(..., batched=True, with_indices=True)` and single-example augmentation on `datasets==5.0.0`. |
| Resource registration & caching (`ResourceManager`) | **PASS** | Verified `register()`, `unregister()`, persistence, `get_files()`, `cache_info()`, and `clear_cache()`. |
| Resource downloads & archive extraction | **PASS** | Verified against a local HTTP server: `.tar.gz` download, SHA-256 verification, `ChecksumMismatchError` on mismatch, zip-slip traversal rejection (`ResourceDownloadError`), and HTTP `Range` (`206 Partial Content`) resume from a partial `.part` file (`10000` bytes). *(External OpenSLR/ESC-50 live downloads were not triggered to avoid multi-GB network transfers.)* |

---

## 7. Performance Measurements

Tested on a synthetic batch of **30 WAV files** (`2.0 s` each, `16 kHz` mono) with `num_copies=2` (**60 augmented clips**, `120.0 s` total audio, `1,920,000` output samples) using `Compose([AddNoise(pink), Volume, LowPassFilter, Reverb])`:

- **Total Wall Time:** `2.257 s`
- **Throughput:** `850,729` audio samples/sec (`53.17 s` of audio processed per second; **RTF = `0.0188x`**)
- **Output Directory Size:** `3.72 MiB`
- **Peak Python Traced Memory (`tracemalloc`):** `2.44 MiB`

**Observed Bottlenecks / Scaling Notes:**
- `DatasetGenerator` currently runs single-process sequentially. For very large Amharic corpora (tens of thousands of utterances) with heavier transforms like `PitchShift` or `TimeStretch` (STFT phase vocoder), single-process CPU execution will scale linearly and could become slow without external sharding/multiprocessing.
- `SpeedPerturbation` uses `resample_poly(..., up=round(1000 / factor), down=1000)` which is fast, while `PhaseVocoder` (`TimeStretch`, `PitchShift`) runs a per-frame Python loop over STFT frames and will be noticeably slower than noise/volume/filtering.

---

## 8. Bugs and Reproducible Failure Cases

### Bug 1: `TimeStretch` and `PitchShift` crash on ultra-short audio (`num_samples < 16`)
- **Severity:** Low–Medium (affects edge-case corrupt/clipped segments `< 1 ms` at `16 kHz`; inside `DatasetGenerator` with `fail_fast=False`, affected clips are marked `failed` rather than crashing the run, unless `fail_fast=True` or called directly).
- **Exact Errors:**
  - `num_samples == 10`: `ValueError: noverlap must be less than nperseg.`
  - `num_samples == 15`: `ValueError: operands could not be broadcast together with shapes (14,) (16,)`
- **Reproduction Steps:**
  ```python
  import numpy as np, noise
  a10 = noise.Audio(np.zeros(10, dtype=np.float32), 16000)
  noise.TimeStretch(rate=0.85)(a10)   # raises ValueError
  noise.PitchShift(semitones=2.0)(a10) # raises ValueError
  ```
- **Relevant File & Function:** `src/noise/augmentations/time_stretch.py` -> `phase_vocoder_stretch` (lines 36–50).
- **Likely Cause:** `eff_n_fft = min(n_fft, max(16, ...))` forces `eff_n_fft >= 16` and `eff_hop >= 4`, resulting in `noverlap = eff_n_fft - eff_hop = 12`. When `num_samples < 16`, `scipy.signal.stft` clamps `nperseg` down to `num_samples` while `noverlap` remains `12` (`>= nperseg`), or produces incompatible boundary window/frame lengths in `stft`/`istft`.
- **Suggested Fix (Not Implemented):** When `num_samples < 16` (or `num_samples < eff_n_fft` where `n_frames < 2`), bypass `stft`/`istft` and return the linear-interpolation fallback (`np.interp`) already present at lines 53–57.

### Bug 2: Pipeline serialization (`to_dict` / `from_dict` / `to_json`) fails for in-memory speech mixing and silently drops in-memory RIR arrays
- **Severity:** Medium (breaks `Compose.to_json()` / `Compose.from_json()` reproducibility if you configure pipelines with in-memory `Audio` objects instead of file paths or registered `resource` names).
- **Exact Errors:**
  - `MultiSpeakerMix`: `TypeError: MultiSpeakerMix.__init__() missing 1 required positional argument: 'speakers'`
  - `BackgroundSpeech([audio_obj])`: `ValueError: BackgroundSpeech requires either speech_sources or resource.`
  - `AddBackgroundBabble([audio_obj])`: `ValueError: AddBackgroundBabble requires either speech_sources or resource.`
  - `Reverb(rir=np_array)`: `from_dict()` succeeds silently with `_static_rir=None`, switching from the provided RIR array to synthetic RIR generation.
- **Reproduction Steps:**
  ```python
  import numpy as np, noise
  spk = noise.Audio(np.ones(1600, dtype=np.float32) * 0.1, 16000, transcript="hi")
  noise.BaseAugmentation.from_dict(noise.MultiSpeakerMix([spk]).to_dict())
  noise.BaseAugmentation.from_dict(noise.BackgroundSpeech([spk]).to_dict())
  ```
- **Relevant Files & Functions:**
  - `src/noise/augmentations/speech.py` -> `BackgroundSpeech.get_params`, `AddBackgroundBabble.get_params`, `MultiSpeakerMix.get_params`
  - `src/noise/augmentations/reverb.py` -> `Reverb.get_params`
  - `src/noise/core/base.py` -> `BaseAugmentation.from_dict`
- **Likely Cause:** `get_params()` omits non-JSON-native in-memory objects (`Audio` instances or `np.ndarray`), so `from_dict()` lacks required constructor arguments (`speakers`, `speech_sources`) or silently defaults `rir=None`.
- **Suggested Fix (Not Implemented):** Either raise an explicit `TypeError`/`ValueError` during `to_dict()` when unserializable in-memory waveforms are bound (recommended, unless base64/file references are stored), or document/persist inline serializable payloads cleanly.

---

## 9. Missing or Unsupported Functionality

- **Exact dataset percentage selection:** `DatasetGenerator` cannot augment an exact percentage (e.g., 25%) of a dataset; it processes every yielded item `num_copies` times, with per-transform probability `p` applied stochastically.
- **Multi-process worker pool in `DatasetGenerator`:** Single-process only.
- **CLI entrypoint:** No `noise` CLI command is exposed yet; usage is Python API only.
- **Pinned SHA-256 checksums for built-in external corpora:** `BUILTIN_RESOURCES` (`musan`, `rir`, `esc50`, `librispeech_dev_clean`) currently leave `sha256={}` empty, so upstream archives are not checksum-verified unless hashes are supplied.
- **Video / general compressed-container audio extraction:** `load_audio` uses `soundfile` (`libsndfile`); extracting audio from `.mp4`/`.mkv` video files is not supported.

---

## 10. Overall Readiness Assessment for Amharic Speech Datasets

**Verdict: READY FOR PILOT / CONTROLLED PRODUCTION USE (with two documented caveats)**

For preparing Amharic ASR datasets from WAV/FLAC/OGG recordings or JSONL/CSV manifests:
- **Strong & Reliable:** Core audio I/O, exact-SNR noise mixing (`white`/`pink`/`brown`/`gaussian` + recorded environmental noise directories), filtering, `TelephoneBand`, `Reverb`, `SpeedPerturbation`, transcript-safe `BackgroundSpeech`/`AddBackgroundBabble`, deterministic `DatasetGenerator` streaming, `.txt` sidecar & JSONL/CSV manifest handling, and crash-safe `ResumeTracker` all passed end-to-end verification with zero memory bloat (`2.44 MiB` peak Python heap for 60 clips) and fast throughput (`~850k samples/s`, `RTF=0.0188x`).
- **Pre-flight Recommendations Before Running on Large Amharic Corpora:**
  1. Filter out or expect `status="failed"` on sub-millisecond (`< 16` sample) audio clips if using `TimeStretch` or `PitchShift`, and keep `fail_fast=False` on `DatasetGenerator`.
  2. When serializing pipelines to JSON (`Compose.to_json`), use directory paths (`speech_sources="..."`, `rir_paths="..."`) or registered `resource="..."` names rather than in-memory `Audio`/`ndarray` objects.
  3. If you need an exact augmentation ratio (e.g., augment exactly 50% of your Amharic utterances while keeping 50% clean), split your input manifest beforehand or set `num_copies` alongside clean copies, rather than relying on `Compose(..., p=0.5)` which yields an approximate ~50% split.

---

## 11. Post-Audit Bug Fix & Verification Addendum (`d4ed0c6`)

**Fix Commit:** `d4ed0c6` on `main` (local only; not pushed to `origin/main`)  
**Date:** 2026-12-24

### 11.1 Root Cause of Each Bug

1. **Bug 1 — `TimeStretch` and `PitchShift` crash on ultra-short waveforms (`< 16` samples):**
   - In `src/noise/augmentations/time_stretch.py` (`phase_vocoder_stretch`), `eff_n_fft` was clamped to at least `16` and `eff_hop` to `>= 4`, yielding `noverlap = 12`. When `num_samples < 16`, `scipy.signal.stft` clamped `nperseg` down to `num_samples` while keeping `noverlap=12`, raising `ValueError: noverlap must be less than nperseg.` (e.g. at `10` samples) or causing an `stft`/`istft` window shape mismatch `ValueError: operands could not be broadcast together with shapes (14,) (16,)` (at `15` samples). Additionally, calling `phase_vocoder_stretch` directly with an empty array was not explicitly guarded before STFT computation.
2. **Bug 2 — Pipeline serialization loses or fails on in-memory configuration data:**
   - `Reverb.get_params()` (`src/noise/augmentations/reverb.py`) omitted `self._static_rir`, silently dropping in-memory RIR arrays during `to_dict()`/`from_dict()`/`to_json()` and reverting to synthetic RIRs on reconstruction.
   - `BackgroundSpeech.get_params()`, `AddBackgroundBabble.get_params()`, and `MultiSpeakerMix.get_params()` (`src/noise/augmentations/speech.py`) omitted in-memory `Audio` / `(ndarray, sr)` objects, causing `from_dict()` / `from_json()` to raise `ValueError` or `TypeError`.

### 11.2 Exact Implementation Changes

1. **`src/noise/augmentations/time_stretch.py`:**
   - Added `_linear_stretch_channel` and routed `phase_vocoder_stretch` through `validate_waveform` to explicitly reject empty/invalid waveforms with `AudioValidationError`.
   - Added an early return for `num_samples < 16` that performs safe linear interpolation (or constant repeat for `num_samples == 1`) without calling `stft`/`istft`, preserving channel count, dimensionality, dtype, and finiteness while leaving `>= 16`-sample phase-vocoder behavior unchanged.
2. **`src/noise/core/serialization.py` (new internal helper module):**
   - Implemented `serialize_ndarray` / `deserialize_ndarray` (base64-encoded little-endian `float32`/`float64` with shape/dtype/byte-length/NaN validation and backward compatibility for plain float lists).
   - Implemented `serialize_audio` / `deserialize_audio` and `serialize_speech_sources` / `deserialize_speech_sources` with strict type/JSON validation and an explicit `MAX_INLINE_SERIALIZATION_BYTES = 8 MiB` (`8 * 1024 * 1024` bytes) cumulative payload limit per serialized transform. Unsupported or oversized objects raise explicit `TypeError` or `ValueError` instead of being silently dropped.
3. **`src/noise/augmentations/reverb.py`:**
   - Updated `Reverb.get_params()` to serialize `self._static_rir` via `serialize_ndarray` when present, and added `Reverb.from_dict()` using `deserialize_ndarray`.
4. **`src/noise/augmentations/speech.py`:**
   - Updated `BackgroundSpeech`, `AddBackgroundBabble`, and `MultiSpeakerMix` `get_params()` and added `from_dict()` classmethods using `serialize_speech_sources`/`deserialize_speech_sources` and `serialize_audio`/`deserialize_audio` with cumulative `MAX_INLINE_SERIALIZATION_BYTES` enforcement.

### 11.3 Files Modified / Created in `d4ed0c6`

- Modified: `src/noise/augmentations/time_stretch.py`
- Created: `src/noise/core/serialization.py`
- Modified: `src/noise/augmentations/reverb.py`
- Modified: `src/noise/augmentations/speech.py`
- Created: `tests/test_regressions.py`

### 11.4 New Regression Tests (`tests/test_regressions.py`)

Added **15 regression tests** (bringing the full suite from 31 to **46 tests**):
- `test_phase_vocoder_rejects_empty_input`: verifies `AudioValidationError` on 0-sample 1D/2D inputs for `phase_vocoder_stretch`, `TimeStretch`, and `PitchShift`.
- `test_time_stretch_and_pitch_shift_short_waveforms` (`[1, 10, 15, 16, 320]` samples × `[1, 2]` channels = 10 parametrized cases): verifies finite output, preserved channel count, `ndim`, sample rate, and expected lengths.
- `test_time_stretch_and_pitch_shift_normal_length_preserved`: verifies 2.0 s `TimeStretch` duration scaling and `PitchShift(+2 st)` frequency shift accuracy on a 440 Hz tone.
- `test_reverb_serialization_file_resource_and_in_memory`: verifies file-path, registered-resource, in-memory `ndarray` (dict + JSON), and backward-compatible raw-list RIR round-trips.
- `test_speech_mixing_serialization_file_resource_and_in_memory`: verifies `BackgroundSpeech`, `AddBackgroundBabble`, and `MultiSpeakerMix` round-trips across file paths, resources, and in-memory `Audio`/`(ndarray, sr)` objects.
- `test_serialization_rejects_oversized_invalid_and_unsupported_objects`: verifies explicit `ValueError`/`TypeError` on `> 8 MiB` inline arrays, unserializable `Audio.metadata`, unsupported `speech_sources` items, malformed base64/byte-length dicts, and missing `speakers`.

### 11.5 Before-and-After Reproduction Results

| Reproduction Case | Before (`8afa921`) | After (`d4ed0c6`) |
|---|---|---|
| `TimeStretch(0.85)` on 10 samples | **FAIL:** `ValueError: noverlap must be less than nperseg.` | **PASS:** `12` samples, finite |
| `PitchShift(2.0)` on 10 samples | **FAIL:** `ValueError: noverlap must be less than nperseg.` | **PASS:** `10` samples, finite |
| `TimeStretch(0.85)` on 15 samples | **FAIL:** `ValueError: operands could not be broadcast together with shapes (14,) (16,)` | **PASS:** `18` samples, finite |
| `PitchShift(2.0)` on 15 samples | **FAIL:** `ValueError: operands could not be broadcast together with shapes (14,) (16,)` | **PASS:** `15` samples, finite |
| `MultiSpeakerMix([spk]).to_dict()` -> `from_dict()` | **FAIL:** `TypeError: missing 1 required positional argument: 'speakers'` | **PASS:** exact round-trip |
| `BackgroundSpeech([spk]).to_dict()` -> `from_dict()` | **FAIL:** `ValueError: requires either speech_sources or resource.` | **PASS:** exact round-trip |
| `AddBackgroundBabble([spk]).to_dict()` -> `from_dict()` | **FAIL:** `ValueError: requires either speech_sources or resource.` | **PASS:** exact round-trip |
| `Reverb(rir=arr).to_dict()` -> `from_dict()` | **FAIL (silent):** `_static_rir` dropped (`None`) | **PASS:** `_static_rir` preserved identically |

### 11.6 Full Test and Quality-Check Results (After Final Edit)

| Check | Command | Exit Code | Result |
|---|---|---:|---|
| Test suite (31 existing + 15 regression) | `pytest -v` | `0` | **PASS** — `46 passed` in `7.33s` |
| Linter | `ruff check src tests` | `0` | **PASS** — `All checks passed!` |
| Type checker | `mypy src/noise` | `0` | **PASS** — `Success: no issues found in 40 source files` |
| Package build | `python -m build` | `0` | **PASS** — `noise_audio-0.1.0.tar.gz` and `noise_audio-0.1.0-py3-none-any.whl` built (including `noise/core/serialization.py`) |
| Package check | `twine check dist/*` | `0` | **PASS** — both `.whl` and `.tar.gz` passed |
| Edge-case verification script | `probe_edges.py` | `0` | **PASS** — all checks passed |

### 11.7 Remaining Limitations

- Inline JSON serialization is intentionally capped at `8 MiB` (`MAX_INLINE_SERIALIZATION_BYTES`) per transform; larger speech/noise/RIR sets must still use file paths or `noise.resources.register(...)`.
- Ultra-short (`< 16` samples) time-stretching/pitch-shifting uses linear-interpolation fallback because STFT phase vocoding requires at least a 16-sample window; this guarantees crash-free, finite output rather than spectral time-scaling at sub-millisecond lengths.
- `DatasetGenerator` remains single-process streaming without exact dataset subset-percentage selection (unchanged per task scope).

### 11.8 Final Readiness Assessment

**Verdict: READY FOR PRODUCTION PILOT ON AMHARIC SPEECH DATASETS**

Both confirmed bugs from the v0.1.0 audit are resolved with regression coverage (`46/46` tests passing, `ruff` and `mypy` clean, `build` and `twine check` passing), and no unrelated behavior or public APIs were altered.
