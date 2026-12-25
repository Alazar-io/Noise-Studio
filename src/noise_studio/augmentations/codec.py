"""Microphone, recording degradation, quantization, clipping, and codec simulation."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.augmentations.volume import db_to_linear
from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import sample_int, sample_uniform
from noise_studio.utils.audio_io import load_audio, resample_audio, save_audio
from noise_studio.utils.validation import validate_range

# Approximate EQ response curves (frequency Hz -> gain dB).
# These are simplified frequency-shaping approximations, not physical transducer models.
MICROPHONE_PROFILES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "smartphone": (
        (20.0, 100.0, 300.0, 1000.0, 3500.0, 6000.0, 8000.0),
        (-18.0, -8.0, -1.0, 0.0, 3.0, -2.0, -10.0),
    ),
    "laptop": (
        (20.0, 120.0, 400.0, 1500.0, 4000.0, 7000.0, 8000.0),
        (-22.0, -10.0, 0.0, 2.0, 1.0, -6.0, -14.0),
    ),
    "headset": (
        (20.0, 80.0, 250.0, 1000.0, 4000.0, 7500.0, 8000.0),
        (-12.0, -3.0, 0.5, 0.0, 2.5, -1.0, -5.0),
    ),
    "distant": (
        (20.0, 150.0, 500.0, 2000.0, 4500.0, 7000.0, 8000.0),
        (-15.0, -6.0, 0.0, -2.0, -6.0, -12.0, -18.0),
    ),
    "telephone": (
        (20.0, 250.0, 300.0, 1500.0, 3400.0, 3800.0, 8000.0),
        (-40.0, -20.0, 0.0, 0.0, 0.0, -25.0, -45.0),
    ),
}


class MicrophoneProfile(BaseAugmentation):
    """Apply an approximate microphone frequency-response EQ curve.

    Note:
        This models spectral frequency coloration using FFT magnitude shaping.
        It does not simulate nonlinear capsule physics or room acoustics.
    """

    def __init__(
        self,
        profile: str | None = "smartphone",
        *,
        freqs_hz: Sequence[float] | None = None,
        gains_db: Sequence[float] | None = None,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if freqs_hz is not None or gains_db is not None:
            if freqs_hz is None or gains_db is None or len(freqs_hz) != len(gains_db):
                raise ValueError("Custom freqs_hz and gains_db must both be provided with equal length.")
            if len(freqs_hz) < 2:
                raise ValueError("Custom microphone curve requires at least 2 points.")
            self.profile: str | None = None
            self.freqs_hz: list[float] = [float(f) for f in freqs_hz]
            self.gains_db: list[float] = [float(g) for g in gains_db]
        else:
            key = (profile or "smartphone").lower()
            if key not in MICROPHONE_PROFILES:
                raise ValueError(
                    f"Unknown microphone profile {profile!r}. Choose from {sorted(MICROPHONE_PROFILES)}."
                )
            f_curve, g_curve = MICROPHONE_PROFILES[key]
            self.profile = key
            self.freqs_hz = list(f_curve)
            self.gains_db = list(g_curve)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        num_samples = audio.num_samples
        if num_samples < 4:
            return audio.clone()

        fft_freqs = np.fft.rfftfreq(num_samples, d=1.0 / audio.sample_rate)
        gain_db_curve = np.interp(fft_freqs, self.freqs_hz, self.gains_db)
        linear_curve = np.power(10.0, gain_db_curve / 20.0)

        spec = np.fft.rfft(audio.samples.astype(np.float64), axis=-1)
        shaped = np.fft.irfft(spec * linear_curve, n=num_samples, axis=-1)

        result = audio.clone(samples=shaped.astype(audio.samples.dtype))
        if record_history:
            result.record_augmentation(
                self.name,
                {"profile": self.profile or "custom"},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["profile"] = self.profile
        if self.profile is None:
            params["freqs_hz"] = list(self.freqs_hz)
            params["gains_db"] = list(self.gains_db)
        return params


class Clipping(BaseAugmentation):
    """Simulate analog/digital waveform clipping (hard or soft tanh saturation)."""

    def __init__(
        self,
        mode: str = "hard",
        *,
        threshold: float | tuple[float, float] = (0.4, 0.85),
        drive_db: float | tuple[float, float] = 0.0,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if mode not in ("hard", "soft"):
            raise ValueError(f"Clipping mode must be 'hard' or 'soft', got {mode!r}.")
        self.mode = mode
        self.threshold = validate_range(threshold, "threshold", min_val=0.01, max_val=1.0)
        self.drive_db = validate_range(drive_db, "drive_db", min_val=-24.0, max_val=48.0)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        thresh = sample_uniform(rng, self.threshold)
        drive = sample_uniform(rng, self.drive_db)
        driven = audio.samples.astype(np.float64) * db_to_linear(drive)

        if self.mode == "hard":
            clipped = np.clip(driven, -thresh, thresh)
        else:
            clipped = thresh * np.tanh(driven / thresh)

        result = audio.clone(samples=clipped.astype(audio.samples.dtype))
        if record_history:
            result.record_augmentation(
                self.name,
                {"mode": self.mode, "threshold": round(thresh, 4), "drive_db": round(drive, 4)},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["mode"] = self.mode
        params["threshold"] = list(self.threshold)
        params["drive_db"] = list(self.drive_db)
        return params


class Quantization(BaseAugmentation):
    """Simulate bit-depth reduction via uniform PCM quantization with optional TPDF dither."""

    def __init__(
        self,
        bits: int | tuple[int, int] = (8, 12),
        *,
        dither: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        low, high = validate_range(bits, "bits", min_val=2, max_val=24)
        self.bits = (int(low), int(high))
        self.dither = bool(dither)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        n_bits = sample_int(rng, self.bits)
        levels = float(2 ** (n_bits - 1))
        step = 1.0 / levels
        arr = np.clip(audio.samples.astype(np.float64), -1.0, 1.0)
        if self.dither:
            # Triangular PDF dither with peak-to-peak 2 LSB
            d1 = rng.uniform(-0.5 * step, 0.5 * step, size=arr.shape)
            d2 = rng.uniform(-0.5 * step, 0.5 * step, size=arr.shape)
            arr = arr + d1 + d2
        quantized = np.round(arr * levels) / levels
        quantized = np.clip(quantized, -1.0, 1.0 - step)

        result = audio.clone(samples=quantized.astype(audio.samples.dtype))
        if record_history:
            result.record_augmentation(
                self.name,
                {"bits": n_bits, "dither": self.dither},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["bits"] = list(self.bits)
        params["dither"] = self.dither
        return params


class BitDepthReduction(Quantization):
    """Alias for :class:`Quantization`."""


class SampleRateDegradation(BaseAugmentation):
    """Simulate recording at a lower sample rate via downsampling and optional restoration."""

    def __init__(
        self,
        target_sr: int | tuple[int, int] = (6000, 12000),
        *,
        restore_sr: bool = True,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        low, high = validate_range(target_sr, "target_sr", min_val=1000, max_val=96000)
        self.target_sr = (int(low), int(high))
        self.restore_sr = bool(restore_sr)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        orig_sr = audio.sample_rate
        orig_len = audio.num_samples
        degraded_sr = sample_int(rng, self.target_sr)
        if degraded_sr >= orig_sr:
            result = audio.clone()
            if record_history:
                result.record_augmentation(
                    self.name,
                    {"degraded_sr": degraded_sr, "skipped_above_orig_sr": True},
                    seed=self.seed,
                )
            return result

        down = resample_audio(audio.samples, orig_sr, degraded_sr)
        if self.restore_sr:
            out = resample_audio(down, degraded_sr, orig_sr)
            if out.shape[-1] > orig_len:
                out = out[..., :orig_len]
            elif out.shape[-1] < orig_len:
                pad_width = [(0, 0)] * (out.ndim - 1) + [(0, orig_len - out.shape[-1])]
                out = np.pad(out, pad_width, mode="constant")
            out_sr = orig_sr
        else:
            out = down
            out_sr = degraded_sr

        result = audio.clone(samples=out, sample_rate=out_sr)
        if record_history:
            result.record_augmentation(
                self.name,
                {"degraded_sr": degraded_sr, "restore_sr": self.restore_sr},
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["target_sr"] = list(self.target_sr)
        params["restore_sr"] = self.restore_sr
        return params


def _mulaw_encode_decode(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """ITU-T G.711 mu-law companding + 8-bit quantization round-trip."""
    clipped = np.clip(x.astype(np.float64), -1.0, 1.0)
    encoded = np.sign(clipped) * np.log1p(mu * np.abs(clipped)) / np.log1p(mu)
    quantized = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0
    decoded = np.sign(quantized) * (1.0 / mu) * (np.power(1.0 + mu, np.abs(quantized)) - 1.0)
    return np.asarray(decoded, dtype=x.dtype)


def _alaw_encode_decode(x: np.ndarray, a: float = 87.6) -> np.ndarray:
    """ITU-T G.711 A-law companding + 8-bit quantization round-trip."""
    clipped = np.clip(x.astype(np.float64), -1.0, 1.0)
    abs_x = np.abs(clipped)
    inv_ln_a = 1.0 / (1.0 + np.log(a))
    threshold = 1.0 / a

    encoded = np.where(
        abs_x < threshold,
        (a * abs_x) * inv_ln_a,
        (1.0 + np.log(np.maximum(a * abs_x, 1e-12))) * inv_ln_a,
    )
    encoded = np.sign(clipped) * encoded
    quantized = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0

    abs_q = np.abs(quantized)
    decoded_mag = np.where(
        abs_q < inv_ln_a,
        abs_q * (1.0 + np.log(a)) / a,
        np.exp(abs_q * (1.0 + np.log(a)) - 1.0) / a,
    )
    decoded = np.sign(quantized) * decoded_mag
    return np.asarray(decoded, dtype=x.dtype)


class CodecSimulation(BaseAugmentation):
    """Simulate telephony/lossy audio codec compression.

    Supports built-in pure-NumPy ITU-T G.711 ``"mulaw"`` and ``"alaw"``
    companding, as well as optional ``ffmpeg`` round-trip encoding for
    ``"mp3"``, ``"opus"``, and ``"aac"`` when ``ffmpeg`` is available on PATH.
    """

    _BUILTIN_CODECS = ("mulaw", "alaw")
    _FFMPEG_CODECS = {
        "mp3": (".mp3", "libmp3lame"),
        "opus": (".ogg", "libopus"),
        "aac": (".m4a", "aac"),
    }

    def __init__(
        self,
        codec: str = "mulaw",
        *,
        bitrate: str = "16k",
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        key = codec.lower()
        if key not in self._BUILTIN_CODECS and key not in self._FFMPEG_CODECS:
            valid = list(self._BUILTIN_CODECS) + sorted(self._FFMPEG_CODECS)
            raise ValueError(f"Unsupported codec {codec!r}. Choose from {valid}.")
        self.codec = key
        self.bitrate = bitrate

    def _ffmpeg_roundtrip(self, audio: Audio) -> np.ndarray:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                f"Codec {self.codec!r} requires 'ffmpeg' on PATH, which was not found."
            )
        ext, encoder = self._FFMPEG_CODECS[self.codec]
        orig_len = audio.num_samples

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_wav = tmp_path / "input.wav"
            encoded_file = tmp_path / f"encoded{ext}"
            out_wav = tmp_path / "output.wav"

            save_audio(in_wav, audio.samples, audio.sample_rate)
            enc_cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(in_wav),
                "-c:a",
                encoder,
                "-b:a",
                self.bitrate,
                str(encoded_file),
            ]
            subprocess.run(enc_cmd, check=True, capture_output=True)

            dec_cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(encoded_file),
                "-ar",
                str(audio.sample_rate),
                "-ac",
                str(audio.num_channels),
                str(out_wav),
            ]
            subprocess.run(dec_cmd, check=True, capture_output=True)
            decoded, _ = load_audio(out_wav, mono=(audio.samples.ndim == 1))

        if decoded.shape[-1] > orig_len:
            decoded = decoded[..., :orig_len]
        elif decoded.shape[-1] < orig_len:
            pad_width = [(0, 0)] * (decoded.ndim - 1) + [(0, orig_len - decoded.shape[-1])]
            decoded = np.pad(decoded, pad_width, mode="constant")
        return decoded.astype(audio.samples.dtype, copy=False)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        if self.codec == "mulaw":
            out = _mulaw_encode_decode(audio.samples)
        elif self.codec == "alaw":
            out = _alaw_encode_decode(audio.samples)
        else:
            out = self._ffmpeg_roundtrip(audio)

        result = audio.clone(samples=out)
        if record_history:
            params: dict[str, Any] = {"codec": self.codec}
            if self.codec in self._FFMPEG_CODECS:
                params["bitrate"] = self.bitrate
            result.record_augmentation(self.name, params, seed=self.seed)
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["codec"] = self.codec
        params["bitrate"] = self.bitrate
        return params
