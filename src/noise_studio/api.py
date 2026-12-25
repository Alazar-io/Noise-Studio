"""High-level functional API covering all six NOISE augmentation categories."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from noise_studio.augmentations.codec import (
    Clipping,
    CodecSimulation,
    MicrophoneProfile,
    Quantization,
    SampleRateDegradation,
)
from noise_studio.augmentations.filtering import (
    BandPassFilter,
    HighPassFilter,
    LowPassFilter,
    TelephoneBand,
)
from noise_studio.augmentations.mixing import MixSources, mix_audio_sources
from noise_studio.augmentations.noise import (
    _SYNTHETIC_NOISE_TYPES,
    AddNoise,
    generate_brown_noise,
    generate_gaussian_noise,
    generate_pink_noise,
    generate_white_noise,
)
from noise_studio.augmentations.reverb import Echo, Reverb
from noise_studio.augmentations.speech import generate_babble
from noise_studio.core.audio import Audio
from noise_studio.core.pipeline import Compose
from noise_studio.core.random import make_rng
from noise_studio.resources.categories import ResourceSelection
from noise_studio.resources.manager import resources as default_resources

_SUPPORTED_SYNTHETIC = set(_SYNTHETIC_NOISE_TYPES)


def _coerce_target_audio(audio: Audio | np.ndarray | str | Path, sample_rate: int = 16000) -> Audio:
    if isinstance(audio, Audio):
        return audio
    if isinstance(audio, (str, Path)):
        return Audio.load(audio)
    return Audio(samples=audio, sample_rate=sample_rate)


def load(
    source: str | Path | ResourceSelection,
    *,
    seed: int | None = None,
    sample_rate: int | None = None,
    mono: bool = False,
    repo_id: str | None = None,
    revision: str | None = None,
) -> Audio:
    """Load an audio resource on demand (from Hub, registered resource, or local file).

    Examples:
        >>> rain = noise_studio.load("environmental.rain")
        >>> dog = noise_studio.load("environmental.animals.dog")
        >>> track = noise_studio.load("music.classical", seed=42)
        >>> spk = noise_studio.load("speech.librivox", sample_rate=16000)
    """
    return default_resources.load(
        source,
        seed=seed,
        sample_rate=sample_rate,
        mono=mono,
        repo_id=repo_id,
        revision=revision,
    )


def generate(
    kind: str = "white",
    *,
    duration: float = 10.0,
    sample_rate: int = 16000,
    num_channels: int = 1,
    seed: int | None = None,
    rms_level: float | None = None,
    amplitude: float | None = None,
    speakers: int = 3,
    **kwargs: Any,
) -> Audio:
    """Generate local synthetic noise or multi-speaker babble as an :class:`Audio` object.

    Supports ``"white"``, ``"pink"``, ``"brown"``, ``"gaussian"`` (optionally prefixed
    with ``"synthetic."`` or ``"noise."``), and ``"babble"`` (multi-speaker babble).
    """
    normalized = kind.strip().lower()
    for prefix in ("synthetic.", "noise."):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]

    if normalized == "babble":
        return generate_babble(
            speakers=speakers,
            duration=duration,
            sample_rate=sample_rate,
            num_channels=num_channels,
            rms_level=0.1 if rms_level is None else rms_level,
            seed=seed,
            **kwargs,
        )

    if normalized not in _SUPPORTED_SYNTHETIC:
        raise ValueError(
            f"Unsupported synthetic noise kind {kind!r}. "
            f"Choose from {sorted(_SUPPORTED_SYNTHETIC | {'babble'})}."
        )
    if duration <= 0:
        raise ValueError(f"duration must be > 0, got {duration}.")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}.")
    if num_channels < 1:
        raise ValueError(f"num_channels must be >= 1, got {num_channels}.")
    if rms_level is not None and amplitude is not None:
        raise ValueError("Specify either rms_level or amplitude, not both.")
    if rms_level is not None and (not math.isfinite(rms_level) or rms_level <= 0):
        raise ValueError(f"rms_level must be finite and > 0, got {rms_level}.")
    if amplitude is not None and (not math.isfinite(amplitude) or amplitude <= 0):
        raise ValueError(f"amplitude must be finite and > 0, got {amplitude}.")

    num_samples = max(1, int(round(duration * sample_rate)))
    rng = make_rng(seed)

    if normalized == "white":
        samples = generate_white_noise(num_samples, num_channels=num_channels, rng=rng)
    elif normalized == "pink":
        samples = generate_pink_noise(num_samples, num_channels=num_channels, rng=rng)
    elif normalized == "brown":
        samples = generate_brown_noise(num_samples, num_channels=num_channels, rng=rng)
    else:
        samples = generate_gaussian_noise(num_samples, num_channels=num_channels, rng=rng)

    arr = samples.astype(np.float64)
    if rms_level is not None:
        cur_rms = float(np.sqrt(np.mean(np.square(arr))))
        if cur_rms > 1e-12:
            arr = arr * (float(rms_level) / cur_rms)
    elif amplitude is not None:
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-12:
            arr = arr * (float(amplitude) / peak)

    return Audio(
        samples=arr.astype(np.float32),
        sample_rate=sample_rate,
        metadata={
            "source": f"synthetic:{normalized}",
            "seed": seed,
            "rms_level": rms_level,
            "amplitude": amplitude,
        },
    )


def apply(
    effect: str,
    audio: Audio | np.ndarray | str | Path,
    *,
    impulse_response: Audio | np.ndarray | str | Path | None = None,
    seed: int | None = None,
    sample_rate: int = 16000,
    **kwargs: Any,
) -> Audio:
    """Apply a local Room Acoustics or Telephone/Channel Effect by name.

    Supported Room Acoustics:
    - ``"room.reverb"`` / ``"reverb"``
    - ``"room.echo"`` / ``"echo"``
    - ``"room.rir"`` / ``"rir"`` (requires ``impulse_response`` or ``rir_paths``/``rir``)

    Supported Telephone & Channel Effects:
    - ``"channel.telephone"`` / ``"telephone"``
    - ``"channel.low_quality"`` / ``"low_quality"``
    - ``"channel.clipping"`` / ``"clipping"``
    - ``"channel.resampling"`` / ``"resampling"``
    - ``"channel.quantization"`` / ``"quantization"``
    - ``"channel.bandpass"`` / ``"bandpass"``
    - ``"channel.lowpass"`` / ``"lowpass"``
    - ``"channel.highpass"`` / ``"highpass"``
    - ``"channel.microphone"`` / ``"microphone"``
    - ``"channel.codec"`` / ``"codec"``
    - ``"channel.mono"`` / ``"mono"``
    - ``"channel.stereo"`` / ``"stereo"``
    """
    audio_obj = _coerce_target_audio(audio, sample_rate=sample_rate)
    key = effect.strip().lower()

    if key in ("room.reverb", "reverb"):
        tx: Any = Reverb(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("room.echo", "echo"):
        tx = Echo(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("room.rir", "rir"):
        if impulse_response is not None:
            if isinstance(impulse_response, (str, Path)):
                tx = Reverb(rir_paths=impulse_response, seed=seed, **kwargs)
            elif isinstance(impulse_response, Audio):
                rir_sr = impulse_response.sample_rate
                tx = Reverb(
                    rir=impulse_response.samples, rir_sample_rate=rir_sr, seed=seed, **kwargs
                )
            else:
                tx = Reverb(rir=np.asarray(impulse_response, dtype=np.float32), seed=seed, **kwargs)
        else:
            tx = Reverb(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.telephone", "telephone"):
        tx = TelephoneBand(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.low_quality", "low_quality"):
        pipeline = Compose(
            [
                TelephoneBand(resample_8k=True),
                Quantization(bits=kwargs.pop("bits", 8)),
                MicrophoneProfile(profile=kwargs.pop("profile", "smartphone")),
            ],
            seed=seed,
        )
        return cast(Audio, pipeline(audio_obj))

    if key in ("channel.clipping", "clipping"):
        tx = Clipping(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.resampling", "resampling"):
        tx = SampleRateDegradation(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.quantization", "quantization"):
        tx = Quantization(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.bandpass", "bandpass"):
        tx = BandPassFilter(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.lowpass", "lowpass"):
        tx = LowPassFilter(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.highpass", "highpass"):
        tx = HighPassFilter(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.microphone", "microphone"):
        tx = MicrophoneProfile(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.codec", "codec"):
        tx = CodecSimulation(seed=seed, **kwargs)
        return cast(Audio, tx(audio_obj))

    if key in ("channel.mono", "mono"):
        return audio_obj.to_mono()

    if key in ("channel.stereo", "stereo"):
        return audio_obj.match_channels(2)

    raise ValueError(
        f"Unsupported effect {effect!r}. Expected room.{{reverb,echo,rir}} or "
        "channel.{telephone,low_quality,clipping,resampling,quantization,bandpass,"
        "lowpass,highpass,microphone,codec,mono,stereo}."
    )


def add_noise(
    audio: Audio | np.ndarray | str | Path,
    noise: ResourceSelection
    | Audio
    | np.ndarray
    | Sequence[str | Path]
    | str
    | Path
    | None = "environmental",
    *,
    snr_db: float | tuple[float, float] | None = None,
    snr: float | tuple[float, float] = (5.0, 20.0),
    gain_db: float | tuple[float, float] | None = None,
    loop: bool = True,
    loop_mode: str = "crossfade",
    crossfade_sec: float = 0.05,
    random_start: bool = True,
    short_policy: str = "error",
    clipping: str | None = "limit",
    snr_mode: str = "full_rms",
    sample_rate: int = 16000,
    seed: int | None = None,
    **kwargs: Any,
) -> Audio:
    """Add real or synthetic noise to ``audio`` with automatic looping and SNR/gain control."""
    audio_obj = _coerce_target_audio(audio, sample_rate=sample_rate)
    transform = AddNoise(
        snr=snr,
        snr_db=snr_db,
        gain_db=gain_db,
        noise=noise,
        loop=loop,
        loop_mode=loop_mode,
        crossfade_sec=crossfade_sec,
        random_start=random_start,
        short_policy=short_policy,
        clipping=clipping,
        snr_mode=snr_mode,
        seed=seed,
        **kwargs,
    )
    return cast(Audio, transform(audio_obj))


mix = mix_audio_sources

__all__ = [
    "MixSources",
    "add_noise",
    "apply",
    "generate",
    "generate_babble",
    "load",
    "mix",
    "mix_audio_sources",
]
