"""Speech mixing and babble augmentations with explicit transcript-safety guarantees."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.augmentations.mixing import (
    align_audio_channels_and_sr,
    apply_clipping_policy,
    compute_rms_energy,
    fit_audio_duration,
    place_segment,
    scale_to_relative_rms,
)
from noise_studio.augmentations.noise import _collect_audio_paths, compute_rms
from noise_studio.augmentations.volume import db_to_linear
from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.config import get_config
from noise_studio.core.random import make_rng, sample_choice, sample_int, sample_uniform
from noise_studio.core.serialization import (
    MAX_INLINE_SERIALIZATION_BYTES,
    deserialize_audio,
    deserialize_speech_sources,
    serialize_audio,
    serialize_speech_sources,
)
from noise_studio.exceptions import TranscriptIntegrityError
from noise_studio.utils.audio_io import load_audio
from noise_studio.utils.validation import validate_range

SpeakerSource = Audio | tuple[np.ndarray, int] | str | Path


def _coerce_audio(item: SpeakerSource, default_sr: int) -> tuple[Audio, str | None]:
    if isinstance(item, Audio):
        src = item.metadata.get("source_path")
        return item.clone(), str(src) if src else None
    if isinstance(item, tuple) and len(item) == 2:
        samples, sr = item
        return Audio(samples=samples, sample_rate=sr), None
    if isinstance(item, (str, Path)):
        path = Path(item)
        samples, sr = load_audio(path)
        return Audio(samples=samples, sample_rate=sr, metadata={"source_path": str(path)}), str(
            path
        )
    raise TypeError(f"Unsupported speech source type: {type(item).__name__}.")


class BackgroundSpeech(BaseAugmentation):
    """Mix one non-target background speech utterance into the target audio.

    Because the added speech is non-target background interference, the original
    ``audio.transcript`` remains valid (``transcript_valid=True``).
    """

    def __init__(
        self,
        speech_sources: Sequence[SpeakerSource] | str | Path | None = None,
        *,
        resource: str | None = None,
        resource_category: str | None = "speech",
        snr: float | tuple[float, float] = (3.0, 15.0),
        start_time_mode: str = "random",
        prevent_clipping: bool = True,
        clip_peak: float = 0.99,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if speech_sources is None and resource is None:
            raise ValueError("BackgroundSpeech requires either speech_sources or resource.")
        if start_time_mode not in ("random", "aligned"):
            raise ValueError("start_time_mode must be 'random' or 'aligned'.")

        self.snr = validate_range(snr, "snr")
        self.start_time_mode = start_time_mode
        self.prevent_clipping = bool(prevent_clipping)
        self.clip_peak = float(clip_peak)
        self.resource = resource
        self.resource_category = resource_category

        if isinstance(speech_sources, (str, Path)):
            self._file_pool: list[Path] | None = _collect_audio_paths([speech_sources])
            self._memory_pool: list[SpeakerSource] | None = None
            self.speech_paths: list[str] | None = [str(speech_sources)]
        elif speech_sources is not None:
            items = list(speech_sources)
            if not items:
                raise ValueError("speech_sources cannot be empty.")
            if all(isinstance(x, (str, Path)) for x in items):
                path_items: list[str | Path] = [x for x in items if isinstance(x, (str, Path))]
                self._file_pool = _collect_audio_paths(path_items)
                self._memory_pool = None
                self.speech_paths = [str(x) for x in path_items]
            else:
                self._file_pool = None
                self._memory_pool = items
                self.speech_paths = None
        else:
            self._file_pool = None
            self._memory_pool = None
            self.speech_paths = None

    def _sample_background_utterance(
        self, default_sr: int, rng: np.random.Generator
    ) -> tuple[Audio, str]:
        if self._file_pool is not None:
            chosen = sample_choice(rng, self._file_pool)
            audio_obj, _ = _coerce_audio(chosen, default_sr)
            return audio_obj, str(chosen)
        if self._memory_pool is not None:
            chosen_item = sample_choice(rng, self._memory_pool)
            audio_obj, src = _coerce_audio(chosen_item, default_sr)
            return audio_obj, src or "in_memory"
        assert self.resource is not None
        from noise_studio.resources.manager import resources as default_resources

        if default_resources.has_resource(self.resource):
            chosen = default_resources.sample_file(
                self.resource, category=self.resource_category, rng=rng
            )
            audio_obj, _ = _coerce_audio(chosen, default_sr)
            return audio_obj, f"{self.resource}:{chosen.name}"

        rec = default_resources.resolve_hub_query(self.resource, rng=rng)
        chosen = default_resources.fetch_hub_recording(rec)
        audio_obj, _ = _coerce_audio(chosen, default_sr)
        return audio_obj, f"hub:{rec.recording_id}"

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        bg_audio, src_label = self._sample_background_utterance(audio.sample_rate, rng)
        target_2d = audio.as_2d().astype(np.float64)
        target_len = target_2d.shape[1]
        target_channels = target_2d.shape[0]
        bg_2d = align_audio_channels_and_sr(bg_audio, audio.sample_rate, target_channels)

        if self.start_time_mode == "random" and target_len > 1:
            start_sample = int(rng.integers(0, target_len))
        else:
            start_sample = 0

        placed = place_segment(target_len, bg_2d, start_sample)
        # If random start left very little overlap and bg is long, ensure non-empty segment
        if compute_rms(placed) <= 1e-12 and bg_2d.shape[1] > 0:
            placed = place_segment(target_len, bg_2d, 0)
            start_sample = 0

        snr_db = sample_uniform(rng, self.snr)
        scaled_bg = scale_to_relative_rms(audio.rms(), placed, snr_db)
        mixed = target_2d + scaled_bg

        if self.prevent_clipping:
            peak = float(np.max(np.abs(mixed)))
            if peak > self.clip_peak and peak > 0:
                mixed = mixed * (self.clip_peak / peak)

        out = mixed[0] if audio.samples.ndim == 1 else mixed
        result = audio.clone(samples=out.astype(audio.samples.dtype))
        # Target transcript stays valid for non-target background speech
        result.metadata.setdefault("background_speakers", []).append(
            {
                "source": src_label,
                "start_sec": round(start_sample / audio.sample_rate, 4),
                "snr_db": round(snr_db, 4),
                "is_target_speech": False,
            }
        )
        if record_history:
            result.record_augmentation(
                self.name,
                {
                    "snr_db": round(snr_db, 4),
                    "start_sec": round(start_sample / audio.sample_rate, 4),
                    "is_target_speech": False,
                    "transcript_valid": result.transcript_valid,
                },
                seed=self.seed,
                resources=[self.resource] if self.resource else None,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["snr"] = list(self.snr)
        params["start_time_mode"] = self.start_time_mode
        params["prevent_clipping"] = self.prevent_clipping
        params["clip_peak"] = self.clip_peak
        params["resource"] = self.resource
        params["resource_category"] = self.resource_category
        if self.speech_paths is not None:
            params["speech_sources"] = list(self.speech_paths)
        elif self._memory_pool is not None:
            params["speech_sources"] = serialize_speech_sources(self._memory_pool)
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BackgroundSpeech:
        """Reconstruct a :class:`BackgroundSpeech` instance from serialized parameters."""
        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            raise ValueError(f"Expected type {cls.__name__!r}, got {aug_type!r}.")
        params = dict(data.get("params", {}))
        if "speech_sources" in params and params["speech_sources"] is not None:
            params["speech_sources"] = deserialize_speech_sources(params["speech_sources"])
        return cls(**params)


class AddBackgroundBabble(BaseAugmentation):
    """Mix multiple interfering background speakers into a babble noise bed.

    Each speaker receives an independent gain perturbation and randomized start
    offset before the combined babble track is scaled to the target SNR.
    Preserves ``audio.transcript`` as valid (background babble is non-target).
    """

    def __init__(
        self,
        speech_sources: Sequence[SpeakerSource] | str | Path | None = None,
        *,
        resource: str | None = None,
        resource_category: str | None = "speech",
        num_speakers: int | tuple[int, int] = (2, 5),
        snr: float | tuple[float, float] = (0.0, 15.0),
        speaker_gain_jitter_db: float | tuple[float, float] = (-4.0, 4.0),
        start_time_mode: str = "random",
        prevent_clipping: bool = True,
        clip_peak: float = 0.99,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if speech_sources is None and resource is None:
            raise ValueError("AddBackgroundBabble requires either speech_sources or resource.")
        if start_time_mode not in ("random", "aligned"):
            raise ValueError("start_time_mode must be 'random' or 'aligned'.")

        low_spk, high_spk = validate_range(num_speakers, "num_speakers", min_val=1, max_val=32)
        self.num_speakers = (int(low_spk), int(high_spk))
        self.snr = validate_range(snr, "snr")
        self.speaker_gain_jitter_db = validate_range(
            speaker_gain_jitter_db, "speaker_gain_jitter_db"
        )
        self.start_time_mode = start_time_mode
        self.prevent_clipping = bool(prevent_clipping)
        self.clip_peak = float(clip_peak)
        self.resource = resource
        self.resource_category = resource_category

        if isinstance(speech_sources, (str, Path)):
            self._file_pool: list[Path] | None = _collect_audio_paths([speech_sources])
            self._memory_pool: list[SpeakerSource] | None = None
            self.speech_paths: list[str] | None = [str(speech_sources)]
        elif speech_sources is not None:
            items = list(speech_sources)
            if not items:
                raise ValueError("speech_sources cannot be empty.")
            if all(isinstance(x, (str, Path)) for x in items):
                path_items: list[str | Path] = [x for x in items if isinstance(x, (str, Path))]
                self._file_pool = _collect_audio_paths(path_items)
                self._memory_pool = None
                self.speech_paths = [str(x) for x in path_items]
            else:
                self._file_pool = None
                self._memory_pool = items
                self.speech_paths = None
        else:
            self._file_pool = None
            self._memory_pool = None
            self.speech_paths = None

    def _draw_speaker(self, default_sr: int, rng: np.random.Generator) -> tuple[Audio, str]:
        if self._file_pool is not None:
            chosen = sample_choice(rng, self._file_pool)
            audio_obj, _ = _coerce_audio(chosen, default_sr)
            return audio_obj, chosen.name
        if self._memory_pool is not None:
            chosen_item = sample_choice(rng, self._memory_pool)
            audio_obj, src = _coerce_audio(chosen_item, default_sr)
            return audio_obj, src or "in_memory"
        assert self.resource is not None
        from noise_studio.resources.manager import resources as default_resources

        if default_resources.has_resource(self.resource):
            chosen = default_resources.sample_file(
                self.resource, category=self.resource_category, rng=rng
            )
            audio_obj, _ = _coerce_audio(chosen, default_sr)
            return audio_obj, f"{self.resource}:{chosen.name}"

        rec = default_resources.resolve_hub_query(self.resource, rng=rng)
        chosen = default_resources.fetch_hub_recording(rec)
        audio_obj, _ = _coerce_audio(chosen, default_sr)
        return audio_obj, f"hub:{rec.recording_id}"

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        k = sample_int(rng, self.num_speakers)
        target_2d = audio.as_2d().astype(np.float64)
        target_channels, target_len = target_2d.shape

        babble = np.zeros_like(target_2d, dtype=np.float64)
        speaker_records: list[dict[str, Any]] = []

        for idx in range(k):
            spk_audio, spk_src = self._draw_speaker(audio.sample_rate, rng)
            spk_2d = align_audio_channels_and_sr(spk_audio, audio.sample_rate, target_channels)
            start_sample = (
                int(rng.integers(0, max(1, target_len // 2)))
                if self.start_time_mode == "random"
                else 0
            )
            placed = place_segment(target_len, spk_2d, start_sample)
            gain_db = sample_uniform(rng, self.speaker_gain_jitter_db)
            spk_rms = compute_rms(placed)
            if spk_rms > 1e-12:
                placed = (placed / spk_rms) * db_to_linear(gain_db)
            babble += placed
            speaker_records.append(
                {
                    "speaker_slot": idx,
                    "source": spk_src,
                    "start_sec": round(start_sample / audio.sample_rate, 4),
                    "gain_db": round(gain_db, 4),
                    "is_target_speech": False,
                }
            )

        snr_db = sample_uniform(rng, self.snr)
        scaled_babble = scale_to_relative_rms(audio.rms(), babble, snr_db)
        mixed = target_2d + scaled_babble

        if self.prevent_clipping:
            peak = float(np.max(np.abs(mixed)))
            if peak > self.clip_peak and peak > 0:
                mixed = mixed * (self.clip_peak / peak)

        out = mixed[0] if audio.samples.ndim == 1 else mixed
        result = audio.clone(samples=out.astype(audio.samples.dtype))
        result.metadata.setdefault("background_speakers", []).extend(speaker_records)

        if record_history:
            result.record_augmentation(
                self.name,
                {
                    "num_speakers": k,
                    "snr_db": round(snr_db, 4),
                    "is_target_speech": False,
                    "transcript_valid": result.transcript_valid,
                },
                seed=self.seed,
                resources=[self.resource] if self.resource else None,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params["num_speakers"] = list(self.num_speakers)
        params["snr"] = list(self.snr)
        params["speaker_gain_jitter_db"] = list(self.speaker_gain_jitter_db)
        params["start_time_mode"] = self.start_time_mode
        params["prevent_clipping"] = self.prevent_clipping
        params["clip_peak"] = self.clip_peak
        params["resource"] = self.resource
        params["resource_category"] = self.resource_category
        if self.speech_paths is not None:
            params["speech_sources"] = list(self.speech_paths)
        elif self._memory_pool is not None:
            params["speech_sources"] = serialize_speech_sources(self._memory_pool)
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AddBackgroundBabble:
        """Reconstruct an :class:`AddBackgroundBabble` instance from serialized parameters."""
        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            raise ValueError(f"Expected type {cls.__name__!r}, got {aug_type!r}.")
        params = dict(data.get("params", {}))
        if "speech_sources" in params and params["speech_sources"] is not None:
            params["speech_sources"] = deserialize_speech_sources(params["speech_sources"])
        return cls(**params)


class MultiSpeakerMix(BaseAugmentation):
    """Mix multiple *target* speakers into a multi-speaker recording with transcript safety.

    Unlike :class:`BackgroundSpeech` or :class:`AddBackgroundBabble`, all speakers
    in :class:`MultiSpeakerMix` are treated as target speakers whose speech belongs
    in the reference annotations.

    Transcript handling policies (``transcript_mode``):
    - ``"concatenate"`` (default): updates ``audio.transcript`` to the chronological
      concatenation of all speaker transcripts and populates ``audio.speakers``.
      Raises :class:`~noise.exceptions.TranscriptIntegrityError` if the primary
      audio has a transcript while an added speaker does not (when
      ``on_missing_transcript="raise"``).
    - ``"invalidate"``: sets ``audio.transcript = None`` and ``audio.transcript_valid = False``
      while still recording per-speaker segments in ``audio.speakers`` so downstream
      consumers never treat a single-speaker transcript as valid for a multi-speaker mix.
    """

    def __init__(
        self,
        speakers: Sequence[Audio],
        *,
        num_additional: int | tuple[int, int] | None = None,
        speaker_gain_db: float | tuple[float, float] = (-4.0, 4.0),
        overlap_ratio: float | tuple[float, float] = (0.1, 0.6),
        transcript_mode: str = "concatenate",
        on_missing_transcript: str = "raise",
        prevent_clipping: bool = True,
        clip_peak: float = 0.99,
        p: float = 1.0,
        seed: int | None = None,
        sample_rate: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(p=p, seed=seed, sample_rate=sample_rate, name=name)
        if not speakers:
            raise ValueError("MultiSpeakerMix requires at least one additional speaker Audio.")
        for spk in speakers:
            if not isinstance(spk, Audio):
                raise TypeError("All speakers passed to MultiSpeakerMix must be Audio instances.")
        if transcript_mode not in ("concatenate", "invalidate"):
            raise ValueError("transcript_mode must be 'concatenate' or 'invalidate'.")
        if on_missing_transcript not in ("raise", "invalidate"):
            raise ValueError("on_missing_transcript must be 'raise' or 'invalidate'.")

        self.speakers = [spk.clone() for spk in speakers]
        if num_additional is None:
            self.num_additional = (len(self.speakers), len(self.speakers))
        else:
            low_n, high_n = validate_range(
                num_additional, "num_additional", min_val=1, max_val=len(self.speakers)
            )
            self.num_additional = (int(low_n), int(high_n))

        self.speaker_gain_db = validate_range(speaker_gain_db, "speaker_gain_db")
        self.overlap_ratio = validate_range(
            overlap_ratio, "overlap_ratio", min_val=0.0, max_val=1.0
        )
        self.transcript_mode = transcript_mode
        self.on_missing_transcript = on_missing_transcript
        self.prevent_clipping = bool(prevent_clipping)
        self.clip_peak = float(clip_peak)

    def apply(
        self,
        audio: Audio,
        rng: np.random.Generator,
        *,
        record_history: bool = True,
    ) -> Audio:
        k = sample_int(rng, self.num_additional)
        chosen_indices = rng.choice(len(self.speakers), size=k, replace=False)
        selected_speakers = [self.speakers[int(i)] for i in chosen_indices]

        # Enforce transcript integrity before mixing
        any_has_transcript = audio.transcript is not None or any(
            s.transcript is not None for s in selected_speakers
        )
        missing_any = audio.transcript is None or any(
            s.transcript is None for s in selected_speakers
        )
        if self.transcript_mode == "concatenate" and any_has_transcript and missing_any:
            if self.on_missing_transcript == "raise":
                raise TranscriptIntegrityError(
                    "MultiSpeakerMix cannot safely concatenate transcripts when one or more "
                    "target speakers is missing a transcript. Provide transcripts on all "
                    "Audio objects or set transcript_mode='invalidate' / on_missing_transcript='invalidate'."
                )
            effective_mode = "invalidate"
        else:
            effective_mode = self.transcript_mode

        target_sr = audio.sample_rate
        target_channels = audio.num_channels
        primary_2d = audio.as_2d().astype(np.float64)
        primary_gain = sample_uniform(rng, self.speaker_gain_db)
        primary_scaled = primary_2d * db_to_linear(primary_gain)

        segments: list[tuple[np.ndarray, int, float, str | None, str]] = [
            (
                primary_scaled,
                0,
                primary_gain,
                audio.transcript,
                str(audio.metadata.get("speaker_id", "speaker_0")),
            )
        ]

        cursor_end = primary_scaled.shape[1]
        for idx, spk in enumerate(selected_speakers, start=1):
            spk_2d = align_audio_channels_and_sr(spk, target_sr, target_channels)
            spk_gain = sample_uniform(rng, self.speaker_gain_db)
            spk_scaled = spk_2d * db_to_linear(spk_gain)
            ov = sample_uniform(rng, self.overlap_ratio)
            overlap_samples = int(round(ov * min(cursor_end, spk_scaled.shape[1])))
            start_sample = max(0, cursor_end - overlap_samples)
            cursor_end = max(cursor_end, start_sample + spk_scaled.shape[1])
            spk_id = str(spk.metadata.get("speaker_id", f"speaker_{idx}"))
            segments.append((spk_scaled, start_sample, spk_gain, spk.transcript, spk_id))

        total_len = max(start + seg.shape[1] for seg, start, _, _, _ in segments)
        canvas = np.zeros((target_channels, total_len), dtype=np.float64)
        speaker_annotations: list[dict[str, Any]] = []

        for seg, start, gain_db, text, spk_id in segments:
            canvas += place_segment(total_len, seg, start)
            speaker_annotations.append(
                {
                    "speaker_id": spk_id,
                    "start_sec": round(start / target_sr, 4),
                    "end_sec": round((start + seg.shape[1]) / target_sr, 4),
                    "gain_db": round(gain_db, 4),
                    "transcript": text,
                }
            )

        if self.prevent_clipping:
            peak = float(np.max(np.abs(canvas)))
            if peak > self.clip_peak and peak > 0:
                canvas = canvas * (self.clip_peak / peak)

        speaker_annotations.sort(key=lambda item: item["start_sec"])
        out = canvas[0] if audio.samples.ndim == 1 else canvas

        if effective_mode == "concatenate" and not missing_any:
            combined_transcript: str | None = " ".join(
                str(ann["transcript"]).strip() for ann in speaker_annotations if ann["transcript"]
            )
            transcript_valid = True
        else:
            combined_transcript = None
            transcript_valid = False

        result = Audio(
            samples=out.astype(audio.samples.dtype),
            sample_rate=target_sr,
            transcript=combined_transcript,
            transcript_valid=transcript_valid,
            speakers=speaker_annotations,
            metadata={**audio.metadata, "transcript_mode": effective_mode},
            history=list(audio.history),
        )
        if record_history:
            result.record_augmentation(
                self.name,
                {
                    "num_speakers": len(speaker_annotations),
                    "transcript_mode": effective_mode,
                    "transcript_valid": transcript_valid,
                },
                seed=self.seed,
            )
        return result

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        serialized_speakers: list[dict[str, Any]] = []
        remaining = MAX_INLINE_SERIALIZATION_BYTES
        for spk in self.speakers:
            entry = serialize_audio(spk, max_bytes=remaining)
            raw_samples = spk.samples.nbytes
            remaining -= raw_samples
            serialized_speakers.append(entry)
        params["speakers"] = serialized_speakers
        params["num_additional"] = list(self.num_additional)
        params["speaker_gain_db"] = list(self.speaker_gain_db)
        params["overlap_ratio"] = list(self.overlap_ratio)
        params["transcript_mode"] = self.transcript_mode
        params["on_missing_transcript"] = self.on_missing_transcript
        params["prevent_clipping"] = self.prevent_clipping
        params["clip_peak"] = self.clip_peak
        return params

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiSpeakerMix:
        """Reconstruct a :class:`MultiSpeakerMix` instance from serialized parameters."""
        aug_type = data.get("type", cls.__name__)
        if aug_type != cls.__name__:
            raise ValueError(f"Expected type {cls.__name__!r}, got {aug_type!r}.")
        params = dict(data.get("params", {}))
        raw_speakers = params.get("speakers")
        if not isinstance(raw_speakers, list) or not raw_speakers:
            raise ValueError("Serialized MultiSpeakerMix must include a non-empty 'speakers' list.")
        params["speakers"] = [deserialize_audio(item) for item in raw_speakers]
        return cls(**params)


def generate_babble(
    speakers: int = 3,
    *,
    duration: float = 10.0,
    sample_rate: int = 16000,
    num_channels: int = 1,
    speech_sources: Sequence[SpeakerSource] | str | Path | None = None,
    resource: str | None = "speech",
    speaker_gain_jitter_db: float | tuple[float, float] = (-4.0, 4.0),
    loop: bool = True,
    loop_mode: str = "crossfade",
    crossfade_sec: float = 0.05,
    reverb: bool | float = False,
    rms_level: float = 0.1,
    clip_peak: float = 0.99,
    clipping: str = "limit",
    repo_id: str | None = None,
    revision: str | None = None,
    seed: int | None = None,
) -> Audio:
    """Synthesize a multi-speaker background babble :class:`~noise_studio.core.audio.Audio`.

    Selects ``speakers`` speech recordings (from ``speech_sources`` or on demand from
    the Hugging Face Hub / registered resource matching ``resource``), applies random
    starting offsets and per-speaker gain jitter, mixes them together, optionally
    applies room reverberation, and scales the output to ``rms_level``.
    """
    if speakers < 1:
        raise ValueError(f"speakers must be >= 1, got {speakers}.")
    if duration <= 0:
        raise ValueError(f"duration must be > 0, got {duration}.")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}.")
    if num_channels < 1:
        raise ValueError(f"num_channels must be >= 1, got {num_channels}.")

    rng = make_rng(seed)
    target_samples = max(1, int(round(duration * sample_rate)))
    jitter_range = validate_range(speaker_gain_jitter_db, "speaker_gain_jitter_db")
    cfg = get_config()
    eff_repo_id = repo_id or cfg.hub_repo_id
    eff_revision = revision or cfg.hub_revision

    pool_audios: list[tuple[Audio, dict[str, Any]]] = []

    if speech_sources is not None:
        if isinstance(speech_sources, (str, Path)):
            file_pool = _collect_audio_paths([speech_sources])
            raw_pool: Sequence[SpeakerSource] = file_pool
        else:
            items = list(speech_sources)
            if not items:
                raise ValueError("speech_sources cannot be empty.")
            if all(isinstance(x, (str, Path)) for x in items):
                path_items: list[str | Path] = [x for x in items if isinstance(x, (str, Path))]
                raw_pool = _collect_audio_paths(path_items)
            else:
                raw_pool = items

        indices = rng.choice(len(raw_pool), size=speakers, replace=len(raw_pool) < speakers)
        for idx in indices:
            item = raw_pool[int(idx)]
            aud, src_label = _coerce_audio(item, sample_rate)
            pool_audios.append((aud, {"source": src_label or "in_memory"}))
    elif resource is not None:
        from noise_studio.resources.manager import resources as default_resources

        if default_resources.has_resource(resource) and resource != "noise-resources":
            sel = default_resources.get(resource, category="speech")
            files = sel.files
            indices = rng.choice(len(files), size=speakers, replace=len(files) < speakers)
            for idx in indices:
                chosen = files[int(idx)]
                aud, _ = _coerce_audio(chosen, sample_rate)
                pool_audios.append(
                    (
                        aud,
                        {
                            "source": f"resource:{resource}/{chosen.name}",
                            "resource": resource,
                            "source_path": str(chosen),
                        },
                    )
                )
        else:
            cat = default_resources.catalog(repo_id=eff_repo_id, revision=eff_revision)
            query = "speech" if resource == "noise-resources" else resource
            matches = cat.resolve_query(query)
            indices = rng.choice(len(matches), size=speakers, replace=len(matches) < speakers)
            for idx in indices:
                rec = matches[int(idx)]
                chosen = default_resources.fetch_hub_recording(
                    rec, repo_id=eff_repo_id, revision=eff_revision
                )
                aud, _ = _coerce_audio(chosen, sample_rate)
                pool_audios.append(
                    (
                        aud,
                        {
                            "source": f"hub:{rec.recording_id}",
                            "resource_id": rec.recording_id,
                            "dataset": rec.dataset,
                            "repo_id": eff_repo_id,
                            "revision": eff_revision,
                            "source_path": rec.repo_path,
                            "license_status": rec.license_status,
                        },
                    )
                )
    else:
        raise ValueError("generate_babble requires either speech_sources or resource.")

    canvas = np.zeros((num_channels, target_samples), dtype=np.float64)
    speaker_records: list[dict[str, Any]] = []

    for spk_idx, (spk_audio, spk_meta) in enumerate(pool_audios):
        aligned, fit_info = fit_audio_duration(
            spk_audio.samples,
            source_sr=spk_audio.sample_rate,
            target_sr=sample_rate,
            target_channels=num_channels,
            target_samples=target_samples,
            loop=loop,
            loop_mode=loop_mode,
            crossfade_sec=crossfade_sec,
            random_start=True,
            short_policy="pad_zero" if not loop else "error",
            rng=rng,
        )
        gain_db = sample_uniform(rng, jitter_range)
        spk_rms = compute_rms_energy(aligned)
        if spk_rms > 1e-12:
            aligned = (aligned / spk_rms) * db_to_linear(gain_db)
        canvas += aligned
        speaker_records.append(
            {
                "speaker_slot": spk_idx,
                **spk_meta,
                **fit_info,
                "gain_db": round(gain_db, 4),
            }
        )

    if reverb:
        from noise_studio.augmentations.reverb import Reverb

        wet_dry = 0.35 if reverb is True else float(reverb)
        reverb_tx = Reverb(wet_dry=wet_dry, seed=seed)
        temp_audio = Audio(samples=canvas.astype(np.float32), sample_rate=sample_rate)
        canvas = reverb_tx.apply(temp_audio, rng, record_history=False).as_2d().astype(np.float64)

    cur_rms = compute_rms_energy(canvas)
    if rms_level > 0 and cur_rms > 1e-12:
        canvas = canvas * (rms_level / cur_rms)

    canvas, clip_info = apply_clipping_policy(canvas, policy=clipping, clip_peak=clip_peak)
    out = canvas[0] if num_channels == 1 else canvas
    result = Audio(
        samples=np.asarray(out, dtype=np.float32),
        sample_rate=sample_rate,
        metadata={
            "source": "babble",
            "num_speakers": speakers,
            "reverb": reverb,
            "rms_level": rms_level,
            "seed": seed,
            "speakers": speaker_records,
            **clip_info,
        },
    )
    return result
