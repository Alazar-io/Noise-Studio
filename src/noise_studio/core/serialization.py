"""Safe, validated serialization helpers for in-memory augmentation parameters."""

from __future__ import annotations

import base64
import binascii
import copy
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.utils.validation import validate_sample_rate, validate_waveform

MAX_INLINE_SERIALIZATION_BYTES = 8 * 1024 * 1024  # 8 MiB per serialized transform


def _validate_json_value(value: Any, *, field_name: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot safely serialize {field_name} to JSON: {exc}"
        ) from exc
    return copy.deepcopy(value)


def serialize_ndarray(
    arr: np.ndarray,
    *,
    max_bytes: int = MAX_INLINE_SERIALIZATION_BYTES,
) -> dict[str, Any]:
    """Serialize a 1D/2D finite floating-point ndarray with an explicit size guard."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(arr).__name__}.")
    target_dtype = np.float64 if arr.dtype == np.float64 else np.float32
    validated = validate_waveform(arr, dtype=target_dtype)
    le_dtype = "<f8" if validated.dtype == np.float64 else "<f4"
    raw = np.ascontiguousarray(validated, dtype=le_dtype).tobytes()
    if len(raw) > max_bytes:
        raise ValueError(
            f"Inline array size ({len(raw)} bytes) exceeds safe JSON serialization limit "
            f"({max_bytes} bytes). Use file paths or noise_studio.resources.register() instead."
        )
    return {
        "__noise_type__": "ndarray",
        "dtype": "float64" if validated.dtype == np.float64 else "float32",
        "shape": [int(dim) for dim in validated.shape],
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }


def deserialize_ndarray(
    payload: Any,
    *,
    max_bytes: int = MAX_INLINE_SERIALIZATION_BYTES,
) -> np.ndarray:
    """Reconstruct and validate an ndarray from inline serialized data or raw sequences."""
    if isinstance(payload, np.ndarray):
        return validate_waveform(payload)
    if isinstance(payload, (list, tuple)):
        return validate_waveform(payload)
    if not isinstance(payload, dict) or payload.get("__noise_type__") != "ndarray":
        raise ValueError(
            "Invalid serialized array representation: expected ndarray dict with '__noise_type__': 'ndarray'."
        )

    dtype_str = payload.get("dtype")
    if dtype_str not in ("float32", "float64"):
        raise ValueError(f"Unsupported serialized ndarray dtype: {dtype_str!r}.")

    shape = payload.get("shape")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) not in (1, 2)
        or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
    ):
        raise ValueError(f"Invalid serialized ndarray shape: {shape!r}.")

    data_b64 = payload.get("data_b64")
    if not isinstance(data_b64, str):
        raise ValueError("Serialized ndarray must contain string 'data_b64'.")

    itemsize = 8 if dtype_str == "float64" else 4
    expected_bytes = math.prod(shape) * itemsize
    if expected_bytes > max_bytes:
        raise ValueError(
            f"Serialized ndarray size ({expected_bytes} bytes) exceeds limit ({max_bytes} bytes)."
        )

    try:
        raw = base64.b64decode(data_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 payload in serialized ndarray: {exc}") from exc

    if len(raw) != expected_bytes:
        raise ValueError(
            f"Serialized ndarray byte length mismatch: expected {expected_bytes}, got {len(raw)}."
        )

    le_dtype = "<f8" if dtype_str == "float64" else "<f4"
    np_dtype = np.float64 if dtype_str == "float64" else np.float32
    arr = np.frombuffer(raw, dtype=le_dtype).reshape(tuple(shape)).copy()
    return validate_waveform(arr, dtype=np_dtype)


def serialize_audio(
    audio: Audio,
    *,
    max_bytes: int = MAX_INLINE_SERIALIZATION_BYTES,
) -> dict[str, Any]:
    """Serialize an in-memory :class:`~noise_studio.core.audio.Audio` instance safely."""
    if not isinstance(audio, Audio):
        raise TypeError(f"Expected Audio instance, got {type(audio).__name__}.")
    return {
        "__noise_type__": "Audio",
        "samples": serialize_ndarray(audio.samples, max_bytes=max_bytes),
        "sample_rate": int(audio.sample_rate),
        "transcript": audio.transcript,
        "transcript_valid": bool(audio.transcript_valid),
        "speakers": _validate_json_value(audio.speakers, field_name="Audio.speakers"),
        "metadata": _validate_json_value(audio.metadata, field_name="Audio.metadata"),
        "history": _validate_json_value(audio.history, field_name="Audio.history"),
    }


def deserialize_audio(
    payload: Any,
    *,
    max_bytes: int = MAX_INLINE_SERIALIZATION_BYTES,
) -> Audio:
    """Reconstruct and validate an :class:`~noise_studio.core.audio.Audio` instance."""
    if isinstance(payload, Audio):
        return payload.clone()
    if not isinstance(payload, dict) or payload.get("__noise_type__") != "Audio":
        raise ValueError(
            "Invalid serialized Audio representation: expected dict with '__noise_type__': 'Audio'."
        )
    if "samples" not in payload or "sample_rate" not in payload:
        raise ValueError("Serialized Audio must contain 'samples' and 'sample_rate'.")

    samples = deserialize_ndarray(payload["samples"], max_bytes=max_bytes)
    sample_rate = validate_sample_rate(payload["sample_rate"], "sample_rate")

    transcript = payload.get("transcript")
    if transcript is not None and not isinstance(transcript, str):
        raise ValueError(f"Serialized Audio.transcript must be str or None, got {type(transcript).__name__}.")

    transcript_valid = payload.get("transcript_valid", True)
    if not isinstance(transcript_valid, bool):
        raise ValueError("Serialized Audio.transcript_valid must be a bool.")

    speakers = payload.get("speakers", [])
    metadata = payload.get("metadata", {})
    history = payload.get("history", [])
    if not isinstance(speakers, list) or not isinstance(metadata, dict) or not isinstance(history, list):
        raise ValueError("Serialized Audio speakers/metadata/history have invalid types.")

    return Audio(
        samples=samples,
        sample_rate=sample_rate,
        transcript=transcript,
        transcript_valid=transcript_valid,
        speakers=copy.deepcopy(speakers),
        metadata=copy.deepcopy(metadata),
        history=copy.deepcopy(history),
    )


def serialize_speech_sources(
    sources: Sequence[Any],
    *,
    max_bytes: int = MAX_INLINE_SERIALIZATION_BYTES,
) -> list[Any]:
    """Serialize speech source pools (paths, Audio objects, or (ndarray, sr) tuples)."""
    serialized: list[Any] = []
    remaining_bytes = max_bytes

    for item in sources:
        if isinstance(item, (str, Path)):
            serialized.append(str(item))
        elif isinstance(item, Audio):
            entry = serialize_audio(item, max_bytes=remaining_bytes)
            used = len(base64.b64decode(entry["samples"]["data_b64"]))
            remaining_bytes -= used
            serialized.append(entry)
        elif isinstance(item, tuple) and len(item) == 2:
            raw_samples, raw_sr = item
            sr_int = validate_sample_rate(raw_sr, "sample_rate")
            arr_payload = serialize_ndarray(np.asarray(raw_samples), max_bytes=remaining_bytes)
            used = len(base64.b64decode(arr_payload["data_b64"]))
            remaining_bytes -= used
            serialized.append(
                {
                    "__noise_type__": "waveform_tuple",
                    "samples": arr_payload,
                    "sample_rate": sr_int,
                }
            )
        else:
            raise TypeError(
                f"Cannot serialize speech source of type {type(item).__name__}. "
                "Supported sources are str, Path, Audio, or (ndarray, sample_rate) tuples."
            )

    return serialized


def deserialize_speech_sources(
    raw: Any,
    *,
    max_bytes: int = MAX_INLINE_SERIALIZATION_BYTES,
) -> Any:
    """Reconstruct serialized speech_sources into constructor-compatible inputs."""
    if raw is None or isinstance(raw, str):
        return raw
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Invalid serialized speech_sources type: {type(raw).__name__}.")

    restored: list[Any] = []
    for item in raw:
        if isinstance(item, str):
            restored.append(item)
        elif isinstance(item, Audio):
            restored.append(item.clone())
        elif isinstance(item, dict):
            kind = item.get("__noise_type__")
            if kind == "Audio":
                restored.append(deserialize_audio(item, max_bytes=max_bytes))
            elif kind == "waveform_tuple":
                if "samples" not in item or "sample_rate" not in item:
                    raise ValueError("Serialized waveform_tuple must contain 'samples' and 'sample_rate'.")
                arr = deserialize_ndarray(item["samples"], max_bytes=max_bytes)
                sr = validate_sample_rate(item["sample_rate"], "sample_rate")
                restored.append((arr, sr))
            else:
                raise ValueError(f"Unknown serialized speech source marker: {kind!r}.")
        else:
            raise ValueError(f"Invalid item in serialized speech_sources: {type(item).__name__}.")
    return restored
