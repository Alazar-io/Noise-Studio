"""Custom exception hierarchy for NOISE."""

from __future__ import annotations


class NoiseError(Exception):
    """Base exception for all errors raised by NOISE."""


class AudioValidationError(NoiseError, ValueError):
    """Raised when an audio waveform, shape, or sample rate is invalid."""


class TranscriptIntegrityError(NoiseError, ValueError):
    """Raised when a speech mixing operation would silently corrupt transcript labels."""


class ResourceError(NoiseError):
    """Base exception for resource registry, cache, and download errors."""


class ResourceNotFoundError(ResourceError, LookupError):
    """Raised when a requested resource identifier is not registered."""


class ResourceDownloadError(ResourceError, RuntimeError):
    """Raised when downloading or extracting an external audio resource fails."""


class ChecksumMismatchError(ResourceError, ValueError):
    """Raised when a downloaded resource fails checksum verification."""
