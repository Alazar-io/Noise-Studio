"""Global runtime configuration for NOISE."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("NOISE_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return (Path(xdg_cache).expanduser() / "noise").resolve()
    return (Path.home() / ".cache" / "noise").resolve()


def _default_sample_rate() -> int:
    raw = os.environ.get("NOISE_DEFAULT_SAMPLE_RATE")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 16000


@dataclass
class NoiseConfig:
    """Configuration settings for NOISE audio processing and resource caching."""

    cache_dir: Path = field(default_factory=_default_cache_dir)
    default_sample_rate: int = field(default_factory=_default_sample_rate)
    default_dtype: str = "float32"
    prevent_clipping: bool = True
    clip_peak: float = 0.99
    download_timeout: float = 60.0
    download_chunk_size: int = 1024 * 64


_GLOBAL_CONFIG = NoiseConfig()


def get_config() -> NoiseConfig:
    """Return the active global :class:`NoiseConfig` instance."""
    return _GLOBAL_CONFIG


def set_config(config: NoiseConfig) -> None:
    """Replace the active global :class:`NoiseConfig` instance."""
    global _GLOBAL_CONFIG
    _GLOBAL_CONFIG = config
