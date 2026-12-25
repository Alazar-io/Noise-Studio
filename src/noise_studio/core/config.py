"""Global runtime configuration for NOISE."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HUB_REPO_ID = "AlazarW/noise-resources"
DEFAULT_HUB_REVISION = "69de018220729cf932d3143f696367d92b5254ee"


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("NOISE_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return (Path(xdg_cache).expanduser() / "noise").resolve()
    return (Path.home() / ".cache" / "noise").resolve()


def _default_hub_cache_dir() -> Path | None:
    hub_dir = os.environ.get("NOISE_HUB_CACHE_DIR")
    if hub_dir:
        return Path(hub_dir).expanduser().resolve()
    env_dir = os.environ.get("NOISE_CACHE_DIR")
    if env_dir:
        return (Path(env_dir).expanduser() / "hub").resolve()
    return None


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


def _default_offline_mode() -> bool:
    return os.environ.get("NOISE_OFFLINE", "").strip().lower() in ("1", "true", "yes")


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
    hub_repo_id: str = field(
        default_factory=lambda: os.environ.get("NOISE_HUB_REPO", DEFAULT_HUB_REPO_ID)
    )
    hub_revision: str = field(
        default_factory=lambda: os.environ.get("NOISE_HUB_REVISION", DEFAULT_HUB_REVISION)
    )
    hub_cache_dir: Path | None = field(default_factory=_default_hub_cache_dir)
    hub_token: str | None = field(default_factory=lambda: os.environ.get("HF_TOKEN"))
    offline_mode: bool = field(default_factory=_default_offline_mode)


_GLOBAL_CONFIG = NoiseConfig()


def get_config() -> NoiseConfig:
    """Return the active global :class:`NoiseConfig` instance."""
    return _GLOBAL_CONFIG


def set_config(config: NoiseConfig) -> None:
    """Replace the active global :class:`NoiseConfig` instance."""
    global _GLOBAL_CONFIG
    _GLOBAL_CONFIG = config
