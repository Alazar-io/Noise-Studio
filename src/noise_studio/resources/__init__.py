"""Resource management package for external and local audio datasets."""

from noise_studio.resources.cache import CacheManager
from noise_studio.resources.categories import (
    CATEGORY_ALIASES,
    ResourceSelection,
    normalize_category_name,
)
from noise_studio.resources.downloader import download_file, download_hf_file, extract_archive
from noise_studio.resources.hub import HubCatalog, HubRecording
from noise_studio.resources.manager import ResourceManager, resources
from noise_studio.resources.manifests import build_resource_manifest
from noise_studio.resources.registry import (
    BUILTIN_RESOURCES,
    ESC50_CATEGORY_GROUPS,
    ESC50_CLASSES,
    ResourceSpec,
)
from noise_studio.resources.validation import compute_sha256, scan_audio_files, verify_sha256

__all__ = [
    "BUILTIN_RESOURCES",
    "CATEGORY_ALIASES",
    "CacheManager",
    "ESC50_CATEGORY_GROUPS",
    "ESC50_CLASSES",
    "HubCatalog",
    "HubRecording",
    "ResourceManager",
    "ResourceSelection",
    "ResourceSpec",
    "build_resource_manifest",
    "compute_sha256",
    "download_file",
    "download_hf_file",
    "extract_archive",
    "normalize_category_name",
    "resources",
    "scan_audio_files",
    "verify_sha256",
]
