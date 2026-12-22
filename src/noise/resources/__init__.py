"""Resource management package for external and local audio datasets."""

from noise.resources.cache import CacheManager
from noise.resources.downloader import download_file, extract_archive
from noise.resources.manager import ResourceManager, resources
from noise.resources.manifests import build_resource_manifest
from noise.resources.registry import BUILTIN_RESOURCES, ResourceSpec
from noise.resources.validation import compute_sha256, scan_audio_files, verify_sha256

__all__ = [
    "BUILTIN_RESOURCES",
    "CacheManager",
    "ResourceManager",
    "ResourceSpec",
    "build_resource_manifest",
    "compute_sha256",
    "download_file",
    "extract_archive",
    "resources",
    "scan_audio_files",
    "verify_sha256",
]
