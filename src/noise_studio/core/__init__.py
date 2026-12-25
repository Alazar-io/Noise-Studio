"""Core audio, configuration, randomness, and pipeline abstractions."""

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation, get_augmentation_class
from noise_studio.core.config import NoiseConfig, get_config, set_config
from noise_studio.core.pipeline import Compose, OneOf, SomeOf
from noise_studio.core.random import (
    derive_seed,
    make_rng,
    sample_choice,
    sample_int,
    sample_uniform,
    spawn_rng,
)

__all__ = [
    "Audio",
    "BaseAugmentation",
    "Compose",
    "NoiseConfig",
    "OneOf",
    "SomeOf",
    "derive_seed",
    "get_augmentation_class",
    "get_config",
    "make_rng",
    "sample_choice",
    "sample_int",
    "sample_uniform",
    "set_config",
    "spawn_rng",
]
