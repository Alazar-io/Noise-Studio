"""Core audio, configuration, randomness, and pipeline abstractions."""

from noise.core.audio import Audio
from noise.core.base import BaseAugmentation, get_augmentation_class
from noise.core.config import NoiseConfig, get_config, set_config
from noise.core.pipeline import Compose, OneOf, SomeOf
from noise.core.random import (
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
