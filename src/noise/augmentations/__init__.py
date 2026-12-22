"""Audio augmentation transforms for NOISE."""

from noise.augmentations.codec import (
    BitDepthReduction,
    Clipping,
    CodecSimulation,
    MicrophoneProfile,
    Quantization,
    SampleRateDegradation,
)
from noise.augmentations.filtering import (
    BandPassFilter,
    HighPassFilter,
    LowPassFilter,
    TelephoneBand,
)
from noise.augmentations.noise import (
    AddBrownNoise,
    AddGaussianNoise,
    AddNoise,
    AddPinkNoise,
    AddWhiteNoise,
    BackgroundNoise,
    compute_rms,
    generate_brown_noise,
    generate_gaussian_noise,
    generate_pink_noise,
    generate_white_noise,
    mix_at_snr,
)
from noise.augmentations.pitch import PitchShift
from noise.augmentations.reverb import Reverb, generate_synthetic_rir
from noise.augmentations.speech import AddBackgroundBabble, BackgroundSpeech, MultiSpeakerMix
from noise.augmentations.speed import SpeedPerturbation
from noise.augmentations.time_stretch import TimeStretch, phase_vocoder_stretch
from noise.augmentations.volume import GainPerturbation, Normalize, Volume

__all__ = [
    "AddBackgroundBabble",
    "AddBrownNoise",
    "AddGaussianNoise",
    "AddNoise",
    "AddPinkNoise",
    "AddWhiteNoise",
    "BackgroundNoise",
    "BackgroundSpeech",
    "BandPassFilter",
    "BitDepthReduction",
    "Clipping",
    "CodecSimulation",
    "GainPerturbation",
    "HighPassFilter",
    "LowPassFilter",
    "MicrophoneProfile",
    "MultiSpeakerMix",
    "Normalize",
    "PitchShift",
    "Quantization",
    "Reverb",
    "SampleRateDegradation",
    "SpeedPerturbation",
    "TelephoneBand",
    "TimeStretch",
    "Volume",
    "compute_rms",
    "generate_brown_noise",
    "generate_gaussian_noise",
    "generate_pink_noise",
    "generate_synthetic_rir",
    "generate_white_noise",
    "mix_at_snr",
    "phase_vocoder_stretch",
]
