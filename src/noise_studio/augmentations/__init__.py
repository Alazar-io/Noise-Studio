"""Audio augmentation transforms for NOISE."""

from noise_studio.augmentations.codec import (
    BitDepthReduction,
    Clipping,
    CodecSimulation,
    MicrophoneProfile,
    Quantization,
    SampleRateDegradation,
)
from noise_studio.augmentations.filtering import (
    BandPassFilter,
    HighPassFilter,
    LowPassFilter,
    TelephoneBand,
)
from noise_studio.augmentations.mixing import MixSources, mix_audio_sources
from noise_studio.augmentations.noise import (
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
from noise_studio.augmentations.pitch import PitchShift
from noise_studio.augmentations.reverb import Echo, Reverb, generate_synthetic_rir
from noise_studio.augmentations.speech import (
    AddBackgroundBabble,
    BackgroundSpeech,
    MultiSpeakerMix,
    generate_babble,
)
from noise_studio.augmentations.speed import SpeedPerturbation
from noise_studio.augmentations.time_stretch import TimeStretch, phase_vocoder_stretch
from noise_studio.augmentations.volume import GainPerturbation, Normalize, Volume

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
    "Echo",
    "GainPerturbation",
    "HighPassFilter",
    "LowPassFilter",
    "MicrophoneProfile",
    "MixSources",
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
    "generate_babble",
    "generate_brown_noise",
    "generate_gaussian_noise",
    "generate_pink_noise",
    "generate_synthetic_rir",
    "generate_white_noise",
    "mix_at_snr",
    "mix_audio_sources",
    "phase_vocoder_stretch",
]
