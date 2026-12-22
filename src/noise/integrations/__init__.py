"""Optional ML framework integrations (PyTorch, Hugging Face Datasets)."""

from noise.integrations.huggingface import HFAudioAugmenter, augment_hf_dataset
from noise.integrations.torch import AugmentedAudioDataset, TorchAudioTransform

__all__ = [
    "AugmentedAudioDataset",
    "HFAudioAugmenter",
    "TorchAudioTransform",
    "augment_hf_dataset",
]
