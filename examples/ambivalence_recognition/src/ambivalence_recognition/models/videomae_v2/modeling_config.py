"""Configuration class for the pinned VideoMAEv2 implementation."""

from transformers.configuration_utils import PretrainedConfig


class VideoMAEv2Config(PretrainedConfig):
    """Hugging Face configuration marker used by the local VideoMAEv2 model."""

    model_type = "VideoMAEv2_Base"
