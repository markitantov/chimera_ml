"""Checkpoint-compatible TOMAR scene model and VideoMAEv2 extractor."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn

SCENE_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
SCENE_FRAMES = 16


class SceneModel(BaseModel):
    """TOMAR temporal Mamba scene classifier."""

    def __init__(self, checkpoint: dict[str, Any]) -> None:
        super().__init__()
        from mamba_ssm.modules.mamba_simple import Mamba

        config = checkpoint["model_cfg"]["model"]
        width = config["hidden_dim"]
        self.temporal = nn.Module()
        self.temporal.proj = nn.Sequential(nn.Linear(config["input_dim"], width), nn.LayerNorm(width))
        self.temporal.blocks = nn.ModuleList(
            Mamba(
                d_model=width,
                d_state=config["mamba_d_state"],
                d_conv=config["mamba_d_conv"],
                expand=config["mamba_expand"],
            )
            for _ in range(config["mamba_layers"])
        )
        self.temporal.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.temporal.blocks)
        self.head = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(width, config["out_dim"]),
        )
        self.load_state_dict(checkpoint["model_state"], strict=True)

    def forward(self, batch: Batch) -> ModelOutput:
        features = batch.inputs.get("scene_features")
        if features is None:
            raise ValueError("SceneModel requires 'scene_features' in Batch.inputs.")
        if features.ndim != 3 or features.shape[-1] != self.temporal.proj[0].in_features:
            raise ValueError(
                f"Expected scene_features with shape [batch, time, {self.temporal.proj[0].in_features}], "
                f"got {tuple(features.shape)}"
            )
        temporal = self.temporal.proj(features)
        for block, norm in zip(self.temporal.blocks, self.temporal.norms, strict=True):
            temporal = norm(temporal + block(temporal))
        return ModelOutput(
            preds=self.head(temporal.mean(dim=1)),
            aux={"temporal_features": temporal},
        )


class SceneFeatureExtractor:
    """Prepare VideoMAEv2 tokens and run the TOMAR scene model."""

    def __init__(self, checkpoint_path: Path, device: str | torch.device) -> None:
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import VideoMAEImageProcessor

        from ambivalence_recognition.models.videomae_v2.modeling_config import VideoMAEv2Config
        from ambivalence_recognition.models.videomae_v2.modeling_videomaev2 import VideoMAEv2

        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model = SceneModel(checkpoint).to(self.device).eval()
        backbone_dir = Path(
            snapshot_download(
                "OpenGVLab/VideoMAEv2-Base",
                revision="78c337a418cc4adaf7f1ff6c7ba343418393966b",
                allow_patterns=SCENE_FILES,
            )
        )
        self.processor = VideoMAEImageProcessor.from_pretrained(backbone_dir, local_files_only=True)
        config = VideoMAEv2Config.from_pretrained(backbone_dir, local_files_only=True)
        backbone = VideoMAEv2(config)
        backbone.load_state_dict(load_file(str(backbone_dir / "model.safetensors")), strict=True)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.backbone = backbone.to(device=self.device, dtype=dtype).eval().model
        self.dtype = dtype

    @torch.inference_mode()
    def __call__(self, frames: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(frames) != SCENE_FRAMES:
            raise ValueError(f"Expected {SCENE_FRAMES} scene frames, decoded {len(frames)}")
        pixels = self.processor(frames, return_tensors="pt")["pixel_values"]
        pixels = pixels.permute(0, 2, 1, 3, 4).contiguous().to(device=self.device, dtype=self.dtype)
        tokens = self.backbone.patch_embed(pixels)
        tokens = self.backbone.pos_drop(tokens + self.backbone.pos_embed.to(tokens))
        for block in self.backbone.blocks:
            tokens = block(tokens)
        tokens = self.backbone.fc_norm(tokens).float()
        features = tokens.reshape(1, 8, 14 * 14, 768).mean(dim=2)
        output = self.model(Batch(inputs={"scene_features": features}, targets=None))
        return output.aux["temporal_features"].cpu(), output.preds.cpu()
