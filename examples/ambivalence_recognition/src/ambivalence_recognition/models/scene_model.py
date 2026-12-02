from pathlib import Path

import torch
from torch import nn


SCENE_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
SCENE_FRAMES = 16


class SceneHead(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from mamba_ssm.modules.mamba_simple import Mamba

        cfg = checkpoint["model_cfg"]["model"]
        width = cfg["hidden_dim"]
        self.temporal = nn.Module()
        self.temporal.proj = nn.Sequential(nn.Linear(cfg["input_dim"], width), nn.LayerNorm(width))
        self.temporal.blocks = nn.ModuleList(
            Mamba(
                d_model=width,
                d_state=cfg["mamba_d_state"],
                d_conv=cfg["mamba_d_conv"],
                expand=cfg["mamba_expand"],
            )
            for _ in range(cfg["mamba_layers"])
        )
        self.temporal.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.temporal.blocks)
        self.head = nn.Sequential(
            nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Identity(),
            nn.Linear(width, cfg["out_dim"]),
        )
        self.load_state_dict(checkpoint["model_state"])

    def forward(self, features):
        x = self.temporal.proj(features)
        for block, norm in zip(self.temporal.blocks, self.temporal.norms):
            x = norm(x + block(x))
        return x, self.head(x.mean(dim=1))


def extract_scene_features(frames, checkpoint_path: Path, device: str):
    if len(frames) != SCENE_FRAMES:
        raise ValueError(f"Expected {SCENE_FRAMES} scene frames, decoded {len(frames)}")

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import VideoMAEImageProcessor
    from ambivalence_recognition.models.videomae_v2.modeling_config import VideoMAEv2Config
    from ambivalence_recognition.models.videomae_v2.modeling_videomaev2 import VideoMAEv2

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    head = SceneHead(checkpoint).to(device).eval()
    # Keep the custom backbone's explicit, strict state_dict loading.
    backbone_dir = Path(snapshot_download(
        "OpenGVLab/VideoMAEv2-Base",
        revision="78c337a418cc4adaf7f1ff6c7ba343418393966b", allow_patterns=SCENE_FILES,
    ))
    processor = VideoMAEImageProcessor.from_pretrained(backbone_dir, local_files_only=True)
    config = VideoMAEv2Config.from_pretrained(backbone_dir, local_files_only=True)
    backbone = VideoMAEv2(config)
    backbone.load_state_dict(load_file(str(backbone_dir / "model.safetensors")))
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    backbone = backbone.to(device=device, dtype=dtype).eval().model

    pixels = processor(frames, return_tensors="pt")["pixel_values"]
    pixels = pixels.permute(0, 2, 1, 3, 4).contiguous().to(device=device, dtype=dtype)
    tokens = backbone.patch_embed(pixels)
    tokens = backbone.pos_drop(tokens + backbone.pos_embed.to(tokens))
    for block in backbone.blocks:
        tokens = block(tokens)
    tokens = backbone.fc_norm(tokens).float()
    # Group 14 x 14 spatial patches per temporal tubelet, as in the scene exporter.
    features = tokens.reshape(1, 8, 14 * 14, 768).mean(dim=2)
    return head(features)
