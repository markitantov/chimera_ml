from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ambivalence_recognition.inference.utils import cached_hf_model, require_file


class BiMambaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        from mamba_ssm.modules.mamba_simple import Mamba

        self.norm = nn.LayerNorm(256)
        self.forward_mamba = Mamba(d_model=256, d_state=16, d_conv=4, expand=2)
        self.backward_mamba = Mamba(d_model=256, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        y = self.norm(x)
        return x + 0.5 * (self.forward_mamba(y) + self.backward_mamba(y.flip(1)).flip(1))


class AudioModel(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = 256
        self.input_proj = nn.Sequential(nn.Linear(1024, hidden), nn.LayerNorm(hidden))
        self.encoder = nn.Sequential(BiMambaBlock())
        self.frame_head = nn.Linear(hidden, 1)
        self.video_head = nn.Sequential(
            nn.LayerNorm(2 * hidden + 6), nn.Identity(), nn.Linear(2 * hidden + 6, hidden),
            nn.GELU(), nn.Identity(), nn.Linear(hidden, 2),
        )

    def forward(self, features):
        temporal = self.encoder(self.input_proj(features))
        p = self.frame_head(temporal).squeeze(-1).sigmoid()
        fractions = [(p >= q).to(p.dtype).mean(dim=1, keepdim=True) for q in (0.3, 0.5, 0.7)]
        pooled = torch.cat(
            (temporal.mean(dim=1), temporal.amax(dim=1), p.mean(dim=1, keepdim=True),
             p.amax(dim=1, keepdim=True), p.topk(min(5, p.shape[1]), dim=1).values.mean(dim=1, keepdim=True),
             *fractions),
            dim=1,
        )
        return temporal, self.video_head(pooled)


def audio_features(samples: np.ndarray, weights: Path, device: str):
    from transformers import AutoModel

    path = require_file(weights / "a_bimamba_bc2c58ce_24.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = AudioModel().to(device).eval()
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    # Reproduce the PCM16 WAV conversion used by the audio model.
    x = (torch.from_numpy(samples) * 32768).round().clamp(-32768, 32767) / 32768
    if x.numel() > 1 and torch.any(x):
        x = (x - x.mean()) / x.std().clamp_min(1e-5)
    x = F.pad(x, (0, max(0, 400 - x.numel())))
    model_dir = cached_hf_model(
        "facebook/wav2vec2-large-robust", "2493a2c576276145c3e066d9243b0e391fab673a", ("config.json", "pytorch_model.bin"),
    )
    extractor = AutoModel.from_pretrained(
        model_dir, local_files_only=True, weights_only=True,
    ).to(device, dtype=dtype).eval()
    frames = extractor(x[None].to(device, dtype), output_hidden_states=True).hidden_states[10].float()
    del extractor
    frames = F.pad(frames, (0, 0, 0, frames.shape[1] % 2))
    frames = frames.reshape(1, -1, 2, frames.shape[-1]).mean(dim=2)
    return model(frames)
