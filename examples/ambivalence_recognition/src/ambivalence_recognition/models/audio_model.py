from pathlib import Path

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn
from torch.nn import functional as F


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


class AudioModel(BaseModel):
    def __init__(self):
        super().__init__()
        hidden = 256
        self.input_proj = nn.Sequential(nn.Linear(1024, hidden), nn.LayerNorm(hidden))
        self.encoder = nn.Sequential(BiMambaBlock())
        self.frame_head = nn.Linear(hidden, 1)
        self.video_head = nn.Sequential(
            nn.LayerNorm(2 * hidden + 6),
            nn.Identity(),
            nn.Linear(2 * hidden + 6, hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, 2),
        )

    def forward(self, batch: Batch) -> ModelOutput:
        features = batch.inputs.get("audio_features")
        if features is None:
            raise ValueError("AudioModel requires 'audio_features' in Batch.inputs.")
        
        if features.ndim != 3 or features.shape[-1] != 1024:
            raise ValueError(f"Expected audio_features with shape [batch, time, 1024], got {tuple(features.shape)}")

        temporal = self.encoder(self.input_proj(features))
        probabilities = self.frame_head(temporal).squeeze(-1).sigmoid()
        fractions = [(probabilities >= q).to(probabilities.dtype).mean(dim=1, keepdim=True) for q in (0.3, 0.5, 0.7)]
        pooled = torch.cat(
            (
                temporal.mean(dim=1),
                temporal.amax(dim=1),
                probabilities.mean(dim=1, keepdim=True),
                probabilities.amax(dim=1, keepdim=True),
                probabilities.topk(min(5, probabilities.shape[1]), dim=1).values.mean(dim=1, keepdim=True),
                *fractions,
            ),
            dim=1,
        )
        
        return ModelOutput(
            preds=self.video_head(pooled),
            aux={"temporal_features": temporal, "frame_probabilities": probabilities},
        )


class AudioFeatureExtractor:
    """Extract wav2vec2 features and apply the fine-tuned audio classifier."""

    def __init__(self, checkpoint_path: Path, device: str | torch.device) -> None:
        from transformers import AutoModel

        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model = AudioModel()
        self.model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
        self.model.to(self.device).eval()
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.wav2vec = (
            AutoModel.from_pretrained(
                "facebook/wav2vec2-large-robust",
                revision="2493a2c576276145c3e066d9243b0e391fab673a",
                use_safetensors=False,
                weights_only=True,
            )
            .to(self.device, dtype=dtype)
            .eval()
        )
        self.dtype = dtype

    @torch.inference_mode()
    def __call__(self, samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        waveform = (samples.detach().to(dtype=torch.float32) * 32768).round().clamp(-32768, 32767) / 32768
        if waveform.numel() > 1 and torch.any(waveform):
            waveform = (waveform - waveform.mean()) / waveform.std().clamp_min(1e-5)
        
        waveform = F.pad(waveform, (0, max(0, 400 - waveform.numel())))
        hidden = (
            self.wav2vec(
                waveform[None].to(self.device, self.dtype),
                output_hidden_states=True,
            )
            .hidden_states[10]
            .float()
        )
        hidden = F.pad(hidden, (0, 0, 0, hidden.shape[1] % 2))
        hidden = hidden.reshape(1, -1, 2, hidden.shape[-1]).mean(dim=2)
        output = self.model(Batch(inputs={"audio_features": hidden}, targets=None))
        return output.aux["temporal_features"].cpu(), output.preds.cpu()
