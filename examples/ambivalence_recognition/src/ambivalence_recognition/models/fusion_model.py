"""Checkpoint-compatible TOMAR residual fusion model."""

from pathlib import Path
from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from chimera_ml.models.utils import get_modality_validity
from torch import nn

MODALITIES = ("audio", "text", "face", "scene")


class FusionModel(BaseModel):
    """Text-anchored TOMAR fusion with packed modality statistics and logits."""

    def __init__(self, checkpoint: dict[str, Any]) -> None:
        super().__init__()
        config = checkpoint["config"]["model"]
        self.emb_dims = dict(checkpoint["emb_dims"])
        self.modalities = tuple(checkpoint["config"]["modalities"]["active"])
        if self.modalities != MODALITIES:
            raise ValueError(f"Expected four-modality checkpoint in order {MODALITIES}.")
        
        self.input_type = config["input_type"]
        dim, hidden = config["d_model"], config["hidden_dim"]
        self.proj = nn.ModuleDict()
        self.delta = nn.ModuleDict()
        self.gate = nn.ModuleDict()
        for modality in self.modalities:
            projector = nn.Module()
            projector.proj = nn.Sequential(
                nn.Linear(self.emb_dims[modality] + 2, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            self.proj[modality] = projector
            if modality != "text":
                self.delta[modality] = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
                self.gate[modality] = nn.Sequential(
                    nn.Linear(2 * dim, hidden),
                    nn.GELU(),
                    nn.Identity(),
                    nn.Linear(hidden, 1),
                )
        
        self.fuse_norm = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, 2),
        )
        self.load_state_dict(checkpoint["model"], strict=True)

    def forward(self, batch: Batch) -> ModelOutput:
        """Run fusion from one packed `[B, embedding_dim + 2]` tensor per modality."""
        if not batch.inputs:
            raise ValueError("Fusion requires at least one batch-aligned modality input.")
        
        unknown = set(batch.inputs) - set(self.modalities)
        if unknown:
            raise ValueError(f"Unknown modalities: {sorted(unknown)}.")

        reference = next(iter(batch.inputs.values()))
        if reference.ndim != 2:
            raise ValueError(f"Expected packed inputs [B, embedding_dim + 2], got {tuple(reference.shape)}.")
        
        batch_size = reference.shape[0]
        embeddings: dict[str, torch.Tensor] = {}
        logits: dict[str, torch.Tensor] = {}
        present: dict[str, torch.Tensor] = {}
        for modality in self.modalities:
            values = batch.inputs.get(modality)
            expected_width = self.emb_dims[modality] + 2
            if values is None:
                values = reference.new_zeros(batch_size, expected_width)
                available = torch.zeros(batch_size, dtype=torch.bool, device=reference.device)
            else:
                if values.ndim != 2 or values.shape != (batch_size, expected_width):
                    raise ValueError(
                        f"Expected '{modality}' packed features [B, {expected_width}], got {tuple(values.shape)}."
                    )
        
                available = get_modality_validity(batch, modality).to(reference.device)
                values = values.masked_fill(~available.unsqueeze(-1), 0)
        
            embeddings[modality], logits[modality] = values[:, :-2], values[:, -2:]
            present[modality] = available

        scores = logits
        if self.input_type == "emb+prob":
            scores = {
                modality: values.softmax(dim=-1) * present[modality].unsqueeze(-1)
                for modality, values in logits.items()
            }
        elif self.input_type != "emb+logits":
            raise ValueError(f"Unsupported fusion input_type: {self.input_type!r}.")

        tokens = {
            modality: self.proj[modality].proj(torch.cat((embeddings[modality], scores[modality]), dim=-1))
            for modality in self.modalities
        }
        
        text_available = present["text"].unsqueeze(-1)
        base = tokens["text"] * text_available
        fused = base
        for modality in self.delta:
            gate = torch.sigmoid(self.gate[modality](torch.cat((base, tokens[modality]), dim=-1)))
            fused = fused + gate * present[modality].unsqueeze(-1) * self.delta[modality](tokens[modality])

        return ModelOutput(preds=self.classifier(self.fuse_norm(fused)))

    def validate_intervention(
        self, batch: Batch, intervention: Batch, modality: str, ablation_policy: str
    ) -> str | None:
        """Explain why an ablation leaves a sample without any usable signal."""
        del batch, modality, ablation_policy
        if not intervention.inputs:
            return "ablation leaves no available modality signal"

        available = None
        for name in self.modalities:
            if name not in intervention.inputs:
                continue

            current = get_modality_validity(intervention, name)
            available = current if available is None else available | current

        if available is None or not bool(available.all()):
            return "ablation leaves no available modality signal"

        return None


def summarize_temporal(temporal: torch.Tensor) -> torch.Tensor:
    """Aggregate temporal features using the TOMAR statistics contract."""
    delta = temporal[:, 1:] - temporal[:, :-1]
    if delta.shape[1] == 0:
        delta = torch.zeros_like(temporal[:, :1])
    
    return torch.cat(
        (
            temporal.mean(dim=1),
            temporal.std(dim=1, unbiased=False),
            delta.mean(dim=1),
            delta.std(dim=1, unbiased=False),
        ),
        dim=-1,
    )


@MODELS.register("ambivalence_recognition_fusion_model")
def fusion_model(checkpoint_path: str | Path) -> FusionModel:
    """Load a TOMAR fusion checkpoint with strict state-dict validation."""
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True)
    return FusionModel(checkpoint)
