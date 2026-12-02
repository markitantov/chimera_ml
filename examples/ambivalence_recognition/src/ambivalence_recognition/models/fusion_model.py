import torch
from torch import nn

from ambivalence_recognition.inference.utils import require_file


FUSION_WEIGHTS = {
    3: "best_multimodal_model_three_modalities.pt",
    4: "best_multimodal_model_four_modalities.pt",
}


class FusionModel(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        cfg = checkpoint["config"]["model"]
        self.emb_dims = checkpoint["emb_dims"]
        self.modalities = checkpoint["config"]["modalities"]["active"]
        self.input_type = cfg["input_type"]
        dim, hidden = cfg["d_model"], cfg["hidden_dim"]
        self.proj = nn.ModuleDict()
        self.delta = nn.ModuleDict()
        self.gate = nn.ModuleDict()
        for modality in self.modalities:
            projector = nn.Module()
            projector.proj = nn.Sequential(
                nn.Linear(self.emb_dims[modality] + 2, dim), nn.LayerNorm(dim), nn.GELU(),
            )
            self.proj[modality] = projector
            if modality != "text":
                self.delta[modality] = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
                self.gate[modality] = nn.Sequential(
                    nn.Linear(2 * dim, hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, 1),
                )
        self.fuse_norm = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, 2),
        )
        self.load_state_dict(checkpoint["model"])

    def forward(self, embeddings, logits, present):
        scores = logits
        if self.input_type == "emb+prob":
            scores = {
                m: logits[m].softmax(dim=-1) * present[m].unsqueeze(-1) for m in self.modalities
            }
        tokens = {
            m: self.proj[m].proj(torch.cat((embeddings[m], scores[m]), dim=-1)) for m in self.modalities
        }
        base = tokens["text"] * present["text"].unsqueeze(-1)
        fused = base
        for m in self.delta:
            gate = torch.sigmoid(self.gate[m](torch.cat((base, tokens[m]), dim=-1)))
            fused = fused + gate * present[m].unsqueeze(-1) * self.delta[m](tokens[m])
        return self.classifier(self.fuse_norm(fused))


def summarize_temporal(temporal: torch.Tensor) -> torch.Tensor:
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


def multimodal_probabilities(fusion, device, signals):
    embeddings = {m: torch.zeros(1, fusion.emb_dims[m], device=device) for m in fusion.modalities}
    logits = {m: torch.zeros(1, 2, device=device) for m in fusion.modalities}
    present = {m: torch.zeros(1, dtype=torch.bool, device=device) for m in fusion.modalities}
    for modality, (temporal, scores) in signals.items():
        embedding = summarize_temporal(temporal)
        if embedding.shape != embeddings[modality].shape or scores.shape != logits[modality].shape:
            raise ValueError(f"Unexpected feature or logit shape for {modality}: {embedding.shape}, {scores.shape}")
        embeddings[modality] = embedding
        logits[modality] = scores
        present[modality].fill_(True)
    return fusion(embeddings, logits, present).softmax(dim=-1)[0]



def load_fusion(weights, modality_count, device):
    path = require_file(weights / FUSION_WEIGHTS[modality_count])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return FusionModel(checkpoint).to(device).eval()
