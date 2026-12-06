"""Checkpoint-compatible TOMAR face model and feature extractor."""

from collections.abc import Iterable
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import Any

import cv2
import numpy as np
import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from PIL import Image
from torch import nn

from ambivalence_recognition.inference.utils import MODEL_INITIALIZATION_LOCK, report


class FaceEncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, positions: torch.Tensor) -> None:
        super().__init__()
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.feed_forward = nn.Module()
        self.feed_forward.layer_1 = nn.Linear(dim, dim)
        self.feed_forward.layer_2 = nn.Linear(dim, dim)
        self.add_norm_after_attention = nn.Module()
        self.add_norm_after_attention.norm = nn.LayerNorm(dim)
        self.add_norm_after_ff = nn.Module()
        self.add_norm_after_ff.norm = nn.LayerNorm(dim)
        self.positional_encoding = nn.Module()
        self.positional_encoding.register_buffer("pe", torch.empty_like(positions, device="cpu"))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features + self.positional_encoding.pe[: features.size(1)]
        attention, _ = self.self_attention(features, features, features, need_weights=False)
        features = self.add_norm_after_attention.norm(features + attention)
        hidden = nn.functional.gelu(self.feed_forward.layer_1(features))
        return self.add_norm_after_ff.norm(features + self.feed_forward.layer_2(hidden))


class FlowMatchingMLP(nn.Module):
    def __init__(self, x_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + hidden + 1, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, x_dim),
        )

    def forward(self, features: torch.Tensor, condition: torch.Tensor, steps: int) -> torch.Tensor:
        for index in range(steps):
            time = features.new_full((*features.shape[:-1], 1), (index + 0.5) / steps)
            features = features + (1.0 / steps) * self.net(torch.cat((features, condition, time), dim=-1))

        return features


class FaceModel(BaseModel):
    """TOMAR temporal face classifier with the original checkpoint layout."""

    def __init__(self, checkpoint: dict[str, Any]) -> None:
        super().__init__()
        config = checkpoint["config"]["model"]
        hidden = config["hidden_dim"]
        self.temporal = nn.Module()
        self.temporal.proj = nn.Sequential(nn.Linear(config["input_dim"], hidden), nn.LayerNorm(hidden))
        state = checkpoint["model"]
        self.temporal.layers = nn.ModuleList(
            FaceEncoderLayer(hidden, config["num_heads"], state[f"temporal.layers.{index}.positional_encoding.pe"])
            for index in range(config["tr_layers"])
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, config["out_dim"]),
        )
        self.feature_flow = FlowMatchingMLP(hidden, hidden)
        self.head_flow = FlowMatchingMLP(config["out_dim"], hidden)
        self.steps = config["flow_matching_steps"]
        self.load_state_dict(state, strict=True)

    def forward(self, batch: Batch) -> ModelOutput:
        features = batch.inputs.get("face_features")
        if features is None:
            raise ValueError("FaceModel requires 'face_features' in Batch.inputs.")
        if features.ndim != 3 or features.shape[-1] != self.temporal.proj[0].in_features:
            raise ValueError(
                f"Expected face_features with shape [batch, time, {self.temporal.proj[0].in_features}], "
                f"got {tuple(features.shape)}"
            )
        projected = self.temporal.proj(features)
        for layer in self.temporal.layers:
            projected = projected + layer(projected)
        temporal = self.feature_flow(torch.zeros_like(projected), projected, self.steps)
        logits = self.head(temporal.mean(dim=1))
        return ModelOutput(
            preds=self.head_flow(logits, projected.mean(dim=1), self.steps),
            aux={"temporal_features": temporal},
        )


class FaceFeatureExtractor:
    """Extract static face features and run the TOMAR temporal model."""

    def __init__(
        self, detector_path: Path, extractor_path: Path, checkpoint_path: Path, device: str | torch.device
    ) -> None:
        from ultralytics import YOLO

        self.device = torch.device(device)
        self.detector = YOLO(str(detector_path), task="detect")
        self._detector_initialized = False
        self.extractor = torch.jit.load(str(extractor_path), map_location=self.device).eval()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.config = checkpoint["config"]
        self.model = FaceModel(checkpoint).to(self.device).eval()
        self.metrics: dict[str, int] = {
            "frames_processed": 0,
            "frames_with_detected_faces": 0,
            "face_embeddings": 0,
            "final_face_sequence_length": 0,
        }

    def face_crops(self, frames: Iterable[np.ndarray]) -> Iterable[np.ndarray]:
        processed = 0
        detected = 0
        last_report = monotonic()
        config = self.config["data"]
        for frame in frames:
            processed += 1
            lock_context = nullcontext() if self._detector_initialized else MODEL_INITIALIZATION_LOCK
            with lock_context:
                result = self.detector.predict(frame, conf=config["min_face_conf"], device=self.device, verbose=False)[
                    0
                ]
                self._detector_initialized = True
            if len(result.boxes):
                boxes = result.boxes.xyxy
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                x1, y1, x2, y2 = boxes[areas.argmax()].int().tolist()
                height, width = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 > x1 and y2 > y1:
                    detected += 1
                    yield frame[y1:y2, x1:x2]
            now = monotonic()
            if now - last_report >= 5:
                report(f"  Frames processed {processed}, frames with faces {detected}")
                last_report = now
        if processed == 0:
            raise ValueError("Could not decode any of the selected face frames")

        if not hasattr(self, "metrics"):
            self.metrics = {}

        self.metrics["frames_processed"] = processed
        self.metrics["frames_with_detected_faces"] = detected
        report(f"  Video scan complete. Frames processed {processed}, frames with faces {detected}")

    def preprocess_face(self, crop: np.ndarray) -> torch.Tensor:
        size = self.config["data"]["image_size"]
        rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with BytesIO() as buffer:
            rgb.save(buffer, format="JPEG", quality=95)
            buffer.seek(0)
            with Image.open(buffer) as image:
                resized = image.resize((size, size), Image.Resampling.NEAREST)
                bgr = np.array(resized)[:, :, ::-1].copy()
        tensor = torch.from_numpy(bgr).permute(2, 0, 1).float()
        return tensor - tensor.new_tensor([91.4953, 103.8827, 131.0912])[:, None, None]

    @torch.inference_mode()
    def extract_sequence(self, frames: Iterable[np.ndarray]) -> torch.Tensor | None:
        features = []
        images = []
        batch_size = self.config["features"]["batch_size"]
        for crop in self.face_crops(frames):
            images.append(self.preprocess_face(crop))
            if len(images) == batch_size:
                batch = torch.stack(images).to(self.device)
                features.append(self.extractor.extract_features(batch).relu().cpu())
                images.clear()
        if images:
            batch = torch.stack(images).to(self.device)
            features.append(self.extractor.extract_features(batch).relu().cpu())
        if not features:
            return None
        sequence = torch.cat(features)
        self.metrics["face_embeddings"] = len(sequence)
        limit = int(self.config["train"]["frames_per_video"])
        if len(sequence) > limit:
            indices = np.linspace(0, len(sequence) - 1, limit, dtype=np.int64)
            sequence = sequence[indices]
        self.metrics["final_face_sequence_length"] = len(sequence)
        return sequence.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def __call__(self, frames: Iterable[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor] | None:
        sequence = self.extract_sequence(frames)
        if sequence is None:
            return None
        output = self.model(Batch(inputs={"face_features": sequence}, targets=None))
        return output.aux["temporal_features"].cpu(), output.preds.cpu()
