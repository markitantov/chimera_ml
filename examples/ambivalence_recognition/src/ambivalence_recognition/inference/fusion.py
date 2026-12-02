"""Adapt the unchanged fusion model to Batch, ModelOutput and the XAI callback."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS, MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceContext
from chimera_ml.models.base import BaseModel
from chimera_ml.models.utils import get_modality_validity

from ambivalence_recognition.inference.utils import resolve_checkpoint_path

MODALITIES = ("audio", "text", "face", "scene")
CLASS_NAMES = ("Absence", "Presence")


class FusionModel(BaseModel):
    """Batch adapter; all model computations remain in the original FusionModel."""

    def __init__(self, checkpoint: dict[str, Any]):
        super().__init__()
        from ambivalence_recognition.models.fusion_model import FusionModel as ReferenceFusionModel

        if tuple(checkpoint["config"]["modalities"]["active"]) != MODALITIES:
            raise ValueError(f"Expected four-modality checkpoint in order {MODALITIES}.")

        if checkpoint["config"]["model"]["input_type"] != "emb+logits":
            raise ValueError("Four-modality checkpoint requires input_type='emb+logits'.")

        self.reference = ReferenceFusionModel(checkpoint)
        self.emb_dims = self.reference.emb_dims

    def forward(self, batch: Batch) -> ModelOutput:
        """Unpack statistics/logits and pass canonical availability to the original model."""
        if not batch.inputs:
            raise ValueError("Fusion requires a batch-aligned input tensor, even when all modalities are masked.")

        unknown = set(batch.inputs) - set(MODALITIES)
        if unknown:
            raise ValueError(f"Unknown modalities: {sorted(unknown)}.")

        reference = next(iter(batch.inputs.values()))
        if reference.ndim != 2:
            raise ValueError(f"Expected packed inputs [B, 4*D+2], got {tuple(reference.shape)}.")

        embeddings, logits, present = {}, {}, {}
        for name in MODALITIES:
            values = batch.inputs.get(name)
            if values is None:
                values = reference.new_zeros(reference.shape[0], self.emb_dims[name] + 2)
                available = torch.zeros(reference.shape[0], dtype=torch.bool, device=reference.device)
            else:
                expected = (reference.shape[0], self.emb_dims[name] + 2)
                if tuple(values.shape) != expected:
                    raise ValueError(
                        f"Expected '{name}' packed statistics/logits {expected}, got {tuple(values.shape)}."
                    )

                mask = batch.get_masks(f"{name}_mask")
                if mask is not None and tuple(mask.shape) != (reference.shape[0],):
                    raise ValueError(f"Expected '{name}_mask' shape [B], got {tuple(mask.shape)}.")

                available = get_modality_validity(batch, name)
                values = values.masked_fill(~available.unsqueeze(-1), 0)

            embeddings[name], logits[name] = values[:, :-2], values[:, -2:]
            present[name] = available

        return ModelOutput(preds=self.reference(embeddings, logits, present))


@dataclass
class FusionStep:
    """Publish one video prediction and expose the standard XAI callback."""

    on_prediction: Callable[[Any, Batch, ModelOutput], None] | None = field(default=None, init=False, repr=False)

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        from ambivalence_recognition.inference.utils import StageTimings
        from ambivalence_recognition.models.fusion_model import summarize_temporal

        timings = StageTimings(ctx.device)
        with timings.measure("Fusion and XAI" if self.on_prediction else "Fusion"):
            checkpoint = torch.load(resolve_checkpoint_path(ctx, "fusion"), map_location="cpu", weights_only=True)
            model = FusionModel(checkpoint).to(ctx.device).eval()
            inputs, masks, availability, shapes = {}, {}, {}, {}
            for name in MODALITIES:
                signal = ctx.get_artifact(f"ambivalence_recognition_{name}")
                available = False
                if signal is not None:
                    temporal, scores = signal
                    if temporal.ndim != 3 or temporal.shape[0] != 1 or scores.shape != (1, 2):
                        raise ValueError(f"Invalid {name} signal: expected [1, T, D] and [1, 2].")

                    available = temporal.shape[1] > 0

                availability[name] = available
                if available:
                    inputs[name] = torch.cat((summarize_temporal(temporal), scores), dim=-1).to(ctx.device)
                    shapes[name] = {"temporal": list(temporal.shape), "logits": list(scores.shape)}
                else:
                    inputs[name] = torch.zeros(1, model.emb_dims[name] + 2, device=ctx.device)
                    shapes[name] = None

                masks[f"{name}_mask"] = torch.tensor([available], device=ctx.device)

            batch = Batch(inputs=inputs, targets=None, masks=masks, meta={"sample_ids": ["video-0"]})
            output = model(batch)
            if self.on_prediction is not None:
                self.on_prediction(model, batch, output)

            probabilities = output.preds.softmax(dim=-1)[0].cpu().tolist()
            label = int(output.preds[0].argmax())
            prediction = {
                "label": CLASS_NAMES[label],
                "class_index": label,
                "probabilities": dict(zip(CLASS_NAMES, probabilities, strict=True)),
            }
            ctx.predictions = {
                "ambivalence": prediction,
                "prediction_scope": "video-level prediction",
                "sample_id": "video-0",
                "modalities": availability,
                "transcript": ctx.get_artifact("transcription", ctx.get_artifact("ambivalence_recognition_transcript")),
            }
            ctx.set_artifact("ambivalence_recognition_logits", output.preds.cpu().tolist())
            ctx.set_artifact("ambivalence_recognition_shapes", shapes)
            duration = ctx.get_artifact("ambivalence_recognition_duration")
            if duration is not None:
                ctx.set_artifact(
                    "fusion_predictions",
                    [
                        {
                            "sample_id": "video-0",
                            "start_sec": 0.0,
                            "end_sec": duration,
                            "video-level prediction": prediction,
                        }
                    ],
                )

        # Reuse the reference profiler; branch times overlap in parallel mode.
        timings.steps = [
            item
            for name in ("audio_extraction", "transcription", "face", "scene", "audio", "text")
            for item in ctx.get_artifact(f"ambivalence_recognition_{name}_timings", [])
        ] + timings.steps
        timings.started_at = ctx.get_artifact("ambivalence_recognition_started_at", timings.started_at)
        timings.report_summary(duration)
        total = perf_counter() - timings.started_at
        ctx.set_artifact(
            "ambivalence_recognition_profile",
            {
                "total_seconds": total,
                "total_rtf": total / duration if duration else None,
                "stages": timings.steps,
                "duration_seconds": duration,
            },
        )
        ctx.set_artifact("ambivalence_recognition_audio_samples", np.empty(0, dtype=np.float32))
        return ctx


@MODELS.register("fusion_model")
def fusion_model(checkpoint_path: str) -> FusionModel:
    """Load the original checkpoint strictly and wrap it with the Batch contract."""
    return FusionModel(torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True))


@INFERENCE_STEPS.register("ambivalence_recognition_fusion_step")
def fusion_step(**params: Any) -> FusionStep:
    """Create the callback-capable fusion inference step."""
    return FusionStep(**params)
