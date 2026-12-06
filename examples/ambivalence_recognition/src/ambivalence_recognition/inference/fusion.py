"""Inference orchestration for TOMAR fusion and the standard XAI callback."""

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceContext

from ambivalence_recognition.inference.utils import StageTimings, resolve_checkpoint_path
from ambivalence_recognition.models.fusion_model import MODALITIES, FusionModel, summarize_temporal

try:
    from resource import RUSAGE_SELF, getrusage
except ImportError:  # pragma: no cover - resource is unavailable on Windows.
    RUSAGE_SELF = None
    getrusage = None

CLASS_NAMES = ("Absence", "Presence")


@dataclass
class FusionStep:
    """Publish one video prediction and expose the standard XAI callback."""

    on_prediction: Callable[[FusionModel, Batch, ModelOutput], None] | None = field(
        default=None, init=False, repr=False
    )
    _model: FusionModel | None = field(default=None, init=False, repr=False)

    def _load_model(self, ctx: InferenceContext) -> FusionModel:
        checkpoint = torch.load(resolve_checkpoint_path(ctx, "fusion"), map_location="cpu", weights_only=True)
        return FusionModel(checkpoint).to(ctx.device).eval()

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        timings = StageTimings(ctx.device)
        duration = ctx.get_artifact("ambivalence_recognition_duration")
        try:
            with timings.measure("Fusion and XAI" if self.on_prediction else "Fusion"):
                self._model = self._load_model(ctx)
                inputs, masks, availability, shapes = {}, {}, {}, {}
                for modality in MODALITIES:
                    signal = ctx.get_artifact(f"ambivalence_recognition_{modality}")
                    available = False
                    if signal is not None:
                        temporal, scores = signal
                        if temporal.ndim != 3 or temporal.shape[0] != 1 or scores.shape != (1, 2):
                            raise ValueError(f"Invalid {modality} signal: expected [1, T, D] and [1, 2].")
                        available = temporal.shape[1] > 0

                    availability[modality] = available
                    if available:
                        inputs[modality] = torch.cat((summarize_temporal(temporal), scores), dim=-1).to(ctx.device)
                        shapes[modality] = {"temporal": list(temporal.shape), "logits": list(scores.shape)}
                    else:
                        inputs[modality] = torch.zeros(1, self._model.emb_dims[modality] + 2, device=ctx.device)
                        shapes[modality] = None
                    masks[f"{modality}_mask"] = torch.tensor([available], device=ctx.device)

                if not any(availability.values()):
                    raise ValueError("Fusion requires at least one available modality signal.")

                batch = Batch(inputs=inputs, targets=None, masks=masks, meta={"sample_ids": ["video-0"]})
                output = self._model(batch)
                if self.on_prediction is not None:
                    self.on_prediction(self._model, batch, output)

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
                    "transcript": ctx.get_artifact("transcription"),
                }
                ctx.set_artifact("ambivalence_recognition_logits", output.preds.cpu().tolist())
                ctx.set_artifact("ambivalence_recognition_shapes", shapes)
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

            timings.steps = [
                item
                for name in ("audio_extraction", "transcription", "face", "scene", "audio", "text")
                for item in ctx.get_artifact(f"ambivalence_recognition_{name}_timings", [])
            ] + timings.steps
            timings.started_at = ctx.get_artifact("ambivalence_recognition_started_at", timings.started_at)
            timings.report_summary(duration)
            total = perf_counter() - timings.started_at
            device = torch.device(ctx.device)
            ctx.set_artifact(
                "ambivalence_recognition_profile",
                {
                    "total_seconds": total,
                    "total_rtf": total / duration if duration else None,
                    "stages": timings.steps,
                    "duration_seconds": duration,
                    "peak_ram_mb": (getrusage(RUSAGE_SELF).ru_maxrss / 1024 if getrusage is not None else None),
                    "peak_vram_mb": (
                        torch.cuda.max_memory_allocated(device) / (1024**2)
                        if device.type == "cuda" and torch.cuda.is_available()
                        else None
                    ),
                },
            )
            return ctx
        finally:
            self._model = None


@INFERENCE_STEPS.register("ambivalence_recognition_fusion_step")
def fusion_step(**params: Any) -> FusionStep:
    """Create the callback-capable fusion inference step."""
    return FusionStep(**params)
