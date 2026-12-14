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

from ambivalence_recognition.inference.segments import SEGMENTS
from ambivalence_recognition.inference.utils import StageTimings, resolve_checkpoint_path
from ambivalence_recognition.models.fusion_model import MODALITIES, FusionModel, summarize_temporal

CLASS_NAMES = ("Absence", "Presence")


def format_prediction(probabilities: torch.Tensor) -> dict[str, Any]:
    """Serialize a binary probability vector without rounding."""
    label = int(probabilities.argmax())
    return {
        "label": CLASS_NAMES[label],
        "class_index": label,
        "probabilities": dict(zip(CLASS_NAMES, probabilities.tolist(), strict=True)),
    }


@dataclass
class FusionStep:
    """Publish segment predictions and aggregate their probabilities for the video."""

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
                if self._model is None:
                    self._model = self._load_model(ctx)

                segments = ctx.get_artifact(SEGMENTS)
                segment_text = ctx.get_artifact("ambivalence_recognition_segment_text", {})
                signals = {modality: ctx.get_artifact(f"ambivalence_recognition_{modality}") for modality in MODALITIES}
                results, probabilities, logits, segment_shapes = [], [], [], {}
                for segment in segments or (None,):
                    sample_id = segment.sample_id if segment else "video-0"
                    inputs, masks, availability, shapes = {}, {}, {}, {}
                    for modality, signal in signals.items():
                        if isinstance(signal, dict):
                            signal = signal.get(sample_id)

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
                        raise ValueError(f"Fusion requires at least one available modality signal for {sample_id}.")

                    batch = Batch(inputs=inputs, targets=None, masks=masks, meta={"sample_ids": [sample_id]})
                    output = self._model(batch)
                    if self.on_prediction is not None:
                        self.on_prediction(self._model, batch, output)

                    segment_probabilities = output.preds.softmax(dim=-1)[0].cpu()
                    probabilities.append(segment_probabilities)
                    logits.append(output.preds[0].cpu().tolist())
                    segment_shapes[sample_id] = shapes
                    results.append(
                        {
                            "sample_id": sample_id,
                            "start_sec": segment.start_sec if segment else 0.0,
                            "end_sec": segment.end_sec if segment else duration,
                            "ambivalence": format_prediction(segment_probabilities),
                            "modalities": availability,
                            "transcript": segment_text.get(sample_id, ctx.get_artifact("transcription")),
                        }
                    )

                ctx.predictions = {
                    "ambivalence": format_prediction(torch.stack(probabilities).mean(dim=0)),
                    "output_metadata": {
                        f"ambivalence.{label}": {"task": "ambivalence", "class_id": label.lower()}
                        for label in CLASS_NAMES
                    },
                    "modalities": {
                        modality: any(result["modalities"][modality] for result in results) for modality in MODALITIES
                    },
                    "transcript": ctx.get_artifact("transcription"),
                }
                if len(results) == 1:
                    ctx.predictions["sample_id"] = results[0]["sample_id"]

                if segments is not None:
                    ctx.predictions["segments"] = results
                elif duration is not None:
                    ctx.set_artifact(
                        "fusion_predictions",
                        [{key: results[0][key] for key in ("sample_id", "start_sec", "end_sec", "ambivalence")}],
                    )

                ctx.set_artifact("ambivalence_recognition_logits", logits)
                ctx.set_artifact(
                    "ambivalence_recognition_shapes",
                    next(iter(segment_shapes.values())) if len(results) == 1 else segment_shapes,
                )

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
            return ctx
        except BaseException:
            self.release_resources()
            raise

    def release_resources(self) -> None:
        self._model = None


@INFERENCE_STEPS.register("ambivalence_recognition_fusion_step")
def fusion_step(**params: Any) -> FusionStep:
    """Create the callback-capable fusion inference step."""
    return FusionStep(**params)
