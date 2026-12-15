from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from affective_states_recognition.fusion.models.fusion_models import LabelEncoderMeanSimpleFusion
from affective_states_recognition.inference.utils import resolve_checkpoint_path
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceContext


def classify_logits(logits: torch.Tensor, class_names: list[str]) -> dict[str, Any]:
    probabilities = torch.softmax(logits, dim=-1)
    top_class = int(torch.argmax(probabilities).item())
    return {
        "label": class_names[top_class],
        "class_index": top_class,
        "probabilities": {
            name: round(float(probability), 6) for name, probability in zip(class_names, probabilities, strict=True)
        },
    }


@dataclass
class FusionStep:
    batch_size: int = 8
    emotion_class_names: list[str] = field(
        default_factory=lambda: ["neutral", "happy", "sad", "anger", "surprise", "disgust", "fear"]
    )

    sentiment_class_names: list[str] = field(default_factory=lambda: ["negative", "neutral", "positive"])
    _model: Any = field(default=None, init=False, repr=False)
    _resource_key: tuple[str, tuple[tuple[int, ...], ...]] | None = field(default=None, init=False, repr=False)
    on_prediction: Callable[[Any, Batch, ModelOutput], None] | None = field(default=None, init=False, repr=False)

    def run(self, ctx: InferenceContext) -> InferenceContext:
        features = list(ctx.get_artifact("features", []))
        transcription = str(ctx.get_artifact("transcription", ""))
        if not features:
            ctx.set_artifact(
                "predictions",
                {
                    "emotion": None,
                    "sentiment": None,
                    "text": transcription,
                    "segments": [],
                    "status": "no_predictions",
                },
            )

            return ctx

        video_text_features = ctx.get_artifact("video_text_features")
        if video_text_features is None:
            raise ValueError("video_text_features is required for Affective video-level fusion.")

        model = self._load_model(ctx, features[0])
        segment_predictions: list[dict[str, Any]] = []
        num_emotions = len(self.emotion_class_names)
        num_logits = num_emotions + len(self.sentiment_class_names)

        for offset in range(0, len(features), self.batch_size):
            batch_items = features[offset : offset + self.batch_size]
            batch = Batch(
                inputs={
                    "a_features": torch.stack(
                        [torch.as_tensor(item["a_features"], dtype=torch.float32) for item in batch_items]
                    ),
                    "v_features": torch.stack(
                        [torch.as_tensor(item["v_features"], dtype=torch.float32) for item in batch_items]
                    ),
                    "t_features": torch.stack(
                        [torch.as_tensor(item["t_features"], dtype=torch.float32) for item in batch_items]
                    ),
                },
                targets=None,
                meta={"sample_ids": [str(item["index"]) for item in batch_items]},
            )

            batch.inputs = {key: value.to(torch.device(ctx.device)) for key, value in batch.inputs.items()}

            with torch.no_grad():
                model_output = model(batch)

                if self.on_prediction is not None:
                    self.on_prediction(model, batch, model_output)

                logits_batch = model_output.preds.detach().cpu()

            for item, logits in zip(batch_items, logits_batch, strict=True):
                segment_predictions.append(
                    {
                        "index": int(item["index"]),
                        "sample_id": str(item["index"]),
                        "start_sec": round(float(item["start_sec"]), 6),
                        "end_sec": round(float(item["end_sec"]), 6),
                        "duration_sec": round(float(item["duration_sec"]), 6),
                        "speech_duration_sec": round(float(item["speech_duration_sec"]), 6),
                        "weight": round(float(item["weight"]), 6),
                        "text": str(item["text"]),
                        "has_text": bool(item["has_text"]),
                        "has_speech": bool(item["has_speech"]),
                        "has_faces": bool(item["has_faces"]),
                        "num_windows": int(item["num_windows"]),
                        "emotion": classify_logits(logits[:num_emotions], self.emotion_class_names),
                        "sentiment": classify_logits(logits[num_emotions:num_logits], self.sentiment_class_names),
                    }
                )

        video_inputs = {
            key: torch.stack([torch.as_tensor(item[key], dtype=torch.float32) for item in features]).mean(dim=0)
            for key in ("a_features", "v_features")
        }
        video_inputs["t_features"] = video_text_features
        video_batch = Batch(
            inputs={key: value.unsqueeze(0).to(ctx.device) for key, value in video_inputs.items()}, targets=None
        )
        with torch.no_grad():
            (video_logits,) = model(video_batch).preds.detach().cpu()

        ctx.set_artifact(
            "predictions",
            {
                "emotion": classify_logits(video_logits[:num_emotions], self.emotion_class_names),
                "sentiment": classify_logits(video_logits[num_emotions:num_logits], self.sentiment_class_names),
                "text": transcription,
                "segments": segment_predictions,
            },
        )

        return ctx

    def _load_model(self, ctx: InferenceContext, features: dict[str, torch.Tensor]) -> Any:
        shapes = tuple(tuple(features[name].shape) for name in ("a_features", "v_features", "t_features"))
        key = (str(ctx.device), shapes)
        if self._resource_key == key:
            return self._model

        self.release_resources()
        checkpoint_path = resolve_checkpoint_path(ctx, "lefsa")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = LabelEncoderMeanSimpleFusion(
            a_size=shapes[0],
            v_size=shapes[1],
            t_size=shapes[2],
            out_emo=len(self.emotion_class_names),
            out_sen=len(self.sentiment_class_names),
        )

        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state_dict)
        model.to(ctx.device)
        model.eval()
        self._model = model
        self._resource_key = key

        return model

    def release_resources(self) -> None:
        self._model = None
        self._resource_key = None


@INFERENCE_STEPS.register("affective_states_recognition_fusion_step")
def fusion_step(**params: Any) -> FusionStep:
    return FusionStep(**params)
