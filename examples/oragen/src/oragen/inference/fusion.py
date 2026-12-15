from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceContext
from oragen.common.utils import FeaturesType
from oragen.fusion.models.fusion_models import AVModelV3
from oragen.inference.utils import resolve_checkpoint_path


@dataclass
class FusionStep:
    batch_size: int = 8
    features_type: FeaturesType = FeaturesType.INTERMEDIATE
    gender_class_names: list[str] = field(default_factory=lambda: ["female", "male"])
    age_scale: float = 100.0
    _model: Any = field(default=None, init=False, repr=False)
    on_prediction: Callable[[Any, Batch, ModelOutput], None] | None = field(default=None, init=False, repr=False)

    def run(self, ctx: InferenceContext) -> InferenceContext:
        features = self._merge_features(ctx)
        try:
            model = self._load_model(ctx)
            predictions: list[dict[str, Any]] = []

            for offset in range(0, len(features), self.batch_size):
                batch_items = features[offset : offset + self.batch_size]
                batch = Batch(
                    inputs={
                        "audio": torch.stack(
                            [torch.as_tensor(item["audio"], dtype=torch.float32) for item in batch_items]
                        ),
                        "image": torch.stack(
                            [torch.as_tensor(item["image"], dtype=torch.float32) for item in batch_items]
                        ),
                    },
                    targets=None,
                    meta={"sample_ids": [str(item["sample_id"]) for item in batch_items]},
                )
                batch.inputs = {key: value.to(torch.device(ctx.device)) for key, value in batch.inputs.items()}

                with torch.no_grad():
                    model_output = model(batch)

                    if self.on_prediction is not None:
                        self.on_prediction(model, batch, model_output)

                    outputs = model_output.preds.detach().cpu()

                gender_logits = outputs[:, : len(self.gender_class_names)]
                gender_probs = torch.softmax(gender_logits, dim=-1)
                age_values = torch.sigmoid(outputs[:, len(self.gender_class_names)]) * self.age_scale

                for item, probs, age in zip(batch_items, gender_probs, age_values, strict=True):
                    predicted_index = int(torch.argmax(probs).item())
                    predictions.append(
                        {
                            "index": int(item["index"]),
                            "sample_id": str(item["sample_id"]),
                            "start_sec": round(float(item["start_sec"]), 6),
                            "end_sec": round(float(item["end_sec"]), 6),
                            "gender_probs": {
                                class_name: round(float(probs[class_index].item()), 6)
                                for class_index, class_name in enumerate(self.gender_class_names)
                            },
                            "gender_pred_index": predicted_index,
                            "gender_pred_label": self.gender_class_names[predicted_index],
                            "age_pred": round(float(age.item()), 6),
                            "num_faces": int(item["num_faces"]),
                            "num_frames": int(item["num_frames"]),
                        }
                    )

            ctx.set_artifact("window_predictions", predictions)
            return ctx
        except BaseException:
            self.release_resources()
            raise

    def _merge_features(self, ctx: InferenceContext) -> list[dict[str, Any]]:
        audio_features = list(ctx.get_artifact("audio_features", []))
        image_features = list(ctx.get_artifact("image_features", []))
        windows = list(ctx.get_artifact("windows", []))
        expected: dict[int, dict[str, Any]] = {}
        for window in windows:
            index = int(window["index"])
            if index in expected:
                raise ValueError("ORAGEN windows artifact must not contain duplicate window indices.")

            expected[index] = window

        audio_by_index = {int(item["index"]): item for item in audio_features}
        image_by_index = {int(item["index"]): item for item in image_features}
        if len(audio_by_index) != len(audio_features) or len(image_by_index) != len(image_features):
            raise ValueError("ORAGEN feature artifacts must not contain duplicate window indices.")

        if set(audio_by_index) != set(image_by_index):
            raise ValueError("ORAGEN audio and image feature artifacts contain different window indices.")

        if set(audio_by_index) != set(expected):
            raise ValueError("ORAGEN feature artifacts contain unknown or missing window indices.")

        if expected:
            feature_types = {int(audio_by_index[index].get("features_type", self.features_type)) for index in expected}
            feature_types.update(
                int(image_by_index[index].get("features_type", self.features_type)) for index in expected
            )
            if len(feature_types) != 1 or next(iter(feature_types)) != int(self.features_type):
                raise ValueError("ORAGEN audio, image, and fusion features_type values must match.")

            class_names = {
                tuple(audio_by_index[index].get("gender_class_names", self.gender_class_names)) for index in expected
            }
            if len(class_names) != 1:
                raise ValueError("ORAGEN audio feature artifacts must use one gender_class_names configuration.")

            configured_names = next(iter(class_names))
            if list(configured_names) != self.gender_class_names:
                raise ValueError("ORAGEN audio and fusion gender_class_names values must match.")

        merged: list[dict[str, Any]] = []
        for window in windows:
            index = int(window["index"])
            audio_item = audio_by_index[index]
            image_item = image_by_index[index]
            sample_id = str(window.get("sample_id", index))
            for branch_name, branch_item in (("audio", audio_item), ("image", image_item)):
                branch_sample_id = branch_item.get("sample_id")
                if branch_sample_id is not None and str(branch_sample_id) != sample_id:
                    raise ValueError(f"ORAGEN {branch_name} feature window {index} has mismatched sample_id.")

            for key in ("start_sec", "end_sec"):
                if abs(float(audio_item[key]) - float(image_item[key])) > 1e-6:
                    raise ValueError(f"ORAGEN feature artifact window {index} has mismatched {key}.")

                if abs(float(audio_item[key]) - float(window[key])) > 1e-6:
                    raise ValueError(f"ORAGEN feature artifact window {index} does not match windows artifact.")

            merged.append({**window, **audio_item, **image_item, "sample_id": sample_id})

        return merged

    def _load_model(self, ctx: InferenceContext) -> Any:
        if self._model is not None:
            return self._model

        checkpoint_path = resolve_checkpoint_path(
            ctx,
            checkpoint_key="fusion",
        )

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = AVModelV3(features_type=self.features_type)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        model.to(ctx.device)
        model.eval()
        self._model = model

        return model

    def release_resources(self) -> None:
        self._model = None


@dataclass
class AggregateWindowsStep:
    include_windows: bool = True
    include_debug: bool = True

    def run(self, ctx: InferenceContext) -> InferenceContext:
        window_predictions = ctx.get_artifact("window_predictions", [])
        if not window_predictions:
            ctx.set_artifact(
                "predictions",
                {
                    "gender": None,
                    "age": None,
                    "num_windows": 0,
                    "windows": [],
                    "status": "no_predictions",
                },
            )
            return ctx

        first_window = window_predictions[0]
        gender_class_names = list(first_window["gender_probs"].keys())
        mean_gender_probs = {
            class_name: round(
                float(
                    sum(float(item["gender_probs"][class_name]) for item in window_predictions)
                    / len(window_predictions)
                ),
                6,
            )
            for class_name in gender_class_names
        }

        predicted_label = max(mean_gender_probs, key=mean_gender_probs.get)
        predicted_index = gender_class_names.index(predicted_label)
        mean_age = round(sum(float(item["age_pred"]) for item in window_predictions) / len(window_predictions), 6)

        payload: dict[str, Any] = {
            "gender": {
                "label": predicted_label,
                "class_index": predicted_index,
                "probabilities": mean_gender_probs,
            },
            "age": {"value": mean_age, "unit": "years"},
            "output_metadata": {
                **{
                    f"gender_probs.{name}": {
                        "task": "gender",
                        "label": name.capitalize(),
                        "unit": "probability",
                        "semantics": "probability",
                    }
                    for name in gender_class_names
                },
                "age_pred": {"task": "age", "label": "Age", "unit": "years", "semantics": "regression"},
            },
            "num_windows": len(window_predictions),
        }

        if self.include_windows:
            payload["windows"] = window_predictions

        if self.include_debug:
            sample_rate = int(ctx.get_artifact("audio_sample_rate", 16000))
            payload["debug"] = {
                "speech_segments_sec": [
                    {
                        "start_sec": round(float(segment["start"]) / sample_rate, 6),
                        "end_sec": round(float(segment["end"]) / sample_rate, 6),
                    }
                    for segment in ctx.get_artifact("vad_segments", [])
                ],
                "selected_face_track": ctx.get_artifact("selected_face_track"),
            }

        ctx.set_artifact("predictions", payload)
        return ctx


@INFERENCE_STEPS.register("oragen_fusion_step")
def fusion_step(**params: Any) -> FusionStep:
    return FusionStep(**params)


@INFERENCE_STEPS.register("oragen_aggregate_windows_step")
def aggregate_windows_step(**params: Any) -> AggregateWindowsStep:
    return AggregateWindowsStep(**params)
