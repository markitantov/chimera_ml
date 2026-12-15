from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from affective_states_recognition.feature_extractors.audio_features import AudioFeatureExtractor
from affective_states_recognition.feature_extractors.text_features import TextFeatureExtractor
from affective_states_recognition.feature_extractors.video_features import VideoFeatureExtractor
from affective_states_recognition.inference.utils import LEFSA_INPUT_SECONDS, resolve_checkpoint_path
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext


@dataclass
class ExtractFeaturesStep:
    sample_rate: int = 16000
    video_target_fps: int = 10
    text_max_length: int = 48
    audio_model_name: str = "wav2vec2"
    text_model_name: str = "jinaai"
    video_model_name: str = "emoaffectnet"

    _audio_extractor: Any = field(default=None, init=False, repr=False)
    _text_extractor: Any = field(default=None, init=False, repr=False)
    _video_extractor: Any = field(default=None, init=False, repr=False)

    _zero_audio_features: torch.Tensor | None = field(default=None, init=False, repr=False)
    _zero_text_features: torch.Tensor | None = field(default=None, init=False, repr=False)
    _zero_video_features: torch.Tensor | None = field(default=None, init=False, repr=False)
    _resource_key: tuple[str, int] | None = field(default=None, init=False, repr=False)

    def run(self, ctx: InferenceContext) -> InferenceContext:
        segments = list(ctx.get_artifact("segments", []))
        audio_waveform = ctx.get_artifact("audio_waveform")
        if segments:
            if audio_waveform is None:
                raise ValueError("audio_waveform is required to extract Affective segment features.")

            self.sample_rate = int(ctx.get_artifact("audio_sample_rate"))
            self._init_extractors(ctx)

        faces = list(ctx.get_artifact("faces", []))
        prepared_features: list[dict[str, Any]] = []
        slot_duration = 1.0 / self.video_target_fps

        for segment in segments:
            start = int(segment["start"])
            end = int(segment["end"])
            text = str(segment.get("text", "") or "").strip()
            start_sec = float(segment["start_sec"])
            end_sec = float(segment["end_sec"])
            if not 0 <= start < end <= audio_waveform.numel() or end - start > LEFSA_INPUT_SECONDS * self.sample_rate:
                raise ValueError(
                    f"Invalid Affective segment bounds [{start}, {end}) for {audio_waveform.numel()} samples."
                )

            has_speech = bool(segment.get("speech_segments"))
            audio_features = (
                torch.as_tensor(self._audio_extractor(audio_waveform[start:end].clone()), dtype=torch.float32)
                if has_speech
                else self._zero_audio_features.clone()
            )

            video_features = self._zero_video_features.clone()
            face_slots: list[Image.Image | None] = [None] * video_features.shape[0]
            has_faces = False
            for face in faces:
                timestamp = float(face["timestamp"])
                if not start_sec <= timestamp < end_sec:
                    continue

                has_faces = True
                slot_index = int((timestamp - start_sec) // slot_duration)
                if 0 <= slot_index < len(face_slots) and face_slots[slot_index] is None:
                    face_slots[slot_index] = face["crop_image"]

            present_slots = [(index, image) for index, image in enumerate(face_slots) if image is not None]
            if present_slots:
                extractor = self._video_extractor
                batch = torch.stack([extractor.preprocessor(image) for _, image in present_slots]).to(extractor.device)
                with torch.no_grad():
                    slot_features = extractor.model.extract_features(batch).detach().cpu()

                for feature_index, (slot_index, _) in enumerate(present_slots):
                    video_features[slot_index] = slot_features[feature_index]

            prepared_features.append(
                {
                    "index": int(segment["index"]),
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": float(segment["duration_sec"]),
                    "speech_duration_sec": float(segment["speech_duration_sec"]),
                    "weight": float(segment["weight"]),
                    "text": text,
                    "has_text": bool(text),
                    "has_speech": has_speech,
                    "has_faces": has_faces,
                    "num_windows": 1,
                    "a_features": audio_features,
                    "v_features": video_features,
                    "t_features": torch.as_tensor(self._text_extractor(text), dtype=torch.float32)
                    if text
                    else self._zero_text_features.clone(),
                }
            )

        if prepared_features:
            transcription = str(ctx.get_artifact("transcription", ""))
            video_text_features = (
                torch.as_tensor(self._text_extractor(transcription), dtype=torch.float32)
                if transcription
                else self._zero_text_features.clone()
            )
            ctx.set_artifact("video_text_features", video_text_features)

        ctx.set_artifact("features", prepared_features)
        ctx.set_artifact("faces", [])
        return ctx

    def _init_extractors(self, ctx: InferenceContext) -> None:
        key = (str(ctx.device), self.sample_rate)
        if self._resource_key == key:
            return

        self.release_resources()
        self._audio_extractor = AudioFeatureExtractor(
            sr=self.sample_rate,
            win_max_length=LEFSA_INPUT_SECONDS,
            model_name=self.audio_model_name,
            device=ctx.device,
        )

        self._text_extractor = TextFeatureExtractor(
            max_length=self.text_max_length,
            model_name=self.text_model_name,
            device=ctx.device,
        )

        self._video_extractor = VideoFeatureExtractor(
            win_max_length=LEFSA_INPUT_SECONDS,
            target_fps=self.video_target_fps,
            model_name=self.video_model_name,
            checkpoint_path=resolve_checkpoint_path(ctx, self.video_model_name),
            device=ctx.device,
        )

        self._zero_audio_features = torch.zeros(self._audio_extractor.output_shape, dtype=torch.float32)
        self._zero_text_features = torch.zeros(self._text_extractor.output_shape, dtype=torch.float32)
        self._zero_video_features = torch.zeros(self._video_extractor.output_shape, dtype=torch.float32)
        self._resource_key = key

    def release_resources(self) -> None:
        self._audio_extractor = self._text_extractor = self._video_extractor = None
        self._zero_audio_features = self._zero_text_features = self._zero_video_features = None
        self._resource_key = None


@INFERENCE_STEPS.register("affective_states_recognition_extract_features_step")
def extract_features_step(**params: Any) -> ExtractFeaturesStep:
    return ExtractFeaturesStep(**params)
