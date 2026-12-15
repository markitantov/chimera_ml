from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext
from oragen.common.utils import FeaturesType, find_intersections, slice_audio
from oragen.fusion.data.feature_extractors import AudioFeatureExtractor, ImageFeatureExtractor
from oragen.inference.utils import resolve_checkpoint_path


@dataclass
class BuildWindowsStep:
    sample_rate: int = 16000
    win_max_length: float = 4.0
    win_shift: float = 2.0
    win_min_length: float = 1.0
    fps: float = 1.0

    def run(self, ctx: InferenceContext) -> InferenceContext:
        audio_num_samples = int(ctx.get_artifact("audio_num_samples", 0))
        self.sample_rate = int(ctx.get_artifact("audio_sample_rate"))
        self.fps = float(ctx.get_artifact("fps"))
        ctx.set_artifact("win_max_length", self.win_max_length)
        vad_segments = list(ctx.get_artifact("vad_segments", []))
        faces = list(ctx.get_artifact("faces", []))

        windows = slice_audio(
            start_time=0,
            end_time=audio_num_samples,
            win_max_length=int(self.win_max_length * self.sample_rate),
            win_shift=int(self.win_shift * self.sample_rate),
            win_min_length=int(self.win_min_length * self.sample_rate),
        )

        prepared_windows: list[dict[str, Any]] = []
        slot_count = max(round(self.win_max_length * self.fps), 1)
        slot_duration_sec = 1.0 / self.fps

        for index, window in enumerate(windows):
            start_sample = int(window["start"])
            end_sample = int(window["end"])
            start_sec = float(start_sample) / self.sample_rate
            end_sec = float(end_sample) / self.sample_rate

            speech_segments = find_intersections([window], vad_segments)
            window_faces = [item for item in faces if start_sec <= float(item["timestamp"]) < end_sec]
            face_slots: list[Image.Image | None] = [None] * slot_count

            for face in window_faces:
                rel_sec = float(face["timestamp"]) - start_sec
                slot_index = int(rel_sec // slot_duration_sec)
                if 0 <= slot_index < slot_count and face_slots[slot_index] is None:
                    face_slots[slot_index] = face["crop_image"]

            prepared_windows.append(
                {
                    "index": index,
                    "sample_id": str(window.get("sample_id", index)),
                    "start": start_sample,
                    "end": end_sample,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "has_speech": bool(speech_segments),
                    "speech_segments": speech_segments,
                    "face_slots": face_slots,
                }
            )

        ctx.set_artifact("windows", prepared_windows)
        return ctx


@dataclass
class ExtractAudioFeaturesStep:
    sample_rate: int = 16000
    win_max_length: float = 4.0
    features_type: FeaturesType = FeaturesType.INTERMEDIATE
    gender_class_names: list[str] = field(default_factory=lambda: ["female", "male"])

    _zero_audio_features: torch.Tensor | None = field(default=None, init=False, repr=False)
    _audio_extractor: AudioFeatureExtractor | None = field(default=None, init=False, repr=False)
    _resource_key: tuple[str, int, int] | None = field(default=None, init=False, repr=False)

    def run(self, ctx: InferenceContext) -> InferenceContext:
        self.sample_rate = int(ctx.get_artifact("audio_sample_rate"))
        self.win_max_length = int(ctx.get_artifact("win_max_length"))
        audio_waveform = ctx.get_artifact("audio_waveform")
        if audio_waveform is None:
            raise ValueError("Expected 'audio_waveform' artifact from extract_audio_step.")

        try:
            self._init_extractor(ctx)
            features: list[dict[str, Any]] = []
            for window in ctx.get_artifact("windows", []):
                wave = audio_waveform[int(window["start"]) : int(window["end"])]
                audio_features = (
                    self._audio_extractor(wave) if bool(window["has_speech"]) else self._zero_audio_features.clone()
                )
                features.append(
                    {
                        "index": int(window["index"]),
                        "start_sec": float(window["start_sec"]),
                        "end_sec": float(window["end_sec"]),
                        "sample_id": str(window.get("sample_id", window["index"])),
                        "audio": audio_features,
                        "has_speech": bool(window["has_speech"]),
                        "features_type": int(self.features_type),
                        "gender_class_names": list(self.gender_class_names),
                    }
                )

            ctx.set_artifact("audio_features", features)
            return ctx
        except BaseException:
            self.release_resources()
            raise

    def _init_extractor(self, ctx: InferenceContext) -> None:
        key = (str(ctx.device), self.sample_rate, self.win_max_length)
        if self._resource_key == key:
            return

        self.release_resources()
        audio_checkpoint_path = resolve_checkpoint_path(ctx, checkpoint_key="audio")

        self._audio_extractor = AudioFeatureExtractor(
            hf_model_name="facebook/wav2vec2-large-robust",
            checkpoint_path=audio_checkpoint_path,
            features_type=self.features_type,
            sr=self.sample_rate,
            win_max_length=self.win_max_length,
            gender_num_classes=len(self.gender_class_names),
            device=ctx.device,
        )

        dummy_wave = torch.zeros(self.sample_rate * self.win_max_length, dtype=torch.float32)
        self._zero_audio_features = torch.zeros_like(self._audio_extractor(dummy_wave))
        self._resource_key = key

    def release_resources(self) -> None:
        self._audio_extractor = None
        self._zero_audio_features = None
        self._resource_key = None


@dataclass
class ExtractImageFeaturesStep:
    win_max_length: float = 4.0
    features_type: FeaturesType = FeaturesType.INTERMEDIATE
    _image_extractor: ImageFeatureExtractor | None = field(default=None, init=False, repr=False)
    _zero_image_features: torch.Tensor | None = field(default=None, init=False, repr=False)
    _resource_key: tuple[str, int] | None = field(default=None, init=False, repr=False)

    def run(self, ctx: InferenceContext) -> InferenceContext:
        self.win_max_length = int(ctx.get_artifact("win_max_length"))
        try:
            self._init_extractor(ctx)
            features: list[dict[str, Any]] = []
            for window in ctx.get_artifact("windows", []):
                image_features = self._zero_image_features.clone()
                present_slots = [
                    (slot_index, image) for slot_index, image in enumerate(window["face_slots"]) if image is not None
                ]
                if present_slots:
                    slot_indices = [slot_index for slot_index, _ in present_slots]
                    slot_images = [image for _, image in present_slots]
                    slot_features = self._image_extractor(slot_images)[: len(slot_indices)]
                    image_features[slot_indices] = slot_features

                features.append(
                    {
                        "index": int(window["index"]),
                        "start_sec": float(window["start_sec"]),
                        "end_sec": float(window["end_sec"]),
                        "sample_id": str(window.get("sample_id", window["index"])),
                        "image": image_features,
                        "num_faces": sum(image is not None for image in window["face_slots"]),
                        "num_frames": len(window["face_slots"]),
                        "features_type": int(self.features_type),
                    }
                )

            ctx.set_artifact("image_features", features)
            return ctx
        except BaseException:
            self.release_resources()
            raise

    def _init_extractor(self, ctx: InferenceContext) -> None:
        key = (str(ctx.device), self.win_max_length)
        if self._resource_key == key:
            return

        self.release_resources()
        image_checkpoint_path = resolve_checkpoint_path(ctx, checkpoint_key="image")
        self._image_extractor = ImageFeatureExtractor(
            hf_model_name="nateraw/vit-age-classifier",
            checkpoint_path=image_checkpoint_path,
            features_type=self.features_type,
            win_max_length=int(self.win_max_length),
            device=ctx.device,
        )
        dummy_image = Image.new("RGB", (224, 224), color=0)
        self._zero_image_features = torch.zeros_like(self._image_extractor([dummy_image]))
        self._resource_key = key

    def release_resources(self) -> None:
        self._image_extractor = None
        self._zero_image_features = None
        self._resource_key = None


@INFERENCE_STEPS.register("oragen_build_windows_step")
def build_windows_step(**params: Any) -> BuildWindowsStep:
    return BuildWindowsStep(**params)


@INFERENCE_STEPS.register("oragen_extract_audio_features_step")
def extract_audio_features_step(**params: Any) -> ExtractAudioFeaturesStep:
    return ExtractAudioFeaturesStep(**params)


@INFERENCE_STEPS.register("oragen_extract_image_features_step")
def extract_image_features_step(**params: Any) -> ExtractImageFeaturesStep:
    return ExtractImageFeaturesStep(**params)
