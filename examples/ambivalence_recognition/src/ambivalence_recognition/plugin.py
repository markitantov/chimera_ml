"""Register example components and expose lightweight Studio metadata."""

from __future__ import annotations

import importlib
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chimera_ml.studio import StudioConfig


_MODULES_TO_REGISTER: tuple[str, ...] = (
    "ambivalence_recognition.models.fusion_model",
    "ambivalence_recognition.inference.preprocessing",
    "ambivalence_recognition.inference.segments",
    "ambivalence_recognition.inference.extract_features",
    "ambivalence_recognition.inference.fusion",
)


def register() -> None:
    """Register the example's model and inference steps."""
    for module_name in _MODULES_TO_REGISTER:
        importlib.import_module(module_name)


def get_studio_config() -> StudioConfig:
    """Build the Studio declaration without importing model modules."""
    from chimera_ml.studio import ModalitySpec, SampleSpec, StudioConfig, TaskSpec, TaskType

    try:
        inference_config = files("ambivalence_recognition.configs").joinpath("inference.yaml")
    except ModuleNotFoundError:
        inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

    sample_dir = Path(__file__).resolve().parents[2] / "samples" / "demo"
    sample_files = sorted(sample_dir.iterdir(), key=lambda resource: resource.name) if sample_dir.is_dir() else []

    return StudioConfig(
        inference_config=inference_config,
        tasks=[
            TaskSpec(
                id="ambivalence",
                type=TaskType.CLASSIFICATION,
                classes=["absence", "presence"],
            ),
        ],
        modalities=[
            ModalitySpec(id="face"),
            ModalitySpec(id="scene"),
            ModalitySpec(id="audio"),
            ModalitySpec(id="text"),
        ],
        translations={
            "en": {
                "name": "Ambivalence Recognition",
                "modalities.face": "Face",
                "modalities.scene": "Scene",
                "modalities.audio": "Audio",
                "modalities.text": "Text",
                "tasks.ambivalence": "Ambivalence",
                "tasks.ambivalence.classes.absence": "Absence",
                "tasks.ambivalence.classes.presence": "Presence",
                "steps.ambivalence_recognition_extract_audio_step": "Extracting audio",
                "steps.ambivalence_recognition_build_segments_step": "Planning video segments",
                "steps.ambivalence_recognition_transcribe_audio_step": "Transcribing speech",
                "steps.ambivalence_recognition_extract_face_features_step": "Extracting face and scene features",
                "steps.ambivalence_recognition_extract_audio_features_step": "Extracting audio features",
                "steps.ambivalence_recognition_extract_text_features_step": "Extracting text features",
            },
            "ru": {
                "name": "Распознавание амбивалентности",
                "modalities.face": "Лицо",
                "modalities.scene": "Сцена",
                "modalities.audio": "Аудио",
                "modalities.text": "Текст",
                "tasks.ambivalence": "Амбивалентность",
                "tasks.ambivalence.classes.absence": "Отсутствие",
                "tasks.ambivalence.classes.presence": "Наличие",
                "steps.ambivalence_recognition_extract_audio_step": "Извлечение аудио",
                "steps.ambivalence_recognition_build_segments_step": "Построение сегментов видео",
                "steps.ambivalence_recognition_transcribe_audio_step": "Распознавание речи",
                "steps.ambivalence_recognition_extract_face_features_step": "Извлечение признаков лица и сцены",
                "steps.ambivalence_recognition_extract_audio_features_step": "Извлечение акустических признаков",
                "steps.ambivalence_recognition_extract_text_features_step": "Извлечение текстовых признаков",
            },
        },
        samples=[
            SampleSpec(
                Path(video.name).stem,
                video,
                sample_dir.joinpath(Path(video.name).with_suffix(".jpg").name),
            )
            for video in sample_files
            if Path(video.name).suffix == ".mp4" and video.is_file()
        ],
    )
