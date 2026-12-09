"""Register example components and expose lightweight Studio metadata."""

from __future__ import annotations

import importlib
import warnings
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chimera_ml.studio import StudioConfig


_MODULES_TO_REGISTER: tuple[str, ...] = (
    "affective_states_recognition.common.emotion_metrics_callback",
    "affective_states_recognition.common.losses",
    "affective_states_recognition.common.metrics",
    "affective_states_recognition.fusion.data.emotion_multimodal_datamodule",
    "affective_states_recognition.fusion.models.fusion_models",
    "affective_states_recognition.inference.preprocessing",
    "affective_states_recognition.inference.face_detection",
    "affective_states_recognition.inference.extract_features",
    "affective_states_recognition.inference.fusion",
)


def register() -> None:
    for module_name in _MODULES_TO_REGISTER:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # Optional runtime dependency is missing (e.g. torchaudio for audio datamodules).
            # Keep plugin registration usable for available components (e.g. fusion pipeline).
            if exc.name in {"torchaudio", "torchvision", "transformers", "pandas"}:
                continue

            warnings.warn(f"Failed to import '{module_name}': {exc}", stacklevel=2)
        except Exception as exc:
            warnings.warn(f"Failed to import '{module_name}': {exc}", stacklevel=2)


def get_studio_config() -> StudioConfig:
    """Build the Studio declaration without importing model modules."""
    from chimera_ml.studio import ModalitySpec, SampleSpec, StudioConfig, TaskSpec, TaskType

    try:
        inference_config = files("affective_states_recognition.configs").joinpath("inference.yaml")
    except ModuleNotFoundError:
        inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

    try:
        sample_dir = files("affective_states_recognition.samples")
    except ModuleNotFoundError:
        sample_dir = Path(__file__).resolve().parents[2] / "samples"

    sample_files = (
        "07_neutral_neutral_cmumosei.mp4",
        "08_happy_positive_cmumosei.mp4",
        "10_anger_negative_cmumosei.mp4",
        "11_disgust_negative_cmumosei.mp4",
        "06_fear_negative_ramas.mov",
    )

    return StudioConfig(
        inference_config=inference_config,
        tasks=[
            TaskSpec(
                id="emotion",
                type=TaskType.CLASSIFICATION,
                classes=[
                    "neutral",
                    "happy",
                    "sad",
                    "anger",
                    "surprise",
                    "disgust",
                    "fear",
                ],
            ),
            TaskSpec(
                id="sentiment",
                type=TaskType.CLASSIFICATION,
                classes=[
                    "negative",
                    "neutral",
                    "positive",
                ],
            ),
        ],
        modalities=[
            ModalitySpec(id="a_features"),
            ModalitySpec(id="v_features"),
            ModalitySpec(id="t_features"),
        ],
        translations={
            "en": {
                "modalities.t_features": "Text",
                "modalities.v_features": "Video",
                "modalities.a_features": "Audio",
                "name": "Affective States Recognition",
                "tasks.emotion": "Emotion",
                "tasks.sentiment": "Sentiment",
                "tasks.emotion.classes.neutral": "Neutral",
                "tasks.emotion.classes.happy": "Happy",
                "tasks.emotion.classes.sad": "Sad",
                "tasks.emotion.classes.anger": "Anger",
                "tasks.emotion.classes.surprise": "Surprise",
                "tasks.emotion.classes.disgust": "Disgust",
                "tasks.emotion.classes.fear": "Fear",
                "tasks.sentiment.classes.negative": "Negative",
                "tasks.sentiment.classes.neutral": "Neutral",
                "tasks.sentiment.classes.positive": "Positive",
                "steps.affective_states_recognition_extract_audio_step": "Extracting audio",
                "steps.affective_states_recognition_vad_step": "Detecting speech",
                "steps.affective_states_recognition_build_segments_step": "Building segments",
                "steps.affective_states_recognition_transcribe_segments_step": "Transcribing speech",
                "steps.affective_states_recognition_face_detection_step": "Detecting faces",
                "steps.affective_states_recognition_extract_features_step": "Extracting multimodal features",
            },
            "ru": {
                "modalities.t_features": "Текст",
                "modalities.v_features": "Видео",
                "modalities.a_features": "Аудио",
                "name": "Распознавание аффективных состояний",
                "tasks.emotion": "Эмоции",
                "tasks.sentiment": "Тональность",
                "tasks.emotion.classes.neutral": "Нейтральность",
                "tasks.emotion.classes.happy": "Радость",
                "tasks.emotion.classes.sad": "Грусть",
                "tasks.emotion.classes.anger": "Гнев",
                "tasks.emotion.classes.surprise": "Удивление",
                "tasks.emotion.classes.disgust": "Отвращение",
                "tasks.emotion.classes.fear": "Страх",
                "tasks.sentiment.classes.negative": "Негативная",
                "tasks.sentiment.classes.neutral": "Нейтральная",
                "tasks.sentiment.classes.positive": "Позитивная",
                "steps.affective_states_recognition_extract_audio_step": "Извлечение аудио",
                "steps.affective_states_recognition_vad_step": "Обнаружение речи",
                "steps.affective_states_recognition_build_segments_step": "Формирование сегментов",
                "steps.affective_states_recognition_transcribe_segments_step": "Распознавание речи",
                "steps.affective_states_recognition_face_detection_step": "Детекция лиц",
                "steps.affective_states_recognition_extract_features_step": "Извлечение мультимодальных признаков",
            },
        },
        samples=[
            SampleSpec(
                Path(filename).stem,
                sample_dir.joinpath(filename),
                sample_dir.joinpath(Path(filename).with_suffix(".jpg").name),
            )
            for filename in sample_files
        ],
    )
