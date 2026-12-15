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
    "oragen.audio.data.agender_audio_datamodule",
    "oragen.fusion.data.agender_multimodal_datamodule",
    "oragen.audio.models.audio_models",
    "oragen.audio.models.audio_sota_model",
    "oragen.image.models.image_models",
    "oragen.fusion.models.fusion_models",
    "oragen.common.losses",
    "oragen.common.metrics",
    "oragen.common.grouping_callback",
    "oragen.inference.preprocessing",
    "oragen.inference.face_detection",
    "oragen.inference.extract_features",
    "oragen.inference.fusion",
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
        inference_config = files("oragen.configs").joinpath("inference.yaml")
    except ModuleNotFoundError:
        inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

    try:
        sample_dir = files("oragen.samples")
    except ModuleNotFoundError:
        sample_dir = Path(__file__).resolve().parents[2] / "samples" / "demo"

    return StudioConfig(
        inference_config=inference_config,
        tasks=[
            TaskSpec(
                id="gender",
                type=TaskType.CLASSIFICATION,
                classes=["female", "male"],
            ),
            TaskSpec(
                id="age",
                type=TaskType.REGRESSION,
                unit="years",
            ),
        ],
        modalities=[
            ModalitySpec(id="audio"),
            ModalitySpec(id="image"),
        ],
        translations={
            "en": {
                "name": "Gender recognition and age estimation",
                "modalities.audio": "Audio",
                "modalities.image": "Image",
                "units.years": "years",
                "units.pre-sigmoid age score": "pre-sigmoid age score",
                "tasks.gender": "Gender",
                "tasks.age": "Age",
                "tasks.gender.classes.female": "Female",
                "tasks.gender.classes.male": "Male",
                "steps.oragen_extract_audio_step": "Extracting audio",
                "steps.oragen_vad_step": "Detecting speech",
                "steps.oragen_face_detection_step": "Detecting faces",
                "steps.oragen_build_windows_step": "Building segments",
                "steps.oragen_extract_audio_features_step": "Extracting audio features",
                "steps.oragen_extract_image_features_step": "Extracting image features",
                "steps.oragen_aggregate_windows_step": "Aggregating predictions",
            },
            "ru": {
                "name": "Распознавание пола и оценивание возраста",
                "modalities.audio": "Аудио",
                "modalities.image": "Изображение",
                "units.years": "лет",
                "units.pre-sigmoid age score": "оценка возраста до сигмоиды",
                "tasks.gender": "Пол",
                "tasks.age": "Возраст",
                "tasks.gender.classes.female": "Женский",
                "tasks.gender.classes.male": "Мужской",
                "steps.oragen_extract_audio_step": "Извлечение аудио",
                "steps.oragen_vad_step": "Детекция речи",
                "steps.oragen_face_detection_step": "Детекция лиц",
                "steps.oragen_build_windows_step": "Формирование сегментов",
                "steps.oragen_extract_audio_features_step": "Извлечение акустических признаков",
                "steps.oragen_extract_image_features_step": "Извлечение визуальных признаков",
                "steps.oragen_aggregate_windows_step": "Агрегация предсказаний",
            },
        },
        samples=[
            SampleSpec(
                Path(video.name).stem,
                video,
                sample_dir.joinpath(Path(video.name).with_suffix(".jpg").name),
            )
            for video in sorted(sample_dir.iterdir(), key=lambda resource: resource.name)
            if Path(video.name).suffix in {".mp4", ".mov"} and video.is_file()
        ],
    )
