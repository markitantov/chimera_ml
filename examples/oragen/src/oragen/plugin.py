"""Register example components and expose lightweight Studio metadata."""

from __future__ import annotations

import importlib
import warnings
from importlib.resources import files
from os import getenv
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

    samples = []
    project = Path(__file__).resolve().parents[2]
    sample_dir = project / "samples"
    if (
        getenv("CHIMERA_STUDIO_LOCAL_DEMOS") == "1"
        and (project / "configs" / "inference.yaml").is_file()
        and sample_dir.is_dir()
    ):
        for video in sorted(sample_dir.iterdir()):
            if video.suffix.lower() not in {".mp4", ".mov"} or not video.is_file():
                continue

            preview = video.with_suffix(".jpg")
            samples.append(SampleSpec(video.stem, video, preview if preview.is_file() else None))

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
                "name": "ORAGEN — Age & Gender",
                "tasks.gender": "Gender",
                "tasks.age": "Age",
                "tasks.gender.classes.female": "Female",
                "tasks.gender.classes.male": "Male",
                "steps.oragen_extract_audio_step": "Extracting audio",
                "steps.oragen_vad_step": "Detecting speech",
                "steps.oragen_face_detection_step": "Detecting faces",
                "steps.oragen_build_windows_step": "Building time windows",
                "steps.oragen_extract_audio_features_step": "Extracting audio features",
                "steps.oragen_extract_image_features_step": "Extracting image features",
                "steps.oragen_aggregate_windows_step": "Aggregating predictions",
            },
            "ru": {
                "name": "ORAGEN — Возраст и пол",
                "tasks.gender": "Пол",
                "tasks.age": "Возраст",
                "tasks.gender.classes.female": "Женский",
                "tasks.gender.classes.male": "Мужской",
                "steps.oragen_extract_audio_step": "Извлечение аудио",
                "steps.oragen_vad_step": "Обнаружение речи",
                "steps.oragen_face_detection_step": "Детекция лиц",
                "steps.oragen_build_windows_step": "Формирование временных окон",
                "steps.oragen_extract_audio_features_step": "Извлечение аудиопризнаков",
                "steps.oragen_extract_image_features_step": "Извлечение визуальных признаков",
                "steps.oragen_aggregate_windows_step": "Агрегация предсказаний",
            },
        },
        samples=samples,
    )
