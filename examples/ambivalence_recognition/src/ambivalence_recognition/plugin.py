"""Register example components and expose lightweight Studio metadata."""

import importlib
from importlib.resources import files
from pathlib import Path

_MODULES_TO_REGISTER: tuple[str, ...] = (
    "ambivalence_recognition.models.fusion_model",
    "ambivalence_recognition.inference.preprocessing",
    "ambivalence_recognition.inference.extract_features",
    "ambivalence_recognition.inference.fusion",
)


def register() -> None:
    """Register the example's model and inference steps."""
    for module_name in _MODULES_TO_REGISTER:
        importlib.import_module(module_name)


def __getattr__(name: str) -> object:
    """Resolve Studio metadata on demand, independently of registration."""
    if name != "STUDIO_CONFIG":
        raise AttributeError(name)

    from chimera_ml.studio import ModalitySpec, StudioConfig, TaskSpec, TaskType

    try:
        inference_config = files("ambivalence_recognition.configs").joinpath("inference.yaml")
    except ModuleNotFoundError:
        inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

    config = StudioConfig(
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
                "tasks.ambivalence": "Ambivalence",
                "tasks.ambivalence.classes.absence": "Absence",
                "tasks.ambivalence.classes.presence": "Presence",
                "steps.ambivalence_recognition_extract_audio_step": "Extracting audio",
                "steps.ambivalence_recognition_transcribe_audio_step": "Transcribing speech",
                "steps.ambivalence_recognition_extract_face_features_step": "Extracting facial features",
                "steps.ambivalence_recognition_extract_scene_features_step": "Extracting scene features",
                "steps.ambivalence_recognition_extract_audio_features_step": "Extracting audio features",
                "steps.ambivalence_recognition_extract_text_features_step": "Extracting text features",
            },
            "ru": {
                "name": "Распознавание амбивалентности",
                "tasks.ambivalence": "Амбивалентность",
                "tasks.ambivalence.classes.absence": "Отсутствие",
                "tasks.ambivalence.classes.presence": "Наличие",
                "steps.ambivalence_recognition_extract_audio_step": "Извлечение аудио",
                "steps.ambivalence_recognition_transcribe_audio_step": "Распознавание речи",
                "steps.ambivalence_recognition_extract_face_features_step": "Извлечение признаков лица",
                "steps.ambivalence_recognition_extract_scene_features_step": "Извлечение признаков сцены",
                "steps.ambivalence_recognition_extract_audio_features_step": "Извлечение аудиопризнаков",
                "steps.ambivalence_recognition_extract_text_features_step": "Извлечение текстовых признаков",
            },
        },
    )

    globals()["STUDIO_CONFIG"] = config
    return config
