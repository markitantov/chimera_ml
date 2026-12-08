"""Packaged inference task metadata; no model imports."""

from importlib.resources import files
from pathlib import Path

try:
    inference_config = files("affective_states_recognition.configs").joinpath("inference.yaml")
except ModuleNotFoundError:
    inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

INFERENCE_CONFIG = (
    "Affective States Recognition",
    inference_config,
    {
        "display_names": {"ru": "Распознавание аффективных состояний"},
        "xai_task_aliases": {"Emotion": "emotion", "Sentiment": "sentiment"},
        "translations": {
            "en": {"modalities": {"a_features": "Audio", "v_features": "Video", "t_features": "Text"}},
            "ru": {
                "tasks": {
                    "emotion": "Эмоции",
                    "Emotion": "Эмоции",
                    "sentiment": "Тональность",
                    "Sentiment": "Тональность",
                },
                "modalities": {"a_features": "Аудио", "v_features": "Видео", "t_features": "Текст"},
            },
        },
    },
)
