"""Packaged inference task metadata; no model imports."""

from importlib.resources import files
from pathlib import Path

from chimera_ml.studio import ModalitySpec, StudioConfig, TaskSpec, TaskType

try:
    inference_config = files("affective_states_recognition.configs").joinpath("inference.yaml")
except ModuleNotFoundError:
    inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

STUDIO_CONFIG = StudioConfig(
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
        },
    },
)
