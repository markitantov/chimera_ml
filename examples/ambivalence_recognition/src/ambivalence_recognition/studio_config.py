"""Packaged inference task metadata; no model imports."""

from importlib.resources import files
from pathlib import Path

from chimera_ml.studio import ModalitySpec, StudioConfig, TaskSpec, TaskType

try:
    inference_config = files("ambivalence_recognition.configs").joinpath("inference.yaml")
except ModuleNotFoundError:
    inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

STUDIO_CONFIG = StudioConfig(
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
        },
        "ru": {
            "name": "Распознавание амбивалентности",
            "tasks.ambivalence": "Амбивалентность",
            "tasks.ambivalence.classes.absence": "Отсутствие",
            "tasks.ambivalence.classes.presence": "Наличие",
        },
    },
)
