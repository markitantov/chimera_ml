"""Packaged inference task metadata; no model imports."""

from importlib.resources import files
from pathlib import Path

from chimera_ml.studio import ModalitySpec, StudioConfig, TaskSpec, TaskType

try:
    inference_config = files("oragen.configs").joinpath("inference.yaml")
except ModuleNotFoundError:
    inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

STUDIO_CONFIG = StudioConfig(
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
        },
        "ru": {
            "name": "ORAGEN — Возраст и пол",
            "tasks.gender": "Пол",
            "tasks.age": "Возраст",
            "tasks.gender.classes.female": "Женский",
            "tasks.gender.classes.male": "Мужской",
        },
    },
)
