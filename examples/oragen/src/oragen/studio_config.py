"""Packaged inference task metadata; no model imports."""

from importlib.resources import files
from pathlib import Path

try:
    inference_config = files("oragen.configs").joinpath("inference.yaml")
except ModuleNotFoundError:
    inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

INFERENCE_CONFIG = (
    "ORAGEN — Age & Gender",
    inference_config,
    {
        "display_names": {"ru": "ORAGEN — Возраст и пол"},
        "translations": {
            "en": {
                "axes": {"Gender": "Gender"},
                "outputs": {"2": "Age before sigmoid \u00d7 100"},
            },
            "ru": {
                "tasks": {"Gender": "Пол", "gender": "Пол", "Age": "Возраст", "age": "Возраст"},
                "axes": {"Gender": "Пол"},
                "outputs": {"2": "Возраст до сигмоиды \u00d7 100", "age_pred": "Возраст"},
                "units": {"pre-sigmoid age score": "оценка возраста до сигмоиды"},
            },
        },
    },
)
