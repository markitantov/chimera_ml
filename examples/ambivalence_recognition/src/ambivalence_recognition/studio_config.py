"""Packaged inference task metadata; no model imports."""

from importlib.resources import files
from pathlib import Path

try:
    inference_config = files("ambivalence_recognition.configs").joinpath("inference.yaml")
except ModuleNotFoundError:
    inference_config = Path(__file__).resolve().parents[2] / "configs" / "inference.yaml"

INFERENCE_CONFIG = (
    "Ambivalence Recognition",
    inference_config,
    {
        "display_names": {"ru": "Распознавание амбивалентности"},
        "xai_task_aliases": {"Ambivalence": "ambivalence"},
        "translations": {"ru": {"tasks": {"ambivalence": "Амбивалентность", "Ambivalence": "Амбивалентность"}}},
    },
)
