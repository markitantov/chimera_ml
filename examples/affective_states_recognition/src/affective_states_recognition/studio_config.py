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
)
