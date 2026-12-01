"""Packaged inference task metadata; no model imports."""

from importlib.resources import files

INFERENCE_CONFIG = (
    "Affective States Recognition",
    files("affective_states_recognition.configs").joinpath("inference.yaml"),
)
