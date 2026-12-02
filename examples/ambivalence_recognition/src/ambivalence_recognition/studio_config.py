"""Packaged inference task metadata; no model imports."""

from importlib.resources import files

INFERENCE_CONFIG = (
    "Ambivalence Recognition",
    files("ambivalence_recognition.configs").joinpath("inference.yaml"),
)
