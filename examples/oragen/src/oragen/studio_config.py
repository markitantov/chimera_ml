"""Packaged inference task metadata; no model imports."""

from importlib.resources import files

INFERENCE_CONFIG = ("ORAGEN — Age & Gender", files("oragen.configs").joinpath("inference.yaml"))
