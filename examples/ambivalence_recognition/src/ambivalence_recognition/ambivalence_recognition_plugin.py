"""Register components without importing optional extraction dependencies."""

import importlib

_MODULES_TO_REGISTER: tuple[str, ...] = (
    "ambivalence_recognition.models.fusion_model",
    "ambivalence_recognition.inference.preprocessing",
    "ambivalence_recognition.inference.extract_features",
    "ambivalence_recognition.inference.fusion",
)


def register() -> None:
    """Register the example's model and inference steps."""
    for module_name in _MODULES_TO_REGISTER:
        importlib.import_module(module_name)
