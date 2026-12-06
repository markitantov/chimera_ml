import importlib
import warnings

_MODULES_TO_REGISTER: tuple[str, ...] = (
    "oragen.audio.data.agender_audio_datamodule",
    "oragen.fusion.data.agender_multimodal_datamodule",
    "oragen.audio.models.audio_models",
    "oragen.audio.models.audio_sota_model",
    "oragen.image.models.image_models",
    "oragen.fusion.models.fusion_models",
    "oragen.common.losses",
    "oragen.common.metrics",
    "oragen.common.grouping_callback",
    "oragen.inference.preprocessing",
    "oragen.inference.face_detection",
    "oragen.inference.extract_features",
    "oragen.inference.fusion",
)


def register() -> None:
    for module_name in _MODULES_TO_REGISTER:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # Optional runtime dependency is missing (e.g. torchaudio for audio datamodules).
            # Keep plugin registration usable for available components (e.g. fusion pipeline).
            if exc.name in {"torchaudio", "torchvision", "transformers", "pandas"}:
                continue

            warnings.warn(f"Failed to import '{module_name}': {exc}", stacklevel=2)
        except Exception as exc:
            warnings.warn(f"Failed to import '{module_name}': {exc}", stacklevel=2)
