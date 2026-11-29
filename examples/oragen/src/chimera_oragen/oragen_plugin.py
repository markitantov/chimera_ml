import importlib
import warnings

_MODULES_TO_REGISTER: tuple[str, ...] = (
    "chimera_oragen.audio.data.agender_audio_datamodule",
    "chimera_oragen.fusion.data.agender_multimodal_datamodule",
    "chimera_oragen.audio.models.audio_models",
    "chimera_oragen.audio.models.audio_sota_model",
    "chimera_oragen.image.models.image_models",
    "chimera_oragen.fusion.models.fusion_models",
    "chimera_oragen.common.losses",
    "chimera_oragen.common.metrics",
    "chimera_oragen.common.grouping_callback",
    "chimera_oragen.inference.preprocessing",
    "chimera_oragen.inference.face_detection",
    "chimera_oragen.inference.extract_features",
    "chimera_oragen.inference.fusion",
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
