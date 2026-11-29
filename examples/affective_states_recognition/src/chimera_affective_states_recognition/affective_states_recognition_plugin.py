import importlib
import warnings

_MODULES_TO_REGISTER: tuple[str, ...] = (
    "chimera_affective_states_recognition.common.emotion_metrics_callback",
    "chimera_affective_states_recognition.common.losses",
    "chimera_affective_states_recognition.common.metrics",
    "chimera_affective_states_recognition.fusion.data.emotion_multimodal_datamodule",
    "chimera_affective_states_recognition.fusion.models.fusion_models",
    "chimera_affective_states_recognition.inference.preprocessing",
    "chimera_affective_states_recognition.inference.face_detection",
    "chimera_affective_states_recognition.inference.extract_features",
    "chimera_affective_states_recognition.inference.fusion",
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
