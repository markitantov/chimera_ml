import importlib
import warnings

_MODULES_TO_REGISTER: tuple[str, ...] = (
    "va_estimation.audio.data.audio_va_datamodule",
    "va_estimation.audio.models.wavlm_s2s_model",
    "va_estimation.audio.loss.audio_ccc_mse_loss",
    "va_estimation.audio.optimizers.adamw_two_group_optimizer",
    "va_estimation.audio.schedulers.named_reduceonplateau_scheduler",
    "va_estimation.audio.callbacks.audio_framewise_callback",
    "va_estimation.audio.callbacks.audio_windowwise_callback",
    "va_estimation.audio.callbacks.audio_unfreeze_backbone_callback",
    "va_estimation.metrics.va_ccc_metric",
    "va_estimation.fusion.data.fusion_va_datamodule",
    "va_estimation.fusion.models.fusion_model",
    "va_estimation.fusion.loss.fusion_ccc_mse_loss",
    "va_estimation.fusion.callbacks.fusion_framewise_callback",
)


def register() -> None:
    for module_name in _MODULES_TO_REGISTER:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # Optional runtime dependency is missing (e.g. torchaudio for audio datamodules).
            # Keep plugin registration usable for available components (e.g. fusion pipeline).
            if exc.name in {"torchaudio"}:
                continue

            warnings.warn(f"Failed to import '{module_name}': {exc}", stacklevel=2)
        except Exception as exc:
            warnings.warn(f"Failed to import '{module_name}': {exc}", stacklevel=2)
