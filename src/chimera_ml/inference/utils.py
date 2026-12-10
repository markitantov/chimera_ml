import torch


class MPSUnavailableError(ValueError):
    """The explicitly requested MPS backend is unavailable."""


def resolve_inference_device(device: str) -> str:
    """Resolve requested inference device to a concrete runtime value."""
    requested = device.strip().lower()

    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("--device must be one of: auto, cpu, cuda, mps.")

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    if requested == "mps" and not torch.backends.mps.is_available():
        raise MPSUnavailableError("MPS is not available on this device.")

    return requested
