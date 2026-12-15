import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from chimera_ml.inference import InferenceContext

SAMPLE_RATE = 16000
# Transformers and Ultralytics mutate process-global torch/model state while loading.
# Serialize only their first initialization; ordinary inference remains parallel.
MODEL_INITIALIZATION_LOCK = Lock()


def report(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class StageTimings:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.started_at = perf_counter()
        self.steps: list[tuple[str, float | None]] = []

    @contextmanager
    def measure(self, message: str):
        report(message)
        started = perf_counter()
        yield
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self.steps.append((message, perf_counter() - started))

    def skip(self, message: str) -> None:
        report(message)
        self.steps.append((message, None))

    def report_summary(self, duration: float | None) -> None:
        total = perf_counter() - self.started_at
        title = (
            f"RTF per stage (video duration {duration:.3f} s)"
            if duration
            else "RTF per stage (video duration unavailable)"
        )

        report(title)
        for message, elapsed in self.steps:
            if elapsed is None:
                report(f"  {message} | RTF n/a (skipped)")
            else:
                rtf = f"{elapsed / duration:.4f}x" if duration else "n/a"
                report(f"  {message} | {elapsed:.3f} s | RTF {rtf}")

        total_rtf = f"{total / duration:.4f}x" if duration else "n/a"
        report(f"  Total | {total:.3f} s | RTF {total_rtf}")


def read_audio(video: Path) -> np.ndarray:
    ffmpeg = os.environ.get("FFMPEG_BINARY", "ffmpeg")
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(video),
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg executable not found. Add it to PATH or set FFMPEG_BINARY.") from exc

    error = result.stderr.decode("utf-8", errors="replace").strip()
    if result.returncode and "does not contain any stream" not in error:
        raise RuntimeError(f"Could not decode audio from {video}: {error}")

    return np.frombuffer(result.stdout, dtype="<f4").copy()


def resolve_checkpoint_path(ctx: InferenceContext, checkpoint_key: str) -> Path:
    """Return a checkpoint resolved by the pipeline, as in the other examples."""
    checkpoints = ctx.get_artifact("checkpoints", {})
    if not isinstance(checkpoints, dict):
        raise TypeError("The checkpoints artifact must be a dictionary.")

    resolved = checkpoints.get(checkpoint_key)
    if resolved is None:
        raise FileNotFoundError(f"Missing checkpoint '{checkpoint_key}'; run resolve_checkpoints_step first.")

    path = Path(resolved).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_key}' is not a file: {path}")

    return path.resolve()
