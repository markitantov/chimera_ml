import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from random import Random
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


def video_frames(video, frame_limit, seed, scene_frames, scene_count, metadata: dict[str, float | int | None]):
    """Yield face frames and collect scene frames in the same decode pass."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video}")
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(frame_count) if isfinite(frame_count) and frame_count > 0 else 0
        fps = capture.get(cv2.CAP_PROP_FPS)
        if total <= 0 and (frame_limit is not None or scene_count):
            report("  Counting frames before sampling")
            total = 0
            while capture.grab():
                total += 1
            if not capture.open(str(video)):
                raise ValueError(f"Could not reopen video: {video}")

        metadata["total_video_frames"] = total
        metadata["source_fps"] = fps if isfinite(fps) and fps > 0 else None
        scene_indices = Counter(np.linspace(0, total - 1, scene_count).round().astype(int)) if total > 0 else Counter()
        face_indices = None
        if frame_limit is not None and frame_limit < total:
            rng = Random(seed)
            face_indices = {
                rng.randrange(i * total // frame_limit, (i + 1) * total // frame_limit) for i in range(frame_limit)
            }

        metadata["selected_face_frames"] = total if face_indices is None else len(face_indices)
        metadata["selected_scene_frames"] = sum(scene_indices.values())
        last_index = None if face_indices is None else max(face_indices.union(scene_indices))
        index = 0
        while (last_index is None or index <= last_index) and capture.grab():
            use_face = face_indices is None or index in face_indices
            repeats = scene_indices[index]
            if use_face or repeats:
                ok, frame = capture.retrieve()
                if ok:
                    if repeats:
                        scene_frames.extend([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)] * repeats)
                    if use_face:
                        yield frame
            index += 1
        if isfinite(fps) and fps > 0 and (total or index):
            metadata["duration"] = (total or index) / fps
    finally:
        capture.release()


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
