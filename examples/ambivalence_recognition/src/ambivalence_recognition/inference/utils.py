from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch


SAMPLE_RATE = 16000


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    return path


def report(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def cached_hf_model(repo_id: str, revision: str, files: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"repo_id": repo_id, "revision": revision, "allow_patterns": files}
    try:
        model_dir = Path(snapshot_download(**options, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    else:
        if all((model_dir / filename).is_file() for filename in files):
            return model_dir

    report(f"  Downloading missing files for {repo_id} to the Hugging Face cache")
    model_dir = Path(snapshot_download(**options))
    for filename in files:
        require_file(model_dir / filename)
    return model_dir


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
        title = f"RTF per stage (video duration {duration:.3f} s)" if duration else "RTF per stage (video duration unavailable)"
        report(title)
        for message, elapsed in self.steps:
            if elapsed is None:
                report(f"  {message} | RTF n/a (skipped)")
            else:
                rtf = f"{elapsed / duration:.4f}x" if duration else "n/a"
                report(f"  {message} | {elapsed:.3f} s | RTF {rtf}")
        total_rtf = f"{total / duration:.4f}x" if duration else "n/a"
        report(f"  Total | {total:.3f} s | RTF {total_rtf}")


@dataclass
class VideoInfo:
    duration: float | None = None


def video_frames(video, frame_limit, seed, scene_frames, scene_count, info):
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

        scene_indices = Counter(np.linspace(0, total - 1, scene_count).round().astype(int)) if total > 0 else Counter()
        face_indices = None
        if frame_limit is not None and frame_limit < total:
            rng = Random(seed)
            face_indices = {
                rng.randrange(i * total // frame_limit, (i + 1) * total // frame_limit)
                for i in range(frame_limit)
            }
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
            info.duration = (total or index) / fps
    finally:
        capture.release()


def read_audio(video: Path) -> np.ndarray:
    ffmpeg = os.environ.get("FFMPEG_BINARY", "ffmpeg")
    try:
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-i", str(video), "-vn", "-sn", "-dn",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            capture_output=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg executable not found. Add it to PATH or set FFMPEG_BINARY.") from exc
    error = result.stderr.decode("utf-8", errors="replace").strip()
    if result.returncode and "does not contain any stream" not in error:
        raise RuntimeError(f"Could not decode audio from {video}: {error}")
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def prepare_weight_directory(ctx, modality):
    """Arrange resolved files under the filenames expected by the unmodified loaders."""
    import shutil

    filenames = {
        "face": {
            "face_detector": "yolov8n-face.pt",
            "face_extractor": "torchscript_model_0_66_37_wo_gl.pth",
            "face": "best_face_model.pt",
        },
        "scene": {"scene": "mamba_trial_0758.pt"},
        "audio": {"audio": "a_bimamba_bc2c58ce_24.pt"},
        "text": {
            "text": "roberta_bah/model.safetensors",
            "text_config": "roberta_bah/config.json",
            "text_tokenizer": "roberta_bah/tokenizer.json",
            "text_tokenizer_config": "roberta_bah/tokenizer_config.json",
        },
    }
    directory = ctx.work_dir / "ambivalence_recognition_weights" / modality
    checkpoints = ctx.get_artifact("checkpoints", {})
    for key, filename in filenames[modality].items():
        if key not in checkpoints:
            raise ValueError(f"Missing checkpoint '{key}'; run resolve_checkpoints_step first.")

        source = require_file(Path(checkpoints[key]))
        destination = directory / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            try:
                destination.symlink_to(source.resolve())
            except OSError:
                shutil.copy2(source, destination)

    return directory
