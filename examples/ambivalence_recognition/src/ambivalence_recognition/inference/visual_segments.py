"""Decode overlapping Ambivalence visual windows with bounded frame buffering."""

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from random import Random

import numpy as np
import torch

from ambivalence_recognition.inference.segments import Segment


@dataclass
class VisualWindow:
    """Only keep sampled RGB scene frames and prepared face tensors."""

    segment: Segment
    face_indices: range | set[int]
    scene_indices: Counter[int]
    faces: list[torch.Tensor] = field(default_factory=list)
    scenes: list[np.ndarray] = field(default_factory=list)


@dataclass
class VisualSegmentStream:
    """Feed the existing face detector while collecting Scene frames in the same pass."""

    path: Path
    segments: tuple[Segment, ...]
    limit: int | None
    seed: int
    complete: Callable[[VisualWindow], None]
    face_targets: list[VisualWindow] = field(default_factory=list, init=False)

    def __iter__(self) -> Iterator[np.ndarray]:
        import cv2

        capture = cv2.VideoCapture(str(self.path))
        active: list[VisualWindow] = []
        next_segment = 0
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video: {self.path}")

            for index in range(self.segments[-1].end_frame):
                if not capture.grab():
                    break

                while active and active[0].segment.end_frame <= index:
                    self.complete(active.pop(0))

                while next_segment < len(self.segments) and self.segments[next_segment].start_frame == index:
                    segment = self.segments[next_segment]
                    first, stop = segment.start_frame, segment.end_frame
                    face_indices: range | set[int] = range(first, stop)
                    if self.limit is not None and stop - first > self.limit:
                        rng = Random(self.seed)
                        face_indices = {
                            rng.randrange(
                                first + i * (stop - first) // self.limit, first + (i + 1) * (stop - first) // self.limit
                            )
                            for i in range(self.limit)
                        }

                    scene_indices = Counter(np.linspace(first, stop - 1, 16).round().astype(int).tolist())
                    active.append(VisualWindow(segment, face_indices, scene_indices))
                    next_segment += 1

                self.face_targets = [window for window in active if index in window.face_indices]
                scene_targets = [window for window in active if index in window.scene_indices]
                if not self.face_targets and not scene_targets:
                    continue

                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode Ambivalence frame {index}.")

                if scene_targets:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    for window in scene_targets:
                        window.scenes.extend([rgb] * window.scene_indices[index])

                if self.face_targets:
                    yield frame

            for window in active:
                self.complete(window)

            if next_segment != len(self.segments):
                raise ValueError("Video ended before all Ambivalence segments could be decoded.")
        finally:
            capture.release()
            self.face_targets.clear()
