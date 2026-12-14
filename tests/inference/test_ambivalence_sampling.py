"""Deterministic contracts for the shared Ambivalence video sampler."""

import sys
from pathlib import Path

import numpy as np
import pytest

from chimera_ml.inference import InferenceContext

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


class FakeCapture:
    def __init__(self, frames: int, fail_at: int | None = None):
        self.frames = frames
        self.fail_at = fail_at
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return float(self.frames if prop == 7 else 10)

    def grab(self):
        if self.fail_at is not None and self.index == self.fail_at:
            raise RuntimeError("decode failed")
        if self.index >= self.frames:
            return False
        self.index += 1
        return True

    def retrieve(self):
        return True, np.full((1, 1, 3), self.index - 1, dtype=np.uint8)

    def open(self, _video):
        self.index = 0
        return True

    def release(self):
        self.released = True


class FakeCV2:
    CAP_PROP_FRAME_COUNT = 7
    CAP_PROP_FPS = 5
    COLOR_BGR2RGB = 4

    def __init__(self, frames: int, fail_at: int | None = None):
        self.capture = FakeCapture(frames, fail_at)

    def VideoCapture(self, _video):
        return self.capture

    @staticmethod
    def cvtColor(frame, _code):
        return frame + 100


@pytest.fixture(autouse=True)
def ambivalence_path(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))


def test_segment_stream_releases_capture_when_decoding_fails(monkeypatch, tmp_path):
    from ambivalence_recognition.inference.segments import Segment
    from ambivalence_recognition.inference.visual_segments import VisualSegmentStream

    fake = FakeCV2(5, fail_at=2)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    stream = VisualSegmentStream(
        tmp_path / "input.mp4",
        (Segment("video-0", 0, 0.5, 0, 5),),
        None,
        42,
        lambda window: pytest.fail("failed segment must not be completed"),
    )
    with pytest.raises(RuntimeError, match="decode failed"):
        list(stream)

    assert fake.capture.released


@pytest.mark.parametrize(
    ("frames", "bounds"),
    [(5, [(0, 0.5)]), (49, [(0, 4), (2, 4.9)]), (61, [(0, 4), (2, 6), (4, 6.1)]), (80, [(0, 4), (2, 6), (4, 8)])],
)
def test_build_segments_from_video_without_audio(monkeypatch, tmp_path, frames, bounds):
    from ambivalence_recognition.inference.segments import SEGMENTS, BuildSegmentsStep

    fake = FakeCV2(frames)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    context = InferenceContext(tmp_path / "input.mp4", tmp_path, "cpu", {})
    BuildSegmentsStep().run(context)

    segments = context.get_artifact(SEGMENTS)
    assert [(segment.start_sec, segment.end_sec) for segment in segments] == bounds
    assert [segment.sample_id for segment in segments] == [f"video-{index}" for index in range(len(bounds))]
    assert fake.capture.released


def test_segments_share_decoded_frames_and_sample_sixteen_per_scene(monkeypatch, tmp_path):
    from ambivalence_recognition.inference.segments import Segment
    from ambivalence_recognition.inference.visual_segments import VisualSegmentStream

    fake = FakeCV2(6)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    segments = (Segment("video-0", 0.0, 0.4, 0, 4), Segment("video-1", 0.2, 0.6, 2, 6))
    face_indices = {segment.sample_id: [] for segment in segments}
    completed = []
    stream = VisualSegmentStream(tmp_path / "input.mp4", segments, None, 42, completed.append)
    decoded = []
    for frame in stream:
        index = int(frame[0, 0, 0])
        decoded.append(index)
        for window in stream.face_targets:
            face_indices[window.segment.sample_id].append(index)

    assert decoded == list(range(6))
    assert face_indices == {"video-0": [0, 1, 2, 3], "video-1": [2, 3, 4, 5]}
    assert [len(window.scenes) for window in completed] == [16, 16]
    assert [{int(frame[0, 0, 0]) for frame in window.scenes} for window in completed] == [
        {100, 101, 102, 103},
        {102, 103, 104, 105},
    ]
    assert fake.capture.released
