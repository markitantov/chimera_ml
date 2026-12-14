"""Deterministic contracts for the shared Ambivalence video sampler."""

import importlib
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


@pytest.fixture
def sampler(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    return importlib.import_module("ambivalence_recognition.inference.utils")


def collect_frames(sampler, fake_cv2, *, frame_limit=None, seed=42, scene_count=0):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    try:
        scene = []
        metadata = {}
        frames = list(sampler.video_frames("video.mp4", frame_limit, seed, scene, scene_count, metadata))
        return [int(frame[0, 0, 0]) for frame in frames], [int(frame[0, 0, 0]) for frame in scene], metadata
    finally:
        monkeypatch.undo()


def test_sampler_yields_all_faces_and_releases_capture(sampler):
    fake = FakeCV2(5)
    faces, scene, info = collect_frames(sampler, fake)
    assert faces == [0, 1, 2, 3, 4]
    assert scene == []
    assert info["duration"] == 0.5
    assert fake.capture.released


def test_face_sampling_is_limited_and_reproducible(sampler):
    first = collect_frames(sampler, FakeCV2(10), frame_limit=3, seed=42, scene_count=16)
    second = collect_frames(sampler, FakeCV2(10), frame_limit=3, seed=42, scene_count=16)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert len(first[0]) == 3
    assert len(first[1]) == 16


def test_scene_sampling_repeats_short_videos(sampler):
    faces, scene, _ = collect_frames(sampler, FakeCV2(3), scene_count=16)
    assert faces == [0, 1, 2]
    assert len(scene) == 16
    assert set(scene) <= {100, 101, 102}


def test_sampler_releases_capture_when_decoding_fails(sampler):
    fake = FakeCV2(5, fail_at=2)
    with pytest.raises(RuntimeError, match="decode failed"):
        collect_frames(sampler, fake)
    assert fake.capture.released


@pytest.mark.parametrize(
    ("frames", "bounds"),
    [(5, [(0, 0.5)]), (49, [(0, 4), (2, 4.9)]), (61, [(0, 4), (2, 6), (4, 6.1)]), (80, [(0, 4), (2, 6), (4, 8)])],
)
def test_build_segments_from_video_without_audio(sampler, monkeypatch, tmp_path, frames, bounds):
    from ambivalence_recognition.inference.segments import SEGMENTS, BuildSegmentsStep

    fake = FakeCV2(frames)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    context = InferenceContext(tmp_path / "input.mp4", tmp_path, "cpu", {})
    BuildSegmentsStep().run(context)

    segments = context.get_artifact(SEGMENTS)
    assert [(segment.start_sec, segment.end_sec) for segment in segments] == bounds
    assert [segment.sample_id for segment in segments] == [f"video-{index}" for index in range(len(bounds))]
    assert fake.capture.released


def test_segments_share_decoded_frames_and_sample_sixteen_per_scene(sampler, monkeypatch, tmp_path):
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
