"""Regression coverage for serialized first-use detector initialization."""

import importlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from types import SimpleNamespace

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


def test_face_detector_initialization_is_serialized(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    module = importlib.import_module("ambivalence_recognition.models.face_model")

    class Boxes:
        xyxy = np.empty((0, 4))

        def __len__(self):
            return 0

    class Result:
        boxes = Boxes()

    first_started = threading.Event()
    release_first = threading.Event()
    global_state = {"active": 0, "max_active": 0}
    global_guard = threading.Lock()

    class Detector:
        def __init__(self):
            self.calls = 0
            self.active = 0
            self.max_active = 0
            self.guard = threading.Lock()
            self.wait_on_first = True

        def predict(self, *_args, **_kwargs):
            with self.guard:
                self.calls += 1
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            ordinary = False
            try:
                if self.wait_on_first:
                    self.wait_on_first = False
                    first_started.set()
                    assert release_first.wait(timeout=2)
                else:
                    ordinary = True
                    with global_guard:
                        global_state["active"] += 1
                        global_state["max_active"] = max(global_state["max_active"], global_state["active"])
                    sleep(0.05)
                return [Result()]
            finally:
                if ordinary:
                    with global_guard:
                        global_state["active"] -= 1
                with self.guard:
                    self.active -= 1

    extractors = []
    for _ in range(2):
        extractor = object.__new__(module.FaceFeatureExtractor)
        extractor.device = "cpu"
        extractor.detector = Detector()
        extractor._detector_initialized = False
        extractor.config = {"data": {"min_face_conf": 0.1}}
        extractors.append(extractor)

    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lambda: list(extractors[0].face_crops(frames)))
        assert first_started.wait(timeout=2)
        second = pool.submit(lambda: list(extractors[1].face_crops(frames)))
        sleep(0.05)
        assert extractors[1].detector.calls == 0
        release_first.set()
        first.result()
        second.result()

    assert all(extractor.detector.calls == 1 for extractor in extractors)
    assert all(extractor._detector_initialized for extractor in extractors)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda extractor: list(extractor.face_crops(frames)), extractors))
    assert global_state["max_active"] == 2


def test_face_detector_lock_releases_after_initialization_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    module = importlib.import_module("ambivalence_recognition.models.face_model")

    class Boxes:
        xyxy = np.empty((0, 4))

        def __len__(self):
            return 0

    class Detector:
        def __init__(self):
            self.calls = 0

        def predict(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("initialization failed")
            result = type("Result", (), {"boxes": Boxes()})()
            return [result]

    extractor = object.__new__(module.FaceFeatureExtractor)
    extractor.device = "cpu"
    extractor.detector = Detector()
    extractor._detector_initialized = False
    extractor.config = {"data": {"min_face_conf": 0.1}}
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]

    with np.testing.assert_raises_regex(RuntimeError, "initialization failed"):
        list(extractor.face_crops(frames))
    assert list(extractor.face_crops(frames)) == []
    assert extractor._detector_initialized
