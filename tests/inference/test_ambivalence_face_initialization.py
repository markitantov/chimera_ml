"""Regression coverage for serialized first-use detector initialization."""

import importlib
import sys
import threading
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

    class Detector:
        def __init__(self):
            self.calls = 0
            self.active = 0
            self.max_active = 0
            self.guard = threading.Lock()

        def predict(self, *_args, **_kwargs):
            with self.guard:
                self.calls += 1
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                return [Result()]
            finally:
                with self.guard:
                    self.active -= 1

    extractor = object.__new__(module.FaceFeatureExtractor)
    extractor.device = "cpu"
    extractor.detector = Detector()
    extractor._detector_initialized = False
    extractor.config = {"data": {"min_face_conf": 0.1}}
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: list(extractor.face_crops(frames)), range(2)))

    assert extractor.detector.calls == 2
    assert extractor.detector.max_active == 1
    assert extractor._detector_initialized
