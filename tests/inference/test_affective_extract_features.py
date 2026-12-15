"""Artifact lifecycle for Affective States Recognition feature extraction."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from PIL import Image

from chimera_ml.inference import InferenceContext


def test_successful_feature_extraction_releases_face_crops(tmp_path, monkeypatch):
    pytest.importorskip("transformers", reason="required by the Affective States Recognition example")
    example = Path(__file__).resolve().parents[2] / "examples/affective_states_recognition/src"
    monkeypatch.syspath_prepend(str(example))
    module = importlib.import_module("affective_states_recognition.inference.extract_features")

    step = module.ExtractFeaturesStep(video_target_fps=2)
    step._resource_key = ("cpu", 2)
    step._zero_audio_features = torch.zeros(1, 1)
    step._zero_text_features = torch.zeros(1, 1)
    step._text_extractor = Mock(side_effect=[torch.tensor([[2.0]]), torch.tensor([[3.0]])])
    step._zero_video_features = torch.zeros(2, 1)
    step._video_extractor = SimpleNamespace(
        device="cpu",
        preprocessor=lambda image: torch.tensor([image.getpixel((0, 0))[0]], dtype=torch.float32),
        model=SimpleNamespace(extract_features=torch.nn.Identity()),
    )

    crop = Image.new("RGB", (4, 4), (7, 0, 0))
    crop_ref = ref(crop)
    track = {"mode": "best_face_per_frame", "num_faces": 1}
    segment = {
        "index": 0,
        "start": 2,
        "end": 4,
        "start_sec": 1.0,
        "end_sec": 2.0,
        "duration_sec": 1.0,
        "speech_duration_sec": 0.0,
        "weight": 1.0,
        "text": "segment",
    }
    ctx = InferenceContext(
        input_path=tmp_path / "input.mp4",
        work_dir=tmp_path,
        device="cpu",
        config={},
        artifacts={
            "audio_sample_rate": 2,
            "audio_waveform": torch.zeros(4),
            "faces": [{"timestamp": 1.5, "crop_image": crop}],
            "segments": [segment],
            "transcription": "complete video",
            "fps": 2.0,
            "selected_face_track": track,
        },
    )
    del crop

    assert step.run(ctx) is ctx

    assert ctx.artifacts["faces"] == []
    assert crop_ref() is None
    assert ctx.written_artifact_keys == {"features", "faces", "video_text_features"}
    assert ctx.artifacts["selected_face_track"] == track
    assert ctx.artifacts["fps"] == 2.0
    assert ctx.artifacts["segments"] == [segment]
    (feature,) = ctx.artifacts["features"]
    assert feature["has_faces"] is True
    assert (feature["start_sec"], feature["end_sec"]) == (1.0, 2.0)
    torch.testing.assert_close(feature["v_features"], torch.tensor([[0.0], [7.0]]))
    assert [entry.args for entry in step._text_extractor.call_args_list] == [("segment",), ("complete video",)]
    torch.testing.assert_close(feature["t_features"], torch.tensor([[2.0]]))
    torch.testing.assert_close(ctx.artifacts["video_text_features"], torch.tensor([[3.0]]))
