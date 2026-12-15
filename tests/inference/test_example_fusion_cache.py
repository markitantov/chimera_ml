"""Count actual fusion checkpoint loads in the installed inference examples."""

import importlib

import pytest
import torch

from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceContext, InferencePipeline
from chimera_ml.inference.pipeline import InferenceGraphNode


@pytest.mark.parametrize(
    ("package", "model_name", "outputs"),
    [
        ("oragen", "AVModelV3", 3),
        ("affective_states_recognition", "LabelEncoderMeanSimpleFusion", 10),
        ("ambivalence_recognition", "FusionModel", 2),
    ],
)
def test_fusion_loads_checkpoint_once_until_released(tmp_path, monkeypatch, package, model_name, outputs):
    pytest.importorskip(package, reason="The example is installed in platform-examples CI")
    fusion = importlib.import_module(f"{package}.inference.fusion")
    loads = []
    builds = []
    checkpoint = tmp_path / "fusion.pt"

    class Model(torch.nn.Module):
        emb_dims = dict.fromkeys(("face", "scene", "audio", "text"), 4)

        def __init__(self, *args, **kwargs):
            super().__init__()
            builds.append(self)

        def forward(self, batch):
            assert batch.inputs
            return ModelOutput(preds=torch.zeros(1, outputs))

    def load(path, **kwargs):
        loads.append(path)
        return {}

    monkeypatch.setattr(fusion, model_name, Model)
    monkeypatch.setattr(fusion, "resolve_checkpoint_path", lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(torch, "load", load)
    interval = {"index": 0, "start_sec": 0.0, "end_sec": 1.0, "features_type": 2}
    features = {
        "oragen": {
            "windows": [interval],
            "audio_features": [{**interval, "audio": torch.ones(2), "gender_class_names": ["female", "male"]}],
            "image_features": [{**interval, "image": torch.ones(2), "num_faces": 1, "num_frames": 1}],
        },
        "affective_states_recognition": {
            "video_text_features": torch.ones(2),
            "features": [
                {
                    **interval,
                    "a_features": torch.ones(2),
                    "v_features": torch.ones(2),
                    "t_features": torch.ones(2),
                    "duration_sec": 1,
                    "speech_duration_sec": 1,
                    "weight": 1,
                    "text": "test",
                    "has_text": True,
                    "has_speech": True,
                    "has_faces": True,
                    "num_windows": 1,
                }
            ],
        },
    }
    if package == "ambivalence_recognition":
        from ambivalence_recognition.inference.segments import SEGMENTS, Segment

        features[package] = {
            SEGMENTS: (Segment("video-0", 0, 1, 0, 10),),
            "ambivalence_recognition_duration": 1,
            "ambivalence_recognition_audio": {"video-0": (torch.ones(1, 2, 2), torch.ones(1, 2))},
            "ambivalence_recognition_face": {"video-0": None},
            "ambivalence_recognition_scene": {"video-0": None},
            "ambivalence_recognition_text": {"video-0": None},
            "ambivalence_recognition_segment_text": {"video-0": ""},
            "transcription": "",
        }

    step = fusion.FusionStep()
    pipeline = InferencePipeline([InferenceGraphNode("fusion", step)])
    assert loads == builds == []
    for _ in range(2):
        context = InferenceContext(tmp_path / "video.mp4", tmp_path, "cpu", {}, features[package].copy())
        pipeline.run(context, retain_resources=True)
        assert step._model is builds[0]

    assert loads == [checkpoint]
    assert len(builds) == 1
    pipeline.close()
    assert step._model is None
    context = InferenceContext(tmp_path / "another.mp4", tmp_path, "cpu", {}, features[package].copy())
    pipeline.run(context)
    assert loads == [checkpoint, checkpoint]
    assert len(builds) == 2
    assert step._model is None
