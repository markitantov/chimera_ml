"""Device selection for the Affective States Recognition Whisper steps."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("step_name", ["TranscribeAudioStep", "TranscribeSegmentsStep"])
@pytest.mark.parametrize("device", ["cpu", "cuda:1", "mps"])
def test_affective_asr_forwards_requested_device(step_name, device, monkeypatch):
    pytest.importorskip("soundfile", reason="required by the Affective States Recognition example")
    example = Path(__file__).resolve().parents[2] / "examples/affective_states_recognition/src"
    monkeypatch.syspath_prepend(str(example))
    preprocessing = importlib.import_module("affective_states_recognition.inference.preprocessing")
    calls = []

    def pipeline(task, *, model, device, **options):
        assert task == "automatic-speech-recognition"
        calls.append((device, options))
        return object()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=pipeline))
    step = getattr(preprocessing, step_name)()
    assert step._load_pipeline(device) is step._load_pipeline(device)
    expected = {"model_kwargs": {"attn_implementation": "eager"}} if device == "mps" else {}
    assert calls == [(torch.device(device), expected)]
