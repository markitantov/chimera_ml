"""Checkpoint resolution without assumptions about filenames or shared directories."""

import importlib
from pathlib import Path

import pytest
import torch

from chimera_ml.inference import InferenceContext

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


@pytest.fixture
def checkpoint_utils(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    return importlib.import_module("ambivalence_recognition.inference.utils")


def test_resolved_checkpoint_keeps_original_file(checkpoint_utils, tmp_path):
    from chimera_ml.inference.steps.checkpoint_steps import ResolveCheckpointsStep

    checkpoint = tmp_path / "download-91d0.weights"
    checkpoint.write_bytes(b"checkpoint")
    context = InferenceContext(tmp_path / "video.mp4", tmp_path / "work", "cpu", {})
    ResolveCheckpointsStep(checkpoints={"audio": str(checkpoint)}).run(context)
    assert checkpoint_utils.resolve_checkpoint_path(context, "audio") == checkpoint.resolve()
    assert not (context.work_dir / "ambivalence_recognition_weights").exists()
    assert checkpoint.read_bytes() == b"checkpoint"


@pytest.mark.parametrize("value", [None, "absent.pt", "."])
def test_unavailable_checkpoint_reports_key(checkpoint_utils, tmp_path, value):
    context = InferenceContext(tmp_path / "video.mp4", tmp_path, "cpu", {})
    context.set_artifact("checkpoints", {} if value is None else {"audio": str(tmp_path / value)})
    with pytest.raises(FileNotFoundError, match="audio"):
        checkpoint_utils.resolve_checkpoint_path(context, "audio")


@pytest.mark.parametrize("legacy_layer_norm", [False, True])
def test_roberta_loads_renamed_resources_strictly(checkpoint_utils, tmp_path, legacy_layer_norm):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    safetensors = pytest.importorskip("safetensors.torch")
    text_model = importlib.import_module("ambivalence_recognition.models.text_model")
    torch.manual_seed(42)
    config = transformers.RobertaConfig(
        vocab_size=6,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=132,
    )
    model = transformers.AutoModelForSequenceClassification.from_config(config).eval()
    tokenizer = transformers.RobertaTokenizerFast(
        tokenizer_object=tokenizers.Tokenizer(
            tokenizers.models.BPE(
                {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4, "a": 5},
                [],
                unk_token="<unk>",
            )
        ),
    )
    source = tmp_path / "source"
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    if legacy_layer_norm:
        state = safetensors.load_file(str(source / "model.safetensors"))
        legacy = {
            key.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): value
            for key, value in state.items()
        }
        safetensors.save_file(legacy, str(source / "model.safetensors"), metadata={"format": "pt"})

    original_tokenizer = transformers.AutoTokenizer.from_pretrained(source, local_files_only=True)
    original_model = transformers.AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True)
    tokens = original_tokenizer("a", truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    with torch.inference_mode():
        expected = original_model(
            **{key: tokens[key] for key in ("input_ids", "attention_mask")}, output_hidden_states=True
        )

    paths = []
    for index, name in enumerate(("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")):
        destination = tmp_path / str(index) / f"cached-{index}.data"
        destination.parent.mkdir()
        (source / name).rename(destination)
        paths.append(destination)

    with torch.inference_mode():
        extractor = text_model.TextFeatureExtractor(*paths, "cpu")
        features, logits = extractor("a")

    length = int(tokens["attention_mask"].sum())
    torch.testing.assert_close(features, expected.hidden_states[-1][:, :length], rtol=0, atol=0)
    torch.testing.assert_close(logits, expected.logits, rtol=0, atol=0)
    state = safetensors.load_file(str(paths[0]))
    bias = state.pop("classifier.out_proj.bias")
    safetensors.save_file(state, str(paths[0]))
    with pytest.raises(RuntimeError, match="missing_keys"):
        text_model.TextFeatureExtractor(*paths, "cpu")

    state["classifier.out_proj.bias"] = bias
    state["unexpected_tensor"] = torch.zeros(1)
    safetensors.save_file(state, str(paths[0]))
    with pytest.raises(RuntimeError, match="unexpected_keys"):
        text_model.TextFeatureExtractor(*paths, "cpu")
