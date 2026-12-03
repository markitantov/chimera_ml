"""Regression tests for the ORAGEN native inference DAG."""

from pathlib import Path

import pytest
import torch

from chimera_ml.inference import InferenceConfig, InferenceContext, build_inference_pipeline

pytest.importorskip("transformers", reason="ORAGEN regression tests require the optional Transformers dependency")

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/oragen"
oragen_package = pytest.importorskip("oragen", reason="ORAGEN package is not installed")
if not Path(oragen_package.__file__).resolve().is_relative_to(EXAMPLE / "src"):
    pytest.skip("ORAGEN regression tests require the checkout source package", allow_module_level=True)


@pytest.fixture
def oragen_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    from oragen.oragen_plugin import register

    register()
    from oragen.inference.fusion import FusionStep

    return FusionStep


def make_context(tmp_path, *, artifacts):
    return InferenceContext(tmp_path / "video.mp4", tmp_path, "cpu", {}, artifacts=artifacts)


def test_canonical_oragen_dag_has_explicit_output_dependency(oragen_modules):
    config = InferenceConfig.from_yaml(str(EXAMPLE / "configs/inference.yaml"))
    pipeline = build_inference_pipeline(config)
    dependencies = {node.node_id: node.after for node in pipeline.nodes}
    roots = {node_id for node_id, after in dependencies.items() if not after}

    assert roots == {"oragen_extract_audio_step", "resolve_checkpoints_step"}
    assert dependencies["print_json_predictions_step"] == ("oragen_aggregate_windows_step",)
    assert all(set(after) <= set(dependencies) for after in dependencies.values())


def test_merge_preserves_windows_order_and_sample_ids(oragen_modules, tmp_path):
    features = {
        "windows": [
            {"index": 1, "sample_id": "sample-b", "start_sec": 2.0, "end_sec": 4.0},
            {"index": 0, "sample_id": "sample-a", "start_sec": 0.0, "end_sec": 2.0},
        ],
        "audio_features": [
            {
                "index": 0,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "audio": torch.zeros(2),
                "features_type": 2,
                "gender_class_names": ["female", "male"],
            },
            {
                "index": 1,
                "start_sec": 2.0,
                "end_sec": 4.0,
                "audio": torch.ones(2),
                "features_type": 2,
                "gender_class_names": ["female", "male"],
            },
        ],
        "image_features": [
            {"index": 1, "start_sec": 2.0, "end_sec": 4.0, "image": torch.ones(2), "features_type": 2},
            {"index": 0, "start_sec": 0.0, "end_sec": 2.0, "image": torch.zeros(2), "features_type": 2},
        ],
    }

    merged = oragen_modules()._merge_features(make_context(tmp_path, artifacts=features))

    assert [item["index"] for item in merged] == [1, 0]
    assert [item["sample_id"] for item in merged] == ["sample-b", "sample-a"]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda artifacts: artifacts["image_features"].pop(), "different window indices"),
        (lambda artifacts: artifacts["windows"].append(artifacts["windows"][0].copy()), "duplicate"),
        (lambda artifacts: artifacts["image_features"][0].__setitem__("start_sec", 99.0), "mismatched start_sec"),
        (lambda artifacts: artifacts["image_features"][0].__setitem__("features_type", 1), "features_type"),
        (lambda artifacts: artifacts["audio_features"][0].__setitem__("sample_id", "wrong"), "sample_id"),
    ],
)
def test_merge_rejects_invalid_feature_contract(oragen_modules, tmp_path, mutate, message):
    artifacts = {
        "windows": [{"index": 0, "sample_id": "sample-a", "start_sec": 0.0, "end_sec": 2.0}],
        "audio_features": [
            {
                "index": 0,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "audio": torch.zeros(2),
                "features_type": 2,
                "gender_class_names": ["female", "male"],
            }
        ],
        "image_features": [{"index": 0, "start_sec": 0.0, "end_sec": 2.0, "image": torch.zeros(2), "features_type": 2}],
    }
    mutate(artifacts)

    with pytest.raises(ValueError, match=message):
        oragen_modules()._merge_features(make_context(tmp_path, artifacts=artifacts))


def test_feature_steps_release_extractors_on_success(oragen_modules, tmp_path, monkeypatch):
    from oragen.inference.extract_features import ExtractAudioFeaturesStep, ExtractImageFeaturesStep

    audio = ExtractAudioFeaturesStep()
    image = ExtractImageFeaturesStep()
    monkeypatch.setattr(audio, "_init_extractor", lambda _: setattr(audio, "_audio_extractor", object()))
    monkeypatch.setattr(image, "_init_extractor", lambda _: setattr(image, "_image_extractor", object()))
    audio._zero_audio_features = torch.zeros(2)
    image._zero_image_features = torch.zeros(2)
    context = make_context(
        tmp_path,
        artifacts={
            "audio_sample_rate": 1,
            "win_max_length": 1,
            "audio_waveform": torch.ones(2),
            "windows": [
                {
                    "index": 0,
                    "start": 0,
                    "end": 2,
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "has_speech": False,
                    "face_slots": [],
                }
            ],
        },
    )

    audio.run(context)
    assert audio._audio_extractor is None
    image.run(context)
    assert image._image_extractor is None
