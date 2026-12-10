"""Run dependency-light checks against separately installed example wheels."""

from __future__ import annotations

import importlib.metadata
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile
import torch

from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceConfig, build_inference_pipeline
from chimera_ml.studio.discovery import discover_tasks

EXPECTED_TASKS = {
    "Affective States Recognition",
    "ORAGEN — Age & Gender",
    "Ambivalence Recognition",
}
EXPECTED_PLUGINS = {"affective_states_recognition", "oragen", "ambivalence_recognition", "va_estimation"}


def load_entry_points(group: str) -> dict[str, importlib.metadata.EntryPoint]:
    return {entry.name: entry for entry in importlib.metadata.entry_points(group=group)}


def check_plugins_and_pipelines() -> None:
    plugins = load_entry_points("chimera_ml.plugins")
    assert plugins.keys() >= EXPECTED_PLUGINS, sorted(plugins)
    for name in sorted(EXPECTED_PLUGINS):
        plugins[name].load()()

    configs = load_entry_points("chimera_ml.inference_configs")
    assert configs.keys() == EXPECTED_PLUGINS - {"va_estimation"}, sorted(configs)
    assert INFERENCE_STEPS.keys()

    metadata = {}
    with tempfile.TemporaryDirectory() as empty_search_root:
        choices, diagnostics = discover_tasks(search_root=empty_search_root, metadata=metadata)

    assert not diagnostics, diagnostics
    tasks = {label for label, _ in choices}
    assert tasks == EXPECTED_TASKS, sorted(tasks)
    assert len(choices) == len(EXPECTED_TASKS)
    for _, path in choices:
        build_inference_pipeline(InferenceConfig.from_yaml(path))

    paths_by_label = dict(choices)
    examples = Path(__file__).resolve().parents[1] / "examples"
    for package, label, count in (
        ("affective_states_recognition", "Affective States Recognition", 5),
        ("oragen", "ORAGEN — Age & Gender", 5),
        ("ambivalence_recognition", "Ambivalence Recognition", 0),
    ):
        config = Path(paths_by_label[label])
        assert config.read_bytes() == (examples / package / "configs" / "inference.yaml").read_bytes()
        samples = metadata[str(config)].get("samples", ())
        assert len(samples) == count
        if not count:
            continue

        source = examples / package / "samples" / "demo"
        bundled = files(f"{package}.samples")
        expected = {resource.name for resource in source.iterdir() if resource.is_file()}
        assert {resource.name for resource in bundled.iterdir() if resource.is_file()} == expected
        assert {media.name for sample in samples for media in (sample.video, sample.preview)} == expected
        for sample in samples:
            assert sample.preview.name == f"{Path(sample.video.name).stem}.jpg"
            for media in (sample.video, sample.preview):
                assert media.read_bytes() == (source / media.name).read_bytes()


def check_ffmpeg_fallback() -> None:
    from affective_states_recognition.inference.preprocessing import _decode_with_ffmpeg as decode_affective
    from oragen.inference.preprocessing import _decode_with_ffmpeg as decode_oragen

    with tempfile.TemporaryDirectory(prefix="chimera audio ") as directory:
        root = Path(directory)
        source = root / "input ü sample.wav"
        soundfile.write(source, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
        for decode in (decode_oragen, decode_affective):
            with tempfile.TemporaryDirectory(dir=root) as work_dir:
                waveform, sample_rate = decode(
                    input_path=source,
                    work_dir=Path(work_dir),
                    sample_rate=16000,
                    mono=True,
                    codec="pcm_s16le",
                )
                assert waveform.shape == (1, 16000)
                assert waveform.dtype == torch.float32
                assert sample_rate == 16000
                assert not list(Path(work_dir).iterdir())


if __name__ == "__main__":
    check_plugins_and_pipelines()
    check_ffmpeg_fallback()
    print("platform example smoke checks passed")
