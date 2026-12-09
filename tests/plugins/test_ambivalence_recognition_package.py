"""Build real distributions and discover their Studio task outside the checkout."""

import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest
from packaging.requirements import Requirement

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


def test_wheel_and_sdist_ship_one_config_and_discover_installed_task(tmp_path):
    pytest.importorskip("setuptools")
    pytest.importorskip("wheel")
    project = tmp_path / "project"
    shutil.copytree(EXAMPLE, project, ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"))
    artifacts = tmp_path / "dist"
    artifacts.mkdir()
    build_environment = os.environ.copy()

    for key in tuple(build_environment):
        if key.startswith("COV_CORE_"):
            build_environment.pop(key)

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_sdist, build_wheel; "
            f"build_sdist({str(artifacts)!r}); build_wheel({str(artifacts)!r})",
        ],
        cwd=project,
        env=build_environment,
        check=True,
        capture_output=True,
        text=True,
    )
    project_metadata = tomllib.loads((project / "pyproject.toml").read_text())["project"]
    expected_dependencies = {Requirement(requirement) for requirement in project_metadata["dependencies"]}
    target = tmp_path / "installed"
    with zipfile.ZipFile(next(artifacts.glob("*.whl"))) as wheel:
        names = wheel.namelist()
        (metadata_path,) = (name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        assert not metadata.get_all("Provides-Extra")
        assert {
            Requirement(requirement) for requirement in metadata.get_all("Requires-Dist", [])
        } == expected_dependencies
        assert [name for name in names if name.endswith("inference.yaml")] == [
            "ambivalence_recognition/configs/inference.yaml"
        ]
        assert "ambivalence_recognition/models/videomae_v2/LICENSE" in names
        assert not any("_vendor" in name or name.endswith((".pt", ".pth", ".safetensors", ".mp4")) for name in names)
        wheel.extractall(target)

    with tarfile.open(next(artifacts.glob("*.tar.gz"))) as archive:
        names = archive.getnames()
        assert len([name for name in names if name.endswith("configs/inference.yaml")]) == 1
        assert not any("_vendor" in name or name.endswith((".pt", ".pth", ".safetensors", ".mp4")) for name in names)

    environment = dict(build_environment)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(target), environment.get("PYTHONPATH"))))
    code = """
from importlib.metadata import entry_points
from ambivalence_recognition.plugin import get_studio_config
from chimera_ml.studio.discovery import discover_tasks
from chimera_ml.core.registry import INFERENCE_STEPS, MODELS
assert get_studio_config().translations["en"]["name"] == "Ambivalence Recognition"
entries = {entry.name for entry in entry_points(group="chimera_ml.plugins")}
assert "ambivalence_recognition" in entries
choices, diagnostics = discover_tasks(search_root="nonexistent")
assert any(label == "Ambivalence Recognition" for label, path in choices), diagnostics
assert INFERENCE_STEPS.get("ambivalence_recognition_fusion_step")
assert MODELS.get("ambivalence_recognition_fusion_model")
for name in ("oragen", "affective_states_recognition"):
    if name in entries:
        assert INFERENCE_STEPS.get(f"{name}_fusion_step")
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_canonical_config_selects_conservative_face_frame_limit():
    config = (EXAMPLE / "configs" / "inference.yaml").read_text()

    assert "frame_limit: 500" in config
