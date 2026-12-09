"""Keep separately installed example plugins safe to load together."""

import ast
import tomllib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import yaml

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
EXAMPLE_PACKAGES = ("affective_states_recognition", "oragen", "va_estimation", "ambivalence_recognition")
EXAMPLE_DISTRIBUTIONS = {
    "affective_states_recognition": "chimera-ml-affective_states_recognition",
    "oragen": "chimera-ml-oragen",
    "ambivalence_recognition": "chimera-ml-ambivalence-recognition",
    "va_estimation": "chimera-ml-va-estimation",
}


def test_example_packages_and_imports_are_isolated():
    for name in EXAMPLE_PACKAGES:
        project = EXAMPLES / name
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        namespace = name
        assert metadata["project"]["name"] == EXAMPLE_DISTRIBUTIONS[name]
        assert not (project / "src" / f"chimera_{name}").exists()
        if name == "va_estimation":
            assert metadata["tool"]["setuptools"]["packages"]["find"]["include"] == [f"{namespace}*"]
        else:
            assert metadata["tool"]["setuptools"]["package-dir"][f"{name}.configs"] == "configs"

        entrypoint = metadata["project"]["entry-points"]["chimera_ml.plugins"][name]
        module = f"{name}_plugin" if name == "va_estimation" else "plugin"
        assert entrypoint == f"{namespace}.{module}:register"
        assert "py-modules" not in metadata["tool"]["setuptools"]
        package = project / "src" / namespace
        local_names = {path.stem for path in package.iterdir()}
        for source in package.rglob("*.py"):
            assert f"chimera_{name}" not in source.read_text(), source
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    assert node.module.split(".")[0] not in local_names, source

                if isinstance(node, ast.Import):
                    assert all(alias.name.split(".")[0] not in local_names for alias in node.names), source


def test_example_inference_keys_are_disjoint_and_configs_resolve():
    registered = set()
    for name in ("affective_states_recognition", "oragen", "ambivalence_recognition"):
        project = EXAMPLES / name
        keys = set()
        for source in (project / "src").rglob("*.py"):
            for node in ast.walk(ast.parse(source.read_text())):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "INFERENCE_STEPS"
                    and node.func.attr == "register"
                ):
                    keys.add(ast.literal_eval(node.args[0]))

        assert keys
        assert not registered.intersection(keys)
        registered.update(keys)
        config = yaml.safe_load((project / "configs" / "inference.yaml").read_text())
        builtins = {
            "resolve_checkpoints_step",
            "xai_step",
            "write_json_predictions_step",
            "print_json_predictions_step",
        }
        steps = config["steps"]
        names = {step.get("id", step["name"]) for step in steps}
        for step in steps:
            assert step["name"] in keys | builtins
            assert set(step.get("after", [])) <= names
            nested = step.get("params", {}).get("step")
            if nested:
                assert nested["name"] in keys


def test_example_dynamic_registration_targets_exist_in_named_package():
    for name in EXAMPLE_PACKAGES:
        source_root = EXAMPLES / name / "src"
        module = f"{name}_plugin" if name == "va_estimation" else "plugin"
        plugin = source_root / name / f"{module}.py"
        tree = ast.parse(plugin.read_text())
        modules = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.AnnAssign) and node.target.id == "_MODULES_TO_REGISTER"
        )
        assert modules
        for module in modules:
            assert module.startswith(f"{name}.")
            assert source_root.joinpath(*module.split(".")).with_suffix(".py").is_file(), module


def test_packaged_studio_tasks_have_one_canonical_configuration():
    for name in EXAMPLE_PACKAGES:
        project = EXAMPLES / name
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        entries = metadata["project"]["entry-points"].get("chimera_ml.inference_configs", {})
        if name == "va_estimation":
            assert not entries
            continue

        assert "chimera-ml>=0.4.0" in metadata["project"]["dependencies"]
        assert entries == {name: f"{name}.plugin:get_studio_config"}
        assert metadata["tool"]["setuptools"]["package-data"][f"{name}.configs"] == ["inference.yaml"]
        assert (project / "configs" / "inference.yaml").is_file()
        assert not (project / "src" / name / "configs" / "inference.yaml").exists()


def test_example_step_labels_cover_exact_dag_ids_in_both_languages():
    locales = Path(__file__).resolve().parents[2] / "src/chimera_ml/studio/assets/locales"
    builtin_names = {
        "resolve_checkpoints_step",
        "xai_step",
        "write_json_predictions_step",
        "print_json_predictions_step",
    }
    for language in ("en", "ru"):
        common = yaml.safe_load((locales / f"{language}.json").read_text())
        assert {k.removeprefix("steps.") for k in common if k.startswith("steps.")} == builtin_names
        assert not any(key.startswith("progress.") for key in common)
        for name in set(EXAMPLE_PACKAGES) - {"va_estimation"}:
            project = EXAMPLES / name
            config = yaml.safe_load((project / "configs/inference.yaml").read_text())
            spec = spec_from_file_location(f"{name}_studio_fixture", project / "src" / name / "plugin.py")
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            assert callable(module.register)
            steps = module.get_studio_config().translations[language]
            translated = {key.removeprefix("steps.") for key in steps if key.startswith("steps.")}
            assert translated == {
                step.get("id", step["name"]) for step in config["steps"] if step["name"] not in builtin_names
            }


def test_gallery_discovers_five_video_preview_pairs_from_checkout(monkeypatch):
    def missing_installed_resources(package):
        raise ModuleNotFoundError(package)

    for name in ("oragen", "affective_states_recognition"):
        project = EXAMPLES / name
        packaging = tomllib.loads((project / "pyproject.toml").read_text())["tool"]["setuptools"]
        namespace = f"{name}.samples"
        assert packaging["package-dir"][namespace] == "samples/demo"
        assert packaging["package-data"][namespace] == ["*.mp4", "*.mov", "*.jpg"]
        spec = spec_from_file_location(f"{name}_gallery_fixture", project / "src" / name / "plugin.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "files", missing_installed_resources)

        samples = module.get_studio_config().samples
        demo = project / "samples/demo"
        videos = sorted([*demo.glob("*.mp4"), *demo.glob("*.mov")])
        assert len(samples) == len(videos) == 5
        assert [sample.video.name for sample in samples] == [video.name for video in videos]
        assert sorted(sample.preview.name for sample in samples) == sorted(frame.name for frame in demo.glob("*.jpg"))
        for sample in samples:
            assert sample.id == Path(sample.video.name).stem
            assert Path(sample.preview.name).stem == sample.id
            assert sample.video.is_file()
            with sample.preview.open("rb") as frame:
                assert frame.read(3) == b"\xff\xd8\xff"
