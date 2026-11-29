"""Keep separately installed example plugins safe to load together."""

import ast
import tomllib
from pathlib import Path

import yaml

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_example_packages_and_imports_are_isolated():
    for name in ("affective_states_recognition", "oragen"):
        project = EXAMPLES / name
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        namespace = f"chimera_{name}"
        assert metadata["tool"]["setuptools"]["packages"]["find"]["include"] == [f"{namespace}*"]
        entrypoint = metadata["project"]["entry-points"]["chimera_ml.plugins"][name]
        assert entrypoint.startswith(f"{namespace}.")
        assert "py-modules" not in metadata["tool"]["setuptools"]
        package = project / "src" / namespace
        local_names = {path.stem for path in package.iterdir()}
        for source in package.rglob("*.py"):
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    assert node.module.split(".")[0] not in local_names, source

                if isinstance(node, ast.Import):
                    assert all(alias.name.split(".")[0] not in local_names for alias in node.names), source


def test_example_inference_keys_are_disjoint_and_configs_resolve():
    registered = set()
    for name in ("affective_states_recognition", "oragen"):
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
        names = {step["name"] for step in steps}
        for step in steps:
            assert step["name"] in keys | builtins
            assert set(step.get("after", [])) <= names
            nested = step.get("params", {}).get("step")
            if nested:
                assert nested["name"] in keys
