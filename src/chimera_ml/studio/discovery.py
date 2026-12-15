"""Discover installed inference tasks without constructing steps."""

from graphlib import TopologicalSorter
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceConfig
from chimera_ml.inference.builders import _resolve_node_id
from chimera_ml.plugins import register_all

from .config import StudioConfig


def validate_step(config: dict[str, Any]) -> None:
    """Resolve a step and any nested XAI prediction step without calling factories."""
    if not isinstance(config, dict) or not isinstance(config.get("name"), str):
        raise ValueError("Each inference step must have a registry name.")

    INFERENCE_STEPS.get(config["name"])
    params = config.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("Step params must be a mapping.")

    if config["name"] == "xai_step":
        validate_step(params.get("step"))


def discover_tasks(*, metadata: dict[str, Any] | None = None) -> tuple[list[tuple[str, str]], list[str]]:
    """Validate installed Studio declarations and return available tasks and diagnostics."""
    register_all()
    choices: list[tuple[str, str]] = []
    diagnostics: list[str] = []
    seen: set[str] = set()
    for entry in sorted(entry_points(group="chimera_ml.inference_configs"), key=lambda item: item.name):
        source = entry.name
        try:
            specification = entry.load()
            if callable(specification):
                specification = specification()

            if not isinstance(specification, StudioConfig):
                raise ValueError("Expected StudioConfig.")

            resolved = str(Path(str(specification.inference_config)).resolve())
            if resolved in seen:
                continue

            source = f"{entry.name} ({resolved})"
            config = InferenceConfig.from_yaml(resolved)
            if not config.steps:
                raise ValueError("No inference steps configured.")

            graph: dict[str, list[str]] = {}
            step_names: dict[str, str] = {}
            previous_id: str | None = None
            for index, step in enumerate(config.steps):
                validate_step(step)
                node_id = _resolve_node_id(step, index=index)
                if node_id in graph:
                    raise ValueError(f"Invalid or duplicate step id: {node_id!r}")

                if node_id != step["name"]:
                    step_names[node_id] = step["name"]

                after = step.get("after")
                after = [after] if isinstance(after, str) else [] if after is None else after
                if not isinstance(after, list) or any(not isinstance(item, str) or not item for item in after):
                    raise ValueError("Step 'after' must contain non-empty step ids.")

                graph[node_id] = after if config.parallel else [previous_id] if previous_id is not None else []
                previous_id = node_id

            unknown = {item for dependencies in graph.values() for item in dependencies} - graph.keys()
            if unknown:
                raise ValueError(f"Unknown step dependencies: {sorted(unknown)}")

            tuple(TopologicalSorter(graph).static_order())
            display: dict[str, Any] = {}
            display["tasks"] = specification.tasks
            display["modalities"] = tuple(item.id for item in specification.modalities)
            if specification.samples:
                display["samples"] = tuple(specification.samples)

            allowed = {"name"}
            for task in specification.tasks:
                allowed.add(f"tasks.{task.id}")
                allowed.update(f"tasks.{task.id}.classes.{item}" for item in task.classes)

            allowed.update(f"modalities.{item.id}" for item in specification.modalities)
            step_keys = {f"steps.{node_id}" for node_id in graph}
            allowed.update(step_keys)
            translations = {}
            step_translations = {}
            invalid = not isinstance(specification.translations, dict)
            if not invalid:
                for language, words in specification.translations.items():
                    if not isinstance(language, str) or not isinstance(words, dict):
                        invalid = True
                        continue

                    valid = {
                        key: value
                        for key, value in words.items()
                        if isinstance(key, str)
                        and (key in allowed or (key.startswith("units.") and key[6:].strip()))
                        and isinstance(value, str)
                        and value.strip()
                    }
                    invalid |= len(valid) != len(words)
                    translations[language] = {key: value for key, value in valid.items() if key not in step_keys}
                    localized_steps = {key: value for key, value in valid.items() if key in step_keys}
                    if localized_steps:
                        step_translations[language] = localized_steps

            if invalid:
                diagnostics.append(f"{entry.name}: invalid optional Studio translations; using available labels.")

            display["translations"] = translations
            if step_translations:
                display["step_translations"] = step_translations
            label = translations.get("en", {}).get("name")
            choices.append((label or config.pipeline_name.replace("_", " "), resolved))
            seen.add(resolved)
            if metadata is not None:
                metadata[resolved] = {**display, **({"step_names": step_names} if step_names else {})}
        except Exception as exc:
            diagnostics.append(f"{source}: {exc}")

    return choices, diagnostics
