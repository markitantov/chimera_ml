"""Discover installed and local inference tasks without constructing steps."""

from graphlib import TopologicalSorter
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceConfig
from chimera_ml.plugins import register_all

from .inference import discover_inference_configs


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


def discover_tasks(
    config_paths: list[str] | None = None,
    *,
    search_root: str | Path = "examples",
    metadata: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Return labelled available tasks and diagnostics; explicit paths replace discovery.

    Entry points expose a display name, packaged YAML, and optional display
    metadata. When requested, metadata is returned by resolved choice path.
    Identical YAML content is deduplicated across installed and local copies.
    """
    register_all()
    candidates: list[tuple[str | None, str]] = []
    diagnostics: list[str] = []
    installed: dict[str, tuple[str, dict]] = {}
    installed_paths: dict[str, tuple[str, dict]] = {}
    if config_paths is None or (config_paths and metadata is not None):
        for entry in sorted(entry_points(group="chimera_ml.inference_configs"), key=lambda item: item.name):
            try:
                specification = entry.load()
                if not isinstance(specification, (tuple, list)) or len(specification) not in (2, 3):
                    raise ValueError("Expected (display name, YAML path[, metadata]).")

                label, resource = specification[:2]
                if not isinstance(label, str) or not label.strip():
                    raise ValueError("Task display name must be non-empty.")

                if config_paths is None:
                    candidates.append((label, str(resource)))

                if metadata is not None:
                    content = InferenceConfig.from_yaml(str(resource)).to_yaml_text()
                    display: dict[str, Any] = {}
                    raw = specification[2] if len(specification) == 3 else {}
                    invalid = not isinstance(raw, dict)
                    aliases = raw.get("xai_task_aliases", {}) if isinstance(raw, dict) else {}
                    if isinstance(aliases, dict):
                        display["xai_task_aliases"] = {
                            key: name
                            for key, name in aliases.items()
                            if isinstance(key, str) and key.strip() and isinstance(name, str) and name.strip()
                        }
                        invalid |= len(display["xai_task_aliases"]) != len(aliases)
                    else:
                        invalid = True

                    for field in ("display_names", "translations"):
                        values = raw.get(field, {}) if isinstance(raw, dict) else {}
                        if not isinstance(values, dict):
                            invalid = True
                            continue

                        display[field] = {}
                        for language in ("en", "ru"):
                            value = values.get(language)
                            if value is None:
                                continue

                            if field == "display_names" and isinstance(value, str) and value.strip():
                                display[field][language] = value
                                continue

                            if field == "translations" and isinstance(value, dict):
                                translations = {}
                                for category in ("tasks", "outputs", "units", "modalities", "classes", "axes"):
                                    labels = value.get(category, {})
                                    if not isinstance(labels, dict):
                                        invalid = True
                                        continue

                                    valid = {
                                        key: name
                                        for key, name in labels.items()
                                        if isinstance(key, str) and isinstance(name, str) and name.strip()
                                    }
                                    invalid |= len(valid) != len(labels)
                                    if valid:
                                        translations[category] = valid

                                display[field][language] = translations
                                continue

                            invalid = True

                    if invalid:
                        diagnostics.append(f"{entry.name}: invalid optional Studio metadata; using available labels.")

                    installed.setdefault(content, (label, display))
                    installed_paths.setdefault(str(Path(str(resource)).resolve()), (label, display))
            except Exception as exc:
                diagnostics.append(f"{entry.name}: {exc}")

    if config_paths is not None:
        candidates.extend((None, path) for path in config_paths)
    else:
        candidates.extend((None, path) for path in discover_inference_configs(search_root))

    choices: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, path in candidates:
        try:
            config = InferenceConfig.from_yaml(path)
            if not config.steps:
                raise ValueError("No inference steps configured.")

            graph: dict[str, list[str]] = {}
            previous_id: str | None = None
            for step in config.steps:
                validate_step(step)
                node_id = step.get("id", step["name"])
                if not isinstance(node_id, str) or not node_id.strip() or node_id in graph:
                    raise ValueError(f"Invalid or duplicate step id: {node_id!r}")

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
            content = config.to_yaml_text()
            if content in seen:
                continue

            seen.add(content)
            resolved = str(Path(path).resolve())
            installed_label, display = installed_paths.get(resolved, installed.get(content, (None, {})))
            choices.append((label or installed_label or config.pipeline_name.replace("_", " "), resolved))
            if metadata is not None and display:
                metadata[resolved] = display
        except Exception as exc:
            diagnostics.append(f"{path}: {exc}")

    return choices, diagnostics
