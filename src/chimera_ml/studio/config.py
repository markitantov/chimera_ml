"""Public declarations for inference configurations exposed in Studio."""

from dataclasses import dataclass, field
from enum import StrEnum
from importlib.resources.abc import Traversable
from pathlib import Path


class TaskType(StrEnum):
    """Supported semantic task types."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


@dataclass
class TaskSpec:
    """Describe a task using the identifiers produced by inference."""

    id: str
    type: TaskType
    classes: list[str] = field(default_factory=list)
    unit: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip() or "." in self.id:
            raise ValueError("Task id must be non-empty and cannot contain dots.")

        if not isinstance(self.type, TaskType):
            raise ValueError("Task type must be a TaskType.")

        if not isinstance(self.classes, list) or any(
            not isinstance(item, str) or not item.strip() or "." in item for item in self.classes
        ):
            raise ValueError("Class ids must be non-empty strings without dots.")

        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"Duplicate class id for task {self.id!r}.")

        if self.type == TaskType.REGRESSION and self.classes:
            raise ValueError("Regression tasks cannot declare classes.")

        if self.unit is not None and (
            self.type != TaskType.REGRESSION or not isinstance(self.unit, str) or not self.unit.strip()
        ):
            raise ValueError("Only regression tasks can declare a non-empty unit.")


@dataclass
class ModalitySpec:
    """Identify a semantic input modality."""

    id: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip() or "." in self.id:
            raise ValueError("Modality id must be non-empty and cannot contain dots.")


@dataclass
class SampleSpec:
    """Declare one local or packaged demonstration video and optional still image."""

    id: str
    video: Path | Traversable
    preview: Path | Traversable | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip() or any(char in self.id for char in "./\\"):
            raise ValueError("Sample id must be non-empty and cannot contain dots or path separators.")

        if not isinstance(self.video, Traversable) or (
            self.preview is not None and not isinstance(self.preview, Traversable)
        ):
            raise ValueError("Sample video and preview must be local file resources.")


@dataclass
class StudioConfig:
    """Declare one packaged inference configuration and its display strings."""

    inference_config: Path | Traversable
    tasks: list[TaskSpec]
    modalities: list[ModalitySpec]
    translations: dict[str, dict[str, str]] = field(default_factory=dict)
    samples: list[SampleSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        for label, items, kind in (
            ("task", self.tasks, TaskSpec),
            ("modality", self.modalities, ModalitySpec),
            ("sample", self.samples, SampleSpec),
        ):
            if not isinstance(items, list) or any(not isinstance(item, kind) for item in items):
                raise ValueError(f"Expected a list of {kind.__name__} declarations.")

            if len({item.id for item in items}) != len(items):
                raise ValueError(f"Duplicate {label} id.")
