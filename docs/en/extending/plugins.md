# Authoring a plugin

The discovery group is `chimera_ml.plugins`. A complete minimal model plugin is:

```text
my_chimera_plugin/
├── pyproject.toml
└── src/my_chimera_plugin/
    ├── __init__.py
    └── model.py
```

`pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "my-chimera-plugin"
version = "0.1.0"
dependencies = ["chimera-ml"]

[project.entry-points."chimera_ml.plugins"]
my_chimera_plugin = "my_chimera_plugin:register"

[tool.setuptools.packages.find]
where = ["src"]
```

`src/my_chimera_plugin/__init__.py`:

```python
from . import model


def register() -> None:
    # Importing model executes the registry decorator.
    return None
```

`src/my_chimera_plugin/model.py`:

```python
import torch
from torch import nn
from chimera_ml.core import Batch, MODELS, ModelOutput
from chimera_ml.models import BaseModel


class PluginModel(BaseModel):
    def __init__(self, input_dim: int, output_dim: int = 1):
        super().__init__()
        self.head = nn.Linear(input_dim, output_dim)

    def forward(self, batch: Batch) -> ModelOutput:
        return ModelOutput(preds=self.head(batch.inputs["features"]))


@MODELS.register("plugin_model")
def plugin_model(**params):
    return PluginModel(**params)
```

Install and verify in the CLI environment:

```bash
python -m pip install -e my_chimera_plugin
chimera-ml plugins list
chimera-ml registry list --type models
```

Then use `model: {name: plugin_model, params: {input_dim: 16, output_dim: 2}}`. The entry point is loaded in a new process; a decorator run only in an interactive Python session is not enough for `chimera-ml train`.

## Studio plugin configuration

This example registers one inference step and packages a YAML file. Put these files in a directory called `weather-example`.

```text
weather-example/
├── pyproject.toml
└── src/weather_example/
    ├── __init__.py  # empty
    ├── plugin.py
    └── inference.yaml
```

`pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "weather-example"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["chimera-ml>=0.4.0"]

[project.entry-points."chimera_ml.plugins"]
weather_example = "weather_example.plugin:register"

[project.entry-points."chimera_ml.inference_configs"]
weather_example = "weather_example.plugin:get_studio_config"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
weather_example = ["inference.yaml"]
```

`src/weather_example/plugin.py`

```python
from __future__ import annotations

from importlib.resources import files
from typing import TYPE_CHECKING

from chimera_ml.core import INFERENCE_STEPS

if TYPE_CHECKING:
    from chimera_ml.inference import InferenceContext
    from chimera_ml.studio import StudioConfig


class ReadTemperatureStep:
    def run(self, ctx: InferenceContext) -> InferenceContext:
        ctx.set_artifact("predictions", {"temperature": 18.5})
        return ctx


def register() -> None:
    INFERENCE_STEPS.register("weather_read_temperature_step")(ReadTemperatureStep)


def get_studio_config() -> StudioConfig:
    from chimera_ml.studio import StudioConfig, TaskSpec, TaskType

    return StudioConfig(
        inference_config=files("weather_example").joinpath("inference.yaml"),
        tasks=[TaskSpec("temperature", TaskType.REGRESSION, unit="°C")],
        modalities=[],
        translations={
            "en": {
                "name": "Weather station",
                "tasks.temperature": "Temperature",
                "steps.read_temperature": "Reading temperature",
            },
            "ru": {
                "name": "Метеостанция",
                "tasks.temperature": "Температура",
                "steps.read_temperature": "Чтение температуры",
            },
        },
    )
```

`src/weather_example/inference.yaml`

```yaml
pipeline:
  name: weather_example
steps:
  - id: read_temperature
    name: weather_read_temperature_step
  - name: print_json_predictions_step
```

Install the package from its parent directory into an environment that already has Chimera ML 0.4.0 with the Studio extra. Start Studio from any directory. Select **Weather station**, upload a video and run inference. The example returns a fixed temperature to demonstrate the integration.

```bash
python -m pip install ./weather-example
chimera-ml plugins list
chimera-ml registry list --type inference_steps
chimera-ml studio
```

The `chimera_ml.plugins` group loads registration callables. The `chimera_ml.inference_configs` group accepts a factory returning `StudioConfig`, a direct `STUDIO_CONFIG` object, or the legacy `INFERENCE_CONFIG = (display_name, yaml_resource)` pair. These names are conventions for entry-point targets. A plugin can put registration and configuration in separate modules. Keep discovery lightweight and construct models during inference.

| Declaration | Inputs |
| --- | --- |
| `StudioConfig` | `inference_config`, `tasks`, `modalities`, optional `translations` and `samples` |
| `TaskSpec` | `id`, `type` (`TaskType.CLASSIFICATION` or `TaskType.REGRESSION`), optional `classes` and `unit` |
| `ModalitySpec` | `id` |
| `SampleSpec` | `id`, `video`, optional `preview` |

Task and modality IDs are case-sensitive and unique in their lists. Class IDs are unique within a task. These IDs are nonempty and cannot contain dots. Regression tasks can declare a unit. Classification tasks can declare class IDs. Match these IDs to the pipeline's prediction and XAI metadata. See the [API reference](../api/inference.md#studio-declarations).

Use `name`, `tasks.<id>`, `tasks.<id>.classes.<id>`, `modalities.<id>`, and `steps.<id>` as flat translation keys. Use `units.<unit>` for example-specific units. The suffix must match the unit string returned by the pipeline or declared in the task, including spaces and punctuation. For a step, use the exact top-level DAG node ID, which is its explicit YAML `id` when present and its registry `name` otherwise. Here the translation key is `steps.read_temperature`. The usual order is current plugin locale, current shared locale, English plugin, English shared, then the supplied display fallback. Shared step labels resolve by built-in registry name. The configuration selector uses the localized plugin `name`, falling back to the discovered label. Unknown or invalid translation entries produce diagnostics.

Use a filesystem `Path` for the YAML, such as the path returned by `files()` in an installed wheel. For optional gallery media, use `Path` or resource `Traversable` objects from `importlib.resources`. Sample IDs identify cards within a configuration and are independent of inference `sample_id` values. Include small JPEG, PNG, or WebP previews (up to 256 KiB) and videos you are allowed to distribute. Studio uses common localized accessible labels for the cards. With no samples, the gallery is hidden. See [the demo gallery guide](../inference/studio.md#demo-videos) for the maintained examples.
