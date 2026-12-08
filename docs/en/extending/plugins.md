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

Register a lightweight module under the existing entry point group.

```toml
[project.entry-points."chimera_ml.inference_configs"]
weather = "my_plugin.studio_config:STUDIO_CONFIG"

[tool.setuptools.package-data]
"my_plugin.configs" = ["inference.yaml"]
```

```python
from importlib.resources import files
from chimera_ml.studio import ModalitySpec, StudioConfig, TaskSpec, TaskType

STUDIO_CONFIG = StudioConfig(
    inference_config=files("my_plugin.configs").joinpath("inference.yaml"),
    tasks=[TaskSpec("weather", TaskType.CLASSIFICATION, ["clear", "rain"])],
    modalities=[ModalitySpec("barometer")],
    translations={
        "en": {"name": "Weather station", "tasks.weather": "Weather"},
        "ru": {
            "name": "Метеостанция",
            "tasks.weather": "Погода",
            "tasks.weather.classes.clear": "Ясно",
            "tasks.weather.classes.rain": "Дождь",
        },
    },
)
```

Package the YAML resource, register its inference steps under `chimera_ml.plugins`, and install the plugin in the environment where Studio runs. The configured pipeline produces numerical results. For a mixed configuration, append `TaskSpec("temperature", TaskType.REGRESSION, unit="celsius")` to the task list and emit that quantity from the pipeline.

Task and modality IDs are case-sensitive and unique. Class IDs are unique within each task. IDs must be nonempty and cannot contain dots. Regression has no classes. Declare a unit only when known and keep it consistent with inference. Predictions and XAI share the same source `task` in output metadata. XAI metadata for indexed classification outputs also supplies `class_id`. Keep tensor indices and values intact.

The flat translation keys are `name`, `tasks.<id>`, `tasks.<id>.classes.<id>`, and `modalities.<id>`. Studio tries the current plugin locale, a generic Studio translation where applicable, the English plugin entry, and the original label. Class translations are task-scoped. Invalid optional translations generate diagnostics. The original `INFERENCE_CONFIG = (display_name, resource_path)` pair and local YAML remain supported.
Use the original modality IDs in both lists and translation keys. Plugin labels take precedence over shared labels.

```python
modalities = [ModalitySpec(id="a_features")]
translations = {
    "en": {"modalities.a_features": "Audio"},
    "ru": {"modalities.a_features": "Аудио"},
}
```
