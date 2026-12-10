# Создание плагина

Группа обнаружения — `chimera_ml.plugins`. Минимальный плагин модели:

```text
my_chimera_plugin/
├── pyproject.toml
└── src/my_chimera_plugin/
    ├── __init__.py
    └── model.py
```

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

```python
# src/my_chimera_plugin/__init__.py
from . import model


def register() -> None:
    return None
```

```python
# src/my_chimera_plugin/model.py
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

```bash
python -m pip install -e my_chimera_plugin
chimera-ml plugins list
chimera-ml registry list --type models
```

После установки YAML может использовать `model: {name: plugin_model, params: {input_dim: 16, output_dim: 2}}`. Точка входа загружается в новом процессе CLI; декоратора в интерактивной сессии недостаточно.

## Конфигурация плагина для Studio {#studio-plugin-configuration}

Этот пример регистрирует шаг инференса и включает конфигурацию YAML в пакет. Поместите файлы в каталог `weather-example`.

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

Установите пакет из родительского каталога в окружение с Chimera ML 0.4.0 и дополнением Studio. Запустите Studio из любого каталога. Выберите **Метеостанция**, загрузите видео и запустите инференс. Для демонстрации интеграции пример возвращает фиксированную температуру.

```bash
python -m pip install ./weather-example
chimera-ml plugins list
chimera-ml registry list --type inference_steps
chimera-ml studio
```

Группа `chimera_ml.plugins` загружает функции регистрации. Группа `chimera_ml.inference_configs` принимает фабрику `StudioConfig`, готовый объект `STUDIO_CONFIG` или прежнюю пару `INFERENCE_CONFIG = (display_name, yaml_resource)`. Имена объектов в точках входа условны. Регистрацию и конфигурацию можно разместить в разных модулях. Создавайте модели при запуске инференса.

| Объявление | Параметры |
| --- | --- |
| `StudioConfig` | `inference_config`, `tasks`, `modalities`, необязательные `translations` и `samples` |
| `TaskSpec` | `id`, `type` (`TaskType.CLASSIFICATION` или `TaskType.REGRESSION`), необязательные `classes` и `unit` |
| `ModalitySpec` | `id` |
| `SampleSpec` | `id`, `video`, необязательный `preview` |

Идентификаторы задач и модальностей чувствительны к регистру и уникальны в своих списках. Идентификаторы классов уникальны внутри задачи. Эти идентификаторы не могут быть пустыми или содержать точки. Для регрессии можно указать единицу измерения, для классификации — идентификаторы классов. Согласуйте их с метаданными предсказаний и XAI. См. [справочник API](../api/inference.md#studio-declarations).

Используйте плоские ключи переводов `name`, `tasks.<id>`, `tasks.<id>.classes.<id>`, `modalities.<id>` и `steps.<id>`. Переводы специфичных для примера единиц задаются ключом `units.<unit>`. Суффикс должен точно совпадать со строкой единицы из результата или декларации задачи, включая пробелы и знаки препинания. Для шага нужен точный идентификатор узла верхнего уровня: явный `id` из YAML, а при его отсутствии — регистрационное `name`. В этом примере ключ — `steps.read_temperature`. Обычный порядок поиска: текущий язык плагина, текущий язык общих строк, английский плагина, общий английский, затем исходная подпись. Общие подписи шагов ищутся по регистрационному имени встроенного шага. В списке конфигураций используется перевод `name`, а при его отсутствии — имя, полученное при обнаружении. Неизвестные и некорректные записи отображаются в диагностике.

Для YAML используйте файловый путь, например результат `files()` в установленном wheel. Для медиа галереи подходят `Path` и ресурсы `Traversable` из `importlib.resources`. Идентификаторы карточек действуют в пределах конфигурации отдельно от `sample_id` инференса. Включайте только ролики, которые вправе распространять, и небольшие JPEG, PNG или WebP (до 256 КиБ). Studio задаёт карточкам общие локализованные доступные подписи. При отсутствии примеров галерея скрыта. См. [описание галереи](../inference/studio.md#demo-videos).
