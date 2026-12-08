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
        super().__init__(); self.head = nn.Linear(input_dim, output_dim)
    def forward(self, batch: Batch) -> ModelOutput:
        return ModelOutput(preds=self.head(batch.inputs["features"]))
@MODELS.register("plugin_model")
def plugin_model(**params): return PluginModel(**params)
```

```bash
python -m pip install -e my_chimera_plugin
chimera-ml plugins list
chimera-ml registry list --type models
```

После установки YAML может использовать `model: {name: plugin_model, params: {input_dim: 16, output_dim: 2}}`. Точка входа загружается в новом процессе CLI; декоратора в интерактивной сессии недостаточно.

## Конфигурация плагина для Studio

Подключите лёгкий модуль через существующую группу entry points.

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

Включите YAML в пакет, зарегистрируйте шаги в `chimera_ml.plugins` и установите плагин в окружение Studio. Численные результаты выдаёт inference pipeline. Для смешанной конфигурации добавьте в массив `TaskSpec("temperature", TaskType.REGRESSION, unit="celsius")` и возвращайте эту величину из pipeline.

Идентификаторы задач и модальностей уникальны с учётом регистра, классы уникальны в пределах задачи. Идентификаторы должны быть непустыми и не содержать точек. В регрессии классов нет. Известная единица должна совпадать с единицей в результатах. Предсказания и XAI используют одинаковый исходный `task`. Для индексированных классификационных выходов XAI задайте `class_id` в метаданных исходного выхода. Индексы и численные данные сохраняются.

Поддерживаются плоские ключи `name`, `tasks.<id>`, `tasks.<id>.classes.<id>` и `modalities.<id>`. Studio ищет перевод текущего языка, применимый общий перевод, английскую подпись плагина и исходное название. Переводы классов ограничены задачей. Ошибки в необязательных переводах видны в диагностике. Исходная пара `INFERENCE_CONFIG = (display_name, resource_path)` и локальный YAML по-прежнему поддерживаются.
Используйте исходные идентификаторы модальностей. Переводы плагина имеют приоритет над общими.

```python
modalities = [ModalitySpec(id="a_features")]
translations = {
    "en": {"modalities.a_features": "Audio"},
    "ru": {"modalities.a_features": "Аудио"},
}
```
