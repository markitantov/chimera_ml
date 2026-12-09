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

Регистрацию и метаданные Studio удобно хранить в одном лёгком модуле. Плагины с раздельными объявлениями по-прежнему поддерживаются.

```text
example/
  configs/
    inference.yaml
  src/
    example/
      plugin.py
  pyproject.toml
```

```toml
[project.entry-points."chimera_ml.plugins"]
weather = "example.plugin:register"

[project.entry-points."chimera_ml.inference_configs"]
weather = "example.plugin:get_studio_config"

[tool.setuptools.package-dir]
"example.configs" = "configs"

[tool.setuptools.package-data]
"example.configs" = ["inference.yaml"]
example = ["media/demo.mp4", "media/demo.jpg"]
```

```python
from __future__ import annotations

from importlib import import_module
from importlib.resources import files

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chimera_ml.studio import StudioConfig


def register() -> None:
    import_module("example.inference_steps")

def get_studio_config() -> StudioConfig:
    from chimera_ml.studio import ModalitySpec, SampleSpec, StudioConfig, TaskSpec, TaskType

    media = files("example").joinpath("media")
    return StudioConfig(
        inference_config=files("example.configs").joinpath("inference.yaml"),
        tasks=[TaskSpec("weather", TaskType.CLASSIFICATION, ["clear", "rain"])],
        modalities=[ModalitySpec("barometer")],
        translations={
            "en": {
                "name": "Weather station",
                "tasks.weather": "Weather",
                "steps.measure_weather": "Measuring weather",
            },
            "ru": {
                "name": "Метеостанция",
                "tasks.weather": "Погода",
                "steps.measure_weather": "Измерение погоды",
                "tasks.weather.classes.clear": "Ясно",
                "tasks.weather.classes.rain": "Дождь",
            },
        },
        samples=[SampleSpec("demo_01", media / "demo.mp4", media / "demo.jpg")],
    )
```

Studio поддерживает типизированную фабрику `get_studio_config() -> StudioConfig`, прямое объявление `STUDIO_CONFIG` и прежнюю двухэлементную пару `INFERENCE_CONFIG`. Импорт модуля и фабрика оставляют создание моделей и чтение видео операциям, которым они нужны.

`SampleSpec(id, video, preview=None)` принимает локальный `Path` или упакованный ресурс `Traversable`. ID уникален в пределах конфигурации и отделён от sample IDs распознавания. Карточка показывает кадр с общей доступной подписью. Задачи без галереи оставляют `samples=[]`. Включайте в дистрибутивы только материалы с разрешением на распространение. Для превью используйте небольшие JPEG, PNG или WebP с реальным кадром (до 256 КиБ). Галерея читает эти кадры и открывает полное видео только при выборе.

Ключ `steps.<id>` использует точный ID узла верхнего уровня из YAML. Явный `id` имеет приоритет над `name`, поэтому у двух узлов одного типа могут быть разные подписи. Для общего перевода встроенного шага Studio использует имя из реестра. В примере узел называется `measure_weather`.

Включите YAML в пакет, зарегистрируйте шаги в `chimera_ml.plugins` и установите плагин в окружение Studio. Численные результаты выдаёт inference pipeline. Для смешанной конфигурации добавьте в массив `TaskSpec("temperature", TaskType.REGRESSION, unit="celsius")` и возвращайте эту величину из pipeline.

Идентификаторы задач и модальностей уникальны с учётом регистра, классы уникальны в пределах задачи. Идентификаторы должны быть непустыми и не содержать точек. В регрессии классов нет. Известная единица должна совпадать с единицей в результатах. Предсказания и XAI используют одинаковый исходный `task`. Для индексированных классификационных выходов XAI задайте `class_id` в метаданных исходного выхода. Индексы и численные данные сохраняются.

Поддерживаются плоские ключи `name`, `tasks.<id>`, `tasks.<id>.classes.<id>`, `modalities.<id>` и `steps.<id>`. Studio последовательно ищет перевод плагина и общий перевод на текущем языке, затем повторяет поиск на английском и использует читаемое исходное имя. Переводы классов ограничены задачей. Ошибки в необязательных переводах видны в диагностике. Исходная пара `INFERENCE_CONFIG = (display_name, resource_path)` и локальный YAML по-прежнему поддерживаются.
Используйте исходные идентификаторы модальностей. Переводы плагина имеют приоритет над общими.

```python
modalities = [ModalitySpec(id="a_features")]
translations = {
    "en": {"modalities.a_features": "Audio"},
    "ru": {"modalities.a_features": "Аудио"},
}
```
