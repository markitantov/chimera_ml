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

## Задачи Studio в пакете

Для готовой задачи inference добавьте отдельную точку входа `chimera_ml.inference_configs`. Регистрацию фабрик шагов через `chimera_ml.plugins` сохраните. Studio загружает пару `(display_name, resource_path)`, не вызывая фабрики. Храните единственный канонический YAML в каталоге `configs/` примера. При установке сопоставьте его пространству имён пакета:

```toml
[project.entry-points."chimera_ml.inference_configs"]
my_task = "my_plugin.studio_config:INFERENCE_CONFIG"

[tool.setuptools]
package-dir = {"" = "src", "my_plugin.configs" = "configs"}

[tool.setuptools.package-data]
"my_plugin.configs" = ["inference.yaml"]
```

```python
# setup.py: discover code packages and add the configuration namespace.
from setuptools import find_namespace_packages, setup

setup(packages=[*find_namespace_packages(where="src", include=["my_plugin*"]), "my_plugin.configs"])
```

```python
# src/my_plugin/studio_config.py
from importlib.resources import files

INFERENCE_CONFIG = ("My task", files("my_plugin.configs").joinpath("inference.yaml"))
```

Контракт из двух элементов сохраняется. Третьим элементом можно передать необязательный словарь оформления конкретной конфигурации.

```python
INFERENCE_CONFIG = (
    "Weather station",
    files("my_plugin.configs").joinpath("inference.yaml"),
    {
        "display_names": {"ru": "Метеостанция"},
        "xai_task_aliases": {"station_weather": "weather"},
        "translations": {
            "ru": {
                "tasks": {"weather": "Погода"},
                "outputs": {"index": "Индекс станции"},
                "classes": {"Clear": "Ясно"},
                "units": {"sensor marks": "деления датчика"},
                "modalities": {"barometer": "Барометр"},
                "axes": {"weather": "Вероятность ясной погоды"},
            }
        },
    },
)
```

В ключах словарей используйте исходные идентификаторы. В `tasks` и `axes` это поле `task` из метаданных выхода или идентификатор из пути исходного поля при отсутствии метаданных. Заголовки итоговых результатов используют пути полей результата. В `outputs` используйте полный ключ регрессионного выхода или развёрнутый ключ XAI, в том числе числовой ключ в виде строки. В `classes` используйте ключ исходного класса в предсказании и объявленную подпись класса в метаданных XAI. В `units` и `modalities` указывайте исходные единицы и идентификаторы модальностей. `axes` задаёт отображаемое название величины предсказания, а единица берётся из данных.

Studio связывает XAI и предсказания по исходному идентификатору задачи. Если для одной задачи источники метаданных используют разные идентификаторы, укажите соответствие в `xai_task_aliases`. Если задаче принадлежат несколько независимых групп предсказаний, XAI связывается с группой только при однозначном совпадении ключа выхода. Для остальных групп XAI доступен отдельный пункт **только XAI** в селекторе **Задача**. Селектор управляет обоими графиками и представлением сегментов. **Выход / класс XAI** меняет только объяснение.

Метаданные могут быть частичными. При отсутствии перевода Studio использует исходную подпись, а общие термины интерфейса и единицы переводит в соответствующем контексте. Произвольный текст модели сохраняется, а классы переводятся только по явной настройке плагина. Метаданные применяются в пределах одной конфигурации. Ошибка в оформлении отображается в диагностике, остальные доступные подписи сохраняются. Локальные YAML и явный `--config-path` работают без метаданных. Для явного пути к копии установленного YAML Studio использует метаданные плагина и запускает конфигурацию по указанному пути.
