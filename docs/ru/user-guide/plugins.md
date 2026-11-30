# Создание плагина

Плагин — это пакет Python, содержащий функцию регистрации и объявленный в группе
точек входа `chimera_ml.plugins`. При загрузке Chimera ML находит такие точки
входа, импортирует указанные модули и вызывает их функции регистрации.

~~~text
my-plugin/
├── pyproject.toml
└── src/
    └── my_plugin/
        ├── __init__.py
        ├── my_plugin_plugin.py
        └── components.py
~~~

~~~toml
[project.entry-points."chimera_ml.plugins"]
my_plugin = "my_plugin.my_plugin_plugin:register"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
include = ["my_plugin*"]
~~~

~~~python
from chimera_ml.core import MODELS


def register():
    from my_plugin import components  # импортирует декораторы реестра
~~~

Регистрируйте модели, наборы данных, функции потерь, метрики, колбэки, функции
формирования батчей, логгеры и шаги инференса в соответствующих реестрах.
Принимайте `BuildContext` только тогда, когда фабрике действительно нужны
зависимости или метаданные текущего построения.

~~~bash
python -m pip install -e my-plugin
chimera-ml plugins list
chimera-ml registry list --type models
~~~

Проверяйте обнаружение плагина, параметры фабрик и границы выполнения тестами.
Дублирующиеся ключи реестра отклоняются, а ошибки загрузки плагинов выдаются как
предупреждения, чтобы одна неисправная интеграция не скрывала диагностическую
информацию о запуске.
