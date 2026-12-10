# Справочник CLI

Исполняемый файл — `chimera-ml`; псевдоним `chimera_ml` указывает на то же приложение Typer.
Посмотрите справку установленной версии командой `chimera-ml --help`.

## validate-config

~~~text
chimera-ml validate-config --config-path CONFIG_PATH
chimera-ml validate-config -c CONFIG_PATH [--require-experiment-name | --no-require-experiment-name]
~~~

Проверяет YAML эксперимента на уровне фреймворка без запуска обучения. По умолчанию
требуется `experiment_info.params.experiment_name` (флаг `--require-experiment-name` включён); `--no-require-experiment-name` отключает это требование. `--config-path`/`-c` обязателен.

## doctor

~~~text
chimera-ml doctor [--plugin-group GROUP]
~~~

Печатает сведения о Python, платформе, PyTorch, CUDA, MLflow, реестрах и точках
входа. Группа по умолчанию — `chimera_ml.plugins`.

## train

~~~text
chimera-ml train --config-path CONFIG_PATH
chimera-ml train -c CONFIG_PATH
~~~

`--config-path`/`-c` обязателен. Команда строит компоненты из реестров и вызывает `Trainer.fit`.

## eval

~~~text
chimera-ml eval --config-path CONFIG_PATH --checkpoint-path CHECKPOINT_PATH [--with-features]
~~~

`--config-path`/`-c` и `--checkpoint-path` обязательны. `--with-features` запрашивает у `Trainer.evaluate` кэширование признаков. По умолчанию параметр равен `None`, кэширование выключено.

~~~bash
chimera-ml eval -c test.yaml --checkpoint-path checkpoints/last.pt
~~~

## inference

~~~text
chimera-ml inference --input INPUT_PATH [--output OUTPUT_PATH] --config-path CONFIG_PATH [--device auto|cpu|cuda|mps] [--work-dir WORK_DIR]
~~~

Короткие параметры: `-i`, `-o`, `-c`. `input` и `config-path` обязательны. `output` может
переопределить существующий `write_json_predictions_step` в любом режиме. Создать этот шаг автоматически можно только в последовательном конвейере; параллельный конвейер должен объявить его и зависимости в YAML.

`--output`, `--device` и `--work-dir` по умолчанию равны `None`. Без `--output` шаги вывода YAML не изменяются. Без `--device` используется `runtime.device` из YAML, а при его отсутствии — `auto`. Без `--work-dir` создаётся новый временный рабочий каталог.

## sweep

~~~text
chimera-ml sweep --base-config BASE_CONFIG --sweep-config SWEEP_CONFIG [--sweep-name NAME] [--max-trials N] [--dry-run]
~~~

Короткие параметры: `-b`, `-s`, `-n`. `--base-config` и `--sweep-config` обязательны. `--sweep-name` и `--max-trials` по умолчанию равны `None`: метка перебора — `sweep`, ограничение числа trials со стороны CLI отсутствует. Заданный `max-trials` должен быть не меньше 1. `--dry-run` по умолчанию равен `False`. Подробности
см. в разделе [Переборы](../user-guide/sweeps.md).

## registry list

~~~text
chimera-ml registry list [--type TYPE]
~~~

`TYPE`: `datamodules`, `models`, `losses`, `metrics`, `optimizers`, `schedulers`, `callbacks`,
`collates`, `loggers` или `inference_steps`. Без `--type` (по умолчанию `None`) выводятся все реестры.

## plugins list

~~~text
chimera-ml plugins list [--group GROUP]
~~~

Группа по умолчанию — `chimera_ml.plugins`. Вложенные команды имеют форму
`command subcommand`.

## studio

Установите `chimera-ml[studio]` и нужные плагины примеров, затем выполните:

```bash
chimera-ml studio
```

Все параметры Studio необязательны:

```text
chimera-ml studio [--config-path PATH]... [--search-root DIRECTORY] [--host HOST] [--port PORT] [--share]
```

По умолчанию Studio обнаруживает inference configurations установленных Python-плагинов через `chimera_ml.inference_configs` и рекурсивно ищет локальные `inference.yaml` в каталоге `examples`. Для установленных задач не нужны клон репозитория и определённый рабочий каталог. В списке отображаются человекочитаемые названия задач; конфигурации с одинаковым разобранным содержимым YAML показываются один раз. Ключи зарегистрированных шагов, включая prediction step внутри `xai_step`, проверяются без создания моделей и скачивания весов. Некорректные или недоступные задачи исключаются с поясняющей диагностикой.

Если доступных конфигураций нет, список показывает **No inference tasks found**, кнопка **Run inference** отключена, а Studio выводит пояснение об установке плагинов и ссылку на быстрый старт.

| Параметр | По умолчанию | Назначение |
| --- | --- | --- |
| `--config-path`, `-c` | Не задан | Явные пути YAML **заменяют** автоматическое обнаружение, включая локальный поиск. Можно повторять; порядок сохраняется, дубликаты удаляются. |
| `--search-root` | `examples` | Каталог рекурсивного поиска локальных `inference.yaml` в дополнение к установленным задачам. Относительные пути отсчитываются от рабочего каталога. Не используется при явно заданных конфигурациях. |
| `--host` | Не задан (`None`) | Адрес сервера; без параметра используются настройки по умолчанию и переменные окружения Gradio. |
| `--port` | Не задан (`None`) | Порт сервера; без параметра используются настройки по умолчанию и переменные окружения Gradio. |
| `--share` | `False` | Создать публичную ссылку Gradio. |

Устройство inference выбирается в интерфейсе Studio; у этой команды нет параметра `--device`. Для пользовательских конвейеров:

```bash
chimera-ml studio -c /path/to/first.yaml -c /path/to/second.yaml
chimera-ml studio --search-root /path/to/pipelines --host 127.0.0.1 --port 7860
```

См. [быстрый старт Studio](../inference/studio.md).
