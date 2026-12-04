# Установка

## Требования и варианты установки

CHIMERA-ML поддерживает Python `>=3.12`. Минимальные версии PyTorch зависят от Python: 2.4 для 3.12, 2.6 для 3.13 и 2.9 для 3.14, NumPy, PyYAML, Typer, tqdm, matplotlib, MLflow, Optuna и requests. CUDA-сборка и драйвер PyTorch выбираются под конкретную машину; CHIMERA-ML не устанавливает драйвер CUDA.

Установка опубликованного пакета в виртуальное окружение:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install chimera-ml
```

Windows PowerShell (Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "chimera-ml[studio]"
```

Доступны две равнозначные точки входа:

```bash
chimera-ml --help
chimera_ml --help
```

Для разработки репозитория:

```bash
poetry install --with dev,docs
poetry run chimera-ml doctor
```

Группа `docs` нужна только для сборки документации. У плагинов из примеров есть собственные зависимости; например:

```bash
python -m pip install ./examples/va_estimation
```

Это устанавливает точку входа `chimera_ml.plugins` и делает фабрики плагина доступными при запуске процесса. Датасет и файлы признаков не скачиваются; пути к ним нужно подготовить отдельно.

## Проверка окружения

```bash
chimera-ml doctor
chimera-ml plugins list
chimera-ml registry list
```

`doctor` показывает версии Python и PyTorch, доступность CUDA, наличие MLflow, количество реестров и плагинов. `plugins list` показывает точки входа, а `registry list` — реально загруженные ключи.

## Воспроизводимость зависимостей

Диапазоны версий в метаданных пакета описывают поддерживаемые установки. `poetry.lock` фиксирует воспроизводимое окружение разработки и используется CI в locked-режиме. Для научного эксперимента следует сохранять собственную фиксацию окружения рядом с чекпоинтами; lock разработки не заменяет снимок эксперимента. CI также отдельно проверяет наборы lowest-direct и latest, не зависящие от lock-файла.

## CPU и CUDA

`train.params.device` обычно принимает `cuda` или `cpu`. Trainer переходит на CPU, если CUDA недоступна. `mixed_precision: true` включает AMP и масштабирование градиентов только на CUDA; на CPU сохраняется полная точность.

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Для GPU нужны совместимые CUDA-сборка PyTorch и драйвер. Режим CPU подходит для проверки конфигурации и регистрации плагинов.

## Особенности платформ

Ядро и smoke-проверки Studio запускаются на Ubuntu x86_64, Windows x86_64 и
macOS Apple Silicon с Python 3.12. Перед установкой плагина примера установите
сборку PyTorch, соответствующую машине. Ядро не устанавливает драйвер NVIDIA,
CUDA Toolkit или runtime Apple GPU.

Для Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "chimera-ml[studio]"
```

На Ubuntu с NVIDIA установите CUDA-сборку PyTorch, рекомендованную
[селектором PyTorch](https://pytorch.org/get-started/locally/), и проверьте
`nvidia-smi`, `torch.cuda.is_available()` и `chimera-ml doctor` перед
использованием `--device cuda`. На Windows нужны совместимый драйвер NVIDIA и
соответствующая сборка PyTorch. `auto` выбирает CUDA только когда PyTorch
сообщает о её доступности; CLI не переименовывает явно запрошенное недоступное
устройство в другое.

На macOS Apple Silicon используйте сборку PyTorch для macOS. Текущий контракт
инференса явно поддерживает `cpu` и `cuda`; MPS не заявляется рабочим режимом по
умолчанию, поскольку полные pipeline примеров и XAI не проверены на Apple GPU.
До такой проверки используйте `--device cpu`.

Для аудио-видео примеров нужны системные `ffmpeg` и `ffprobe` в `PATH`.
Сначала используется `torchcodec`, если доступен совместимый runtime FFmpeg;
fallback примера вызывает FFmpeg напрямую и декодирует временный WAV имеющимся
аудио backend. Аргументы subprocess передаются как пути, поэтому поддерживаются
пробелы и Unicode в именах файлов.

Пример Ambivalence Recognition использует переносимый backend
`mamba-ssm-macos==1.0.2`. Его дополнительные CUDA-расширения
(`selective_scan_cuda` и `causal_conv1d`) не входят в portable-установку, поэтому
сам импорт `mamba_ssm` не доказывает использование оптимизированных CUDA-ядер.
Официальный `mamba-ssm` не устанавливается одновременно: оба дистрибутива
предоставляют namespace `mamba_ssm`. Оптимизированный backend остаётся отдельным
экспериментом до строгой проверки checkpoint и численной эквивалентности.

CI репозитория проверяет установку ядра и Studio на Ubuntu, Windows и macOS, а
также запускает лёгкие CPU-проверки после совместной установки всех четырёх
примеров. Проверяются обнаружение плагинов, Registry, упакованные inference
configurations, построение DAG, очистка временного `work_dir` и FFmpeg fallback
без скачивания checkpoints. Это проверки установки и интеграции, а не качества
моделей.

Реальный model-level inference с оригинальными локальными checkpoints выполнен
на Ubuntu. CUDA физически проверена в окружении с RTX 4080. Windows CUDA,
инференс на macOS и MPS остаются непроверенными; smoke jobs CI не подтверждают
работу этих устройств. CI также открывает установленную Studio в headless
Chromium на Windows и macOS; это проверка запуска и загрузки страницы, а не
полный inference или screenshot acceptance.

## Основные точки входа CLI

```text
chimera-ml validate-config --config-path CONFIG.yaml
chimera-ml doctor
chimera-ml train --config-path CONFIG.yaml
chimera-ml eval --config-path CONFIG.yaml --checkpoint-path CHECKPOINT.pt [--with-features]
chimera-ml inference --input INPUT --config-path INFERENCE.yaml [--output OUTPUT.json] [--device auto|cpu|cuda] [--work-dir DIR]
chimera-ml sweep --base-config CONFIG.yaml --sweep-config SWEEP.yaml [--dry-run]
chimera-ml registry list [--type TYPE]
chimera-ml plugins list [--group chimera_ml.plugins]
```

Для отслеживания MLflow нужны MLflow и локальный или доступный URI отслеживания; Optuna нужен для `method: optuna`; колбэк Telegram дополнительно требует `TELEGRAM_BOT_TOKEN` и `TELEGRAM_CHAT_ID`.

## Необязательный интерфейс Studio

Поддерживается Python 3.12–3.14. Интерфейс устанавливается отдельным extra:

```bash
pip install "chimera-ml[studio]"
chimera-ml studio
```

Studio добавляет Gradio, Plotly и Jinja2; ядро не требует UI-зависимостей. Для waveform установите системные FFmpeg и ffprobe. Плагины примеров задают дополнительные, иногда фиксированные версии model-зависимостей. Для первого видеоинференса с готовыми моделями следуйте [Быстрому старту Studio](../inference/studio.md): в нём описаны установка примеров без editable-режима, FFmpeg, обнаружение плагинов и YAML, а также интерфейс.

Готовые задачи inference требуют отдельной установки example plugins. Их wheels содержат YAML-конфигурации, которые Studio обнаруживает автоматически из любого рабочего каталога. Один `chimera-ml[studio]` открывает пустой список задач; VA Estimation не предоставляет готовую задачу inference. Команды установки по Git URL и из локального клона приведены в быстром старте выше.
