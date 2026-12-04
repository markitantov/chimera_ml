# Ambivalence Recognition

Ambivalence Recognition — четырёхмодальный inference-пример TOMAR. Он выполняет
извлечение аудио-, face-, scene- и transcript-признаков, мультимодальное слияние
и XAI через inference DAG Chimera ML на уровне всего видео. Это пример для
inference; готового сценария обучения TOMAR пакет не предоставляет.

Установите Studio и inference extra примера:

```bash
python -m pip install "chimera-ml[studio]"
python -m pip install "./examples/ambivalence_recognition[inference]"
```

После публикации тега `v0.4.0` плагин можно установить из GitHub:

```bash
python -m pip install "chimera-ml-ambivalence-recognition[inference] @ git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/ambivalence_recognition"
```

Каноническая конфигурация использует [опубликованные checkpoints TOMAR на
Hugging Face](https://huggingface.co/markitantov/TOMAR) и постоянный кэш
`~/.cache/chimera_ml/checkpoints/`. Перед запуском установите FFmpeg и ffprobe.
[README примера](https://github.com/markitantov/chimera_ml/blob/main/examples/ambivalence_recognition/README.md)
описывает preprocessing, закреплённые revision и offline-режим с локальными путями.

Запустите pipeline или обнаружьте его через Studio:

```bash
chimera-ml inference --input /path/to/video.mp4 \
  --config-path examples/ambivalence_recognition/configs/inference.yaml
chimera-ml studio
```

Результат — video-level prediction Absence/Presence, доступность модальностей,
транскрипция и signed XAI deltas для четырёх модальностей.
