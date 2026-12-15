# Ambivalence Recognition

Ambivalence Recognition — четырёхмодальный inference-пример TOMAR. Он выполняет
извлечение аудио-, face-, scene- и transcript-признаков, мультимодальное слияние
и XAI по сегментам через inference DAG Chimera ML. Это пример для
inference; готового сценария обучения TOMAR пакет не предоставляет.

Установите Studio и пакет примера.

```bash
python -m pip install "chimera-ml[studio]"
python -m pip install -e "./examples/ambivalence_recognition"
```

После публикации тега `v0.4.1` плагин можно установить из GitHub:

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/ambivalence_recognition"
```

Каноническая конфигурация использует [опубликованные checkpoints TOMAR на
Hugging Face](https://huggingface.co/markitantov/TOMAR) и постоянный кэш
`~/.cache/chimera_ml/checkpoints/`. Перед запуском установите FFmpeg и ffprobe.
[README примера](https://github.com/markitantov/chimera_ml/blob/main/examples/ambivalence_recognition/README.md)
описывает preprocessing, закреплённые revision и offline-режим с локальными путями.

Канонический pipeline использует Whisper large-v3-turbo с закреплённой revision
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9`; оригинальный large-v3 доступен при
согласованном переопределении имени модели и revision. Для face extraction
задано `frame_limit: 500` на сегмент; значение `null` обрабатывает все декодированные
face-кадры.

Запустите pipeline или обнаружьте его через Studio:

```bash
chimera-ml inference --input /path/to/video.mp4 \
  --config-path examples/ambivalence_recognition/configs/inference.yaml
chimera-ml studio
```

Шаг `ambivalence_recognition_build_segments_step` определяет границы по
длительности видео, в том числе при отсутствии аудиодорожки. Параметры по
умолчанию: `seg_max_length: 4`, `seg_shift: 2` и `seg_min_length: 1` секунды.
Шаг построения сегментов обязателен. Границы и `sample_id` общие для всех
четырёх модальностей. Face и Scene
используют один проход декодирования. Scene получает 16 кадров на сегмент,
при необходимости с повтором индексов. В памяти хранятся кадры сцены и
подготовленные тензоры лиц только для активных окон. Один и несколько
сегментов обрабатываются одним потоковым путём.

Для каждого сегмента TOMAR выдаёт отдельный прогноз и signed XAI deltas.
Studio показывает `predictions.segments` в режиме Raw и объединяет перекрытия
на шкале в режиме Aggregated. В сводке видео выводятся средние арифметические
вероятностей по сегментам. Итоговый класс определяется по наибольшему среднему.
Общая транскрипция строится по полной аудиодорожке. Для аудиопризнаков и
транскрипции сегмента используется его аудиосрез, в том числе для
единственного сегмента. Если срез охватывает всю дорожку, повторный запуск
Whisper не требуется. RoBERTa строит признаки по тексту сегмента.
