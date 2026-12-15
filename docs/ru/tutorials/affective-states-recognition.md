# Распознавание аффективных состояний

Для этого примера требуется Chimera ML 0.4.1 или новее.

## Задача и проект



Плагин распознаёт семь эмоций и три тональных класса по аудио-, видео- и текстовым данным. Ключ
модели — `lefsa_model`; её тензор предсказаний содержит сначала логиты эмоций,
затем логиты тональности. Инференс отдельно применяет softmax и создаёт
описанный ниже артефакт `predictions`.

## Установка и подготовка данных

~~~bash
python -m pip install chimera-ml
python -m pip install -e ./examples/affective_states_recognition
chimera-ml plugins list
chimera-ml registry list --type datamodules
chimera-ml registry list --type inference_steps
chimera-ml validate-config --config-path examples/affective_states_recognition/configs/multimodal_train.yaml
~~~

Для обучения нужны подготовленные CMU-MOSEI, MELD или RAMAS, CSV с разметкой,
pickle-файл VAD, столбцы транскрипции/ASR и кэш признаков. Пути в поставляемом
YAML являются заполнителями: замените `features_root`, корневые пути корпусов и
пути к разметке/VAD, а также подготовьте совместимые признаки. Отображение
признаков: `a` — wav2vec2, `v` — emoaffectnet, `t` — jinaai. Максимальная
длина окна — 3 s, шаг — 2 s, минимальная длина — 2 s; видео обрабатывается с
частотой 10 fps, максимальная длина текста — 48. Проект не скачивает и не
подготавливает наборы данных.

~~~bash
chimera-ml train --config-path examples/affective_states_recognition/configs/multimodal_train.yaml
chimera-ml eval --config-path examples/affective_states_recognition/configs/multimodal_test.yaml   --checkpoint-path "logs/your_experiment/your_run/checkpoints/last.pt"
~~~

## DAG инференса

Поставляемый `inference.yaml` использует параллельный DAG со следующими зависимостями:

~~~text
affective_states_recognition_extract_audio_step
        |
        v
affective_states_recognition_vad_step
        |
        v
affective_states_recognition_build_segments_step
        |
        v
affective_states_recognition_transcribe_segments_step    resolve_checkpoints_step
        |                            |
        +------------+---------------+
                     |
                     v
             affective_states_recognition_face_detection_step
                     |
                     v
             affective_states_recognition_extract_features_step
                     |
                     v
                 xai_step (affective_states_recognition_fusion_step)
                     |
                     v
         write_json_predictions_step
                     |
                     v
         print_json_predictions_step
~~~

Извлечение аудио и разрешение контрольных точек — независимые корневые шаги.
В конфигурации обнаружение лиц зависит одновременно от
`resolve_checkpoints_step` и `affective_states_recognition_transcribe_segments_step`. Последующие шаги
следуют объявленным зависимостям: извлечение признаков зависит от обнаружения
лиц; слияние — от признаков; средство записи — от слияния; печать — от средства
записи. Фактические этапы: декодирование аудио, Silero VAD, построение
сегментов, транскрибация Whisper, обнаружение лиц YOLO, извлечение аудио-,
видео- и текстовых признаков, слияние с использованием контрольной точки и
вывод JSON.

Шаг построения сегментов принимает `seg_max_length: 3`, `seg_shift: 2`
и `seg_min_length: 2` в секундах. Он делит аудио на перекрывающиеся сегменты
и отмечает речь по пересечениям с интервалами VAD. Ролик длительностью до
трёх секунд образует один сегмент. Для более длинного ролика последний
неполный сегмент включается, если достигает минимальной длительности.
При обновлении пользовательского YAML перенесите эти три настройки в шаг
построения сегментов и удалите `use_vad_boundaries`, `max_segment_length`,
`max_pause_length`, `min_segment_length` и настройки `win_*` из шага
извлечения признаков.

Whisper транскрибирует каждый сегмент. Общая транскрипция строится по
исходной аудиодорожке целиком, без склейки текстов перекрывающихся сегментов.
Для каждого сегмента извлекается один набор входов LEFSA прежней размерности.
Для видео используются 10 кадров/с, для текста — до 48 токенов.

Шаг обнаружения лиц передаёт на извлечение признаков кропы лиц с временными
метками и индексами выбранных кадров. Полноразмерные кадры обрабатываются по одному.
После успешного извлечения признаков шаг очищает промежуточный артефакт
`faces`. Сводка обнаружения (`selected_face_track`) и частота выборки кадров
(`fps`) остаются доступны. Слияние и XAI используют подготовленные признаки,
включая временные границы сегментов и флаг `has_faces`.

~~~bash
chimera-ml inference   --input examples/affective_states_recognition/samples/demo/07_neutral_neutral_cmumosei.mp4   --output prediction.json   --config-path examples/affective_states_recognition/configs/inference.yaml   --work-dir runs/affective
~~~

Настроенный конвейер кэширует `emoaffectnet` и `lefsa` в
`~/.cache/chimera_ml/checkpoints/`; Whisper и YOLO требуют
внешние веса. CPU поддерживается, но выполнение может быть медленным.

## Артефакт предсказаний

Слияние записывает в `InferenceContext.predictions` следующий объект:

~~~json
{
  "emotion": {
    "label": "happy",
    "class_index": 1,
    "probabilities": {"neutral": 0.10, "happy": 0.60, "sad": 0.04, "anger": 0.03, "surprise": 0.09, "disgust": 0.06, "fear": 0.08}
  },
  "sentiment": {
    "label": "positive",
    "class_index": 2,
    "probabilities": {"negative": 0.08, "neutral": 0.17, "positive": 0.75}
  },
  "text": "example transcript",
  "segments": [
    {
      "index": 0,
      "sample_id": "0",
      "start_sec": 0.0,
      "end_sec": 3.0,
      "duration_sec": 3.0,
      "speech_duration_sec": 2.4,
      "weight": 3.0,
      "text": "example transcript",
      "has_text": true,
      "has_speech": true,
      "has_faces": true,
      "num_windows": 1,
      "emotion": {"label": "happy", "class_index": 1, "probabilities": {"neutral": 0.10, "happy": 0.60, "sad": 0.04, "anger": 0.03, "surprise": 0.09, "disgust": 0.06, "fear": 0.08}},
      "sentiment": {"label": "positive", "class_index": 2, "probabilities": {"negative": 0.08, "neutral": 0.17, "positive": 0.75}}
    }
  ]
}
~~~

Каждый сегмент содержит идентификатор, временные границы, длительность,
длительность речи, транскрипцию, флаги модальностей и вероятности эмоций
и тональности. Поле `weight` содержит длительность сегмента, а
`num_windows` равно единице для каждого сегмента. Для итогового прогноза
видео шаг слияния отдельно усредняет аудио- и видеопризнаки по сегментам
и использует текстовые признаки полной транскрипции. Один дополнительный
проход LEFSA выдаёт общие логиты эмоций и тональности. Для каждой задачи
применяется softmax и выбирается класс с наибольшей вероятностью.
Дополнительный проход формирует только результат для видео целиком.
Предсказания и XAI сегментов по-прежнему связаны через `sample_id`.

Средство записи JSON добавляет внешнюю оболочку:

~~~json
{"input": "path/to/input.mp4", "predictions": {"emotion": null, "sentiment": null, "text": "", "segments": [], "status": "no_predictions"}}
~~~

При отсутствии признаков артефакт `predictions` имеет вид:

~~~json
{"emotion": null, "sentiment": null, "text": "", "segments": [], "status": "no_predictions"}
~~~

Следовательно, `num_windows` находится внутри каждого сегмента, а не на
верхнем уровне `predictions`. Результат обучения и результат инференса относятся
к разным сценариям работы.

## XAI и ограничения

`FusionStep` предоставляет `on_prediction`, а конфигурация инференса оборачивает его существующим `xai_step` с mask-интервенциями для audio/video/text features. В артефакте `xai` доступны baseline и signed delta по модальностям для каждого сегмента с тем же `sample_id`; это sensitivity analysis, а не причинная важность. Внешние данные и веса модели, декодирование медиа, сетевой доступ и доступный для записи кэш остаются обязательными предварительными условиями.

## Studio

Для первого запуска готовой модели установите пакет в editable-режиме из клона командой `python -m pip install -e ./examples/affective_states_recognition` и следуйте [Быстрому старту Studio](../inference/studio.md). Поставляемый `inference.yaml` не требует тренировочного корпуса или запуска обучения.

Изолированный пакет — `affective_states_recognition`, entry point — `affective_states_recognition = affective_states_recognition.plugin:register`. Inference keys примера имеют префикс `affective_states_recognition_`. Обновите старые YAML names, зависимости (`after`) и вложенные XAI steps. Model keys не изменены. Оба плагина можно установить совместно; см. [руководство Studio](../inference/studio.md).

Имя distribution остаётся `chimera-ml-affective_states_recognition`. После обновления исходников переустановите пример. Переименование пакета сохраняет имена параметров и совместимость существующих pretrained checkpoints; изменять inference YAML для этого переименования не нужно. Обёртка обучения доступна через `python -m affective_states_recognition.train`.

Установленный пакет поставляет inference YAML и автоматически добавляет задачу в `chimera-ml studio` из любого каталога. Установка по Git URL требует Git и доступного релизного тега. Python 3.12 рекомендуется для готовых примеров. Каждый inference Studio создаёт новый временный `work_dir`; checkpoints в постоянном кэше повторно используются между запусками, если URL и путь кэша не изменились.

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/affective_states_recognition"
chimera-ml studio
```
