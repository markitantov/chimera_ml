# ORAGEN

Для этого примера требуется Chimera ML 0.4.0 или новее.

## Задача и архитектура

ORAGEN демонстрирует определение пола и оценку возраста по аудио- и видеоданным с использованием мультимодального слияния, устойчивого к частичному перекрытию лица. Доступны аудио- и мультимодальное обучение и оценка, а также готовый видеоконвейер инференса. Используется модель плагина `agender_multimodal_model_v3`, а не модель слияния из ядра. Слияние возвращает логиты пола, за которыми следует один логит возраста. Инференс применяет softmax к полу и `sigmoid(age_logit) * 100` к возрасту, затем усредняет вероятности и возраст по окнам.

## Установка и проверка

Точка входа плагина — `oragen = oragen.plugin:register`. Установите плагин из корня репозитория и проверьте регистрацию командами ниже.

~~~bash
python -m pip install chimera-ml
python -m pip install -e ./examples/oragen
chimera-ml plugins list
chimera-ml registry list --type inference_steps
chimera-ml registry list --type models
~~~

Важные каталоги и файлы: `configs/audio_{train,test}.yaml`, `configs/multimodal_{train,test}.yaml`, `configs/inference.yaml`, `scripts/`, а также `src/oragen/audio`, `src/oragen/fusion`, `src/oragen/common`, `src/oragen/inference`. Инференс требует `torchcodec` или резервного использования `ffmpeg`, Silero VAD, Ultralytics YOLO и весов Hugging Face; при первом запуске обычно нужен доступ к сети.

Аудиоконфигурации используют `features_root`, `corpus.data_root`, `labels_file_path` и `vad_path`; разметка содержит пол и возраст. Параметры окон: 16 kHz, 4 s, шаг 2 s. Мультимодальный режим использует VOXCELEB2 и BRAVE-MASKS, а также кэшированные записи с `acoustic_features` и `visual_features`. При отсутствии кэша нужны контрольные точки экстракторов признаков. Проект не скачивает корпуса автоматически.

## Данные, кэши и обучение

Измените `features_root`, пути `corpora.*`, `audio/image feature_extractor.checkpoint_path` и `train_subsets/val_subsets`. Команды:

~~~bash
chimera-ml validate-config --config-path examples/oragen/configs/audio_train.yaml
chimera-ml train --config-path examples/oragen/configs/audio_train.yaml
chimera-ml eval --config-path examples/oragen/configs/audio_test.yaml --checkpoint-path logs/your_experiment/your_run/checkpoints/last.pt
~~~

~~~bash
chimera-ml validate-config --config-path examples/oragen/configs/multimodal_train.yaml
chimera-ml train --config-path examples/oragen/configs/multimodal_train.yaml
chimera-ml eval --config-path examples/oragen/configs/multimodal_test.yaml --checkpoint-path logs/your_experiment/your_run/checkpoints/last.pt
~~~

Ожидаемые артефакты — журналы, контрольные точки, сгруппированные метрики, необязательные графики матрицы ошибок и снимки в настроенном каталоге запуска.

## Видеоинференс

Конвейер из `inference.yaml` использует параллельный DAG:

    {oragen_extract_audio_step, resolve_checkpoints_step}
    -> {oragen_vad_step, oragen_face_detection_step} -> oragen_build_windows_step
    -> {oragen_extract_audio_features_step, oragen_extract_image_features_step}
    -> xai_step(oragen_fusion_step) -> oragen_aggregate_windows_step -> print_json_predictions_step

~~~bash
chimera-ml inference --input examples/oragen/samples/demo/f_25.mp4 \
  --config-path examples/oragen/configs/inference.yaml \
  --work-dir runs/oragen
~~~

Каноническая параллельная конфигурация печатает JSON-оболочку в stdout. Для
`--output` используйте копию конфигурации с явно добавленным
`write_json_predictions_step` после `oragen_aggregate_windows_step`.

`resolve_checkpoints_step` использует постоянный `cache_dir:
~/.cache/chimera_ml/checkpoints`, поэтому веса аудио, изображения и слияния
повторно используются между запусками независимо от временного `work_dir`
Studio. `YOLO yolo26n.pt` разрешается отдельно. CPU используется как резервный вариант. Нужны читаемый видеофайл, доступный для записи рабочий каталог, а также речь и лица, чтобы получить полезные окна. Итог содержит `gender`, `age`, `num_windows`, `windows` и `debug`; `gender` содержит `label`, `class_index` и `probabilities`, а каждое окно — `start_sec`/`end_sec`, поля пола, `age_pred`, `num_faces` и `num_frames`. При отсутствии окон `gender` и `age` равны `null`, а `status` — `no_predictions`.

## XAI и диагностика

Поставляемый YAML включает `xai_step` с `ablation_policy: mask` вокруг `oragen_fusion_step`. Объяснения gender используют logits; age — pre-sigmoid score, а не годы. Временные перекрытия и явные sample IDs описаны в [Studio](../inference/studio.md).


## Артефакт предсказаний и оболочка JSON

`AggregateWindowsStep` создаёт артефакт `predictions` с полями `gender`, `age` и
`num_windows`. При `include_windows` он также содержит `windows`, а при
`include_debug` — `debug`.

~~~json
{
  "gender": {
    "label": "female",
    "class_index": 0,
    "probabilities": {"female": 0.73, "male": 0.27}
  },
  "age": {"value": 34.2},
  "num_windows": 2,
  "windows": [
    {
      "index": 0,
      "start_sec": 0.0,
      "end_sec": 4.0,
      "gender_probs": {"female": 0.70, "male": 0.30},
      "gender_pred_index": 0,
      "gender_pred_label": "female",
      "age_pred": 33.8,
      "num_faces": 1,
      "num_frames": 4
    },
    {
      "index": 1,
      "start_sec": 4.0,
      "end_sec": 8.0,
      "gender_probs": {"female": 0.76, "male": 0.24},
      "gender_pred_index": 0,
      "gender_pred_label": "female",
      "age_pred": 34.6,
      "num_faces": 1,
      "num_frames": 4
    }
  ],
  "debug": {
    "speech_segments_sec": [{"start_sec": 0.0, "end_sec": 3.5}],
    "selected_face_track": null
  }
}
~~~

Слияние формирует запись окна для каждого элемента признаков. Вероятности
классов пола вычисляются функцией softmax; `age_pred` — сигмоида от логита
возраста, умноженная на `age_scale` 100. `AggregateWindowsStep` усредняет
вероятности и оценки возраста по окнам, затем выбирает класс пола с
максимальной средней вероятностью. Это не является калиброванной уверенностью.

Встроенное средство записи JSON добавляет внешнюю оболочку с входным путём и
артефактом предсказаний. Схематично:

~~~text
{"input": "path/to/video.mp4", "predictions": <полный объект predictions>}
~~~

Здесь `<полный объект predictions>` — обозначение объекта, описанного выше,
а не литерал JSON. При отсутствии окон `predictions` равен {"gender": null,
"age": null, "num_windows": 0, "windows": [],
"status": "no_predictions"}.

## Studio

Для первого запуска готовой модели установите пакет в editable-режиме из клона командой `python -m pip install -e ./examples/oragen` и следуйте [Быстрому старту Studio](../inference/studio.md). Поставляемый `inference.yaml` не требует тренировочного корпуса или запуска обучения.

Изолированный пакет — `oragen`, entry point — `oragen = oragen.plugin:register`. Inference keys примера имеют префикс `oragen_`. Обновите старые YAML names, зависимости (`after`) и вложенные XAI steps. Model keys не изменены. Оба плагина можно установить совместно; см. [руководство Studio](../inference/studio.md).

Имя distribution остаётся `chimera-ml-oragen`. После обновления исходников переустановите пример. Переименование пакета сохраняет имена параметров и совместимость существующих pretrained checkpoints; изменять inference YAML для этого переименования не нужно. Обёртка обучения доступна через `python -m oragen.train`.

Установленный пакет поставляет inference YAML и автоматически добавляет задачу в `chimera-ml studio` из любого каталога. Установка по Git URL требует Git и доступного релизного тега. Python 3.12 рекомендуется для готовых примеров. Каждый inference Studio создаёт новый временный `work_dir`; checkpoints в постоянном кэше повторно используются между запусками, если URL и путь кэша не изменились.

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/oragen"
chimera-ml studio
```
