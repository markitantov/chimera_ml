# Chimera ML Studio

Studio — необязательный интерфейс Gradio для существующих inference-конвейеров Chimera ML. Он запускает выбранный YAML и показывает предсказания и XAI рядом с исходным видео. Studio не обучает модели и не вычисляет дополнительные одномодальные предсказания.

## Быстрый старт

Этот путь предназначен для первого запуска готовых моделей в Studio. Ядро библиотеки поддерживает Python **3.12–3.14**; для готовых примеров рекомендуется **Python 3.12**, с которым проверены их внешние model-зависимости.

1. Создайте и активируйте виртуальное окружение:

   ```bash
   python3.12 -m venv .venv
   # Linux/macOS
   source .venv/bin/activate
   # Windows PowerShell
   # .venv\Scripts\Activate.ps1
   ```

2. Установите опубликованное ядро и интерфейс Studio. Эта команда **не** устанавливает примеры, модели, плагины, YAML-файлы и веса:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install "chimera-ml[studio]"
   ```

3. Установите системные **FFmpeg** и **ffprobe**, затем проверьте, что оба доступны через `PATH`:

   ```bash
   # Debian/Ubuntu
   sudo apt install ffmpeg
   ffmpeg -version
   ffprobe -version
   ```

4. После публикации тега `v0.4.0` получите исходники соответствующих примеров и установите один или оба пакета. Выполняйте команды из корня репозитория; Poetry и editable-установка не нужны:

   ```bash
   git clone --branch v0.4.0 https://github.com/markitantov/chimera_ml.git
   cd chimera_ml
   python -m pip install ./examples/affective_states_recognition
   python -m pip install ./examples/oragen
   ```

   Пока тег не опубликован, используйте исходный архив релиза или согласованный релизный коммит, не утверждая, что `v0.4.0` уже существует. Примеры независимы: устанавливайте только пакет с нужным inference YAML.

5. Проверьте окружение. Установленные plugin entry points обнаруживаются автоматически при запуске команды Chimera ML:

   ```bash
   python -m pip check
   chimera-ml plugins list
   chimera-ml registry list --type inference_steps
   ```

6. Запустите Studio из корня репозитория. Она автоматически найдёт оба поставляемых `inference.yaml` ниже `examples`:

   ```bash
   chimera-ml studio
   ```

   В браузере выберите конфигурацию инференса, загрузите читаемое видео, выберите `auto`, `cpu` или `cuda`, затем нажмите **Run inference**. Первый запуск скачивает нужные pretrained-файлы в кэш конвейера; датасеты и обучение для этого не нужны.

### Запуск вне репозитория

Если текущий каталог не является клоном, передавайте абсолютные пути. `--config-path` можно повторять; альтернативный `--search-root` рекурсивно сканирует один абсолютный каталог:

```bash
REPO_DIR="/absolute/path/to/chimera_ml"
chimera-ml studio \
  --config-path "$REPO_DIR/examples/affective_states_recognition/configs/inference.yaml" \
  --config-path "$REPO_DIR/examples/oragen/configs/inference.yaml"

chimera-ml studio --search-root "$REPO_DIR/examples"
```

Установленные пакеты примеров предоставляют Python-код и plugin entry points. Клон содержит YAML-файлы и sample media, поэтому это разные требования. Studio входит в основной wheel, но не содержит исходников примеров, конфигураций, видео или весов.

## Готовые модели примеров

| Пример | Установка и конфигурация | Веса при первом запуске и вход | Результат Studio |
| --- | --- | --- | --- |
| Affective States Recognition | `python -m pip install ./examples/affective_states_recognition`; `examples/affective_states_recognition/configs/inference.yaml` | Скачивает `emoaffectnet.pt` и `lefsa.pt` с Hugging Face в `model_cache/`; Whisper и Ultralytics YOLO также могут скачать свои pretrained-файлы. Нужен читаемый видеофайл; речь и видимые лица дают наиболее полезные сегменты. | Метки/вероятности эмоций и тональности по сегментам, транскрипция и доступность модальностей; signed delta XAI для логитов audio, video и text. |
| ORAGEN | `python -m pip install ./examples/oragen`; `examples/oragen/configs/inference.yaml` | Скачивает `audio_model.pt`, `image_model.pt` и `multimodal_model.pt` с Hugging Face в `<work_dir>/model_cache/`; Ultralytics YOLO может скачать `yolo26n.pt`. Нужен читаемый аудиовизуальный файл с речью и обнаруживаемыми лицами. | Вероятности пола, оценка возраста, окна и число лиц; signed delta XAI для gender logits audio/image и pre-sigmoid age score. |
| VA Estimation | `python -m pip install ./examples/va_estimation` | Поставляемого `inference.yaml` и готового Studio-сценария нет. Для обучения/оценки нужны данные задачи и совместимые checkpoints. | В Studio недоступен. |

Resolver checkpoints повторно использует кэшированные файлы при последующих запусках. Сеть нужна, только когда нужный файл ещё не кэширован и не предоставлен локально. Примеры не скачивают тренировочные корпуса для инференса.

## Интерфейс

![Affective States: видео, overview и единая временная область](../assets/studio/affective-states.webp)

Скриншоты показывают текущий интерфейс с реальными видео и сохранёнными результатами моделей примеров. Воспроизведение этих артефактов для browser-проверок не запускает модели повторно.

| Область или элемент | Назначение |
| --- | --- |
| Prediction Overview | Итоговые мультимодальные outputs конвейера: распределения классов, регрессия и текст. |
| Unified Timeline Workspace | Audio Waveform, Prediction Timeline и XAI Timeline используют общую ось времени и playhead. |
| Audio Waveform | Ограниченная по размеру огибающая пиков исходного аудио; это не learned feature и не объяснение модели. |
| Prediction Timeline | Выбор output/task для просмотра вероятностей и численных предсказаний во времени. |
| XAI Timeline | Выбор task/output и просмотр signed delta модальностей в исходных единицах score. |
| Current Segment | Значения в позиции playhead, active/valid counts, sample IDs, baseline/intervened scores и причины недоступности. |
| Aggregated / Raw windows | Средние перекрывающихся окон либо сохранённые отдельные samples; явный выбор raw window/XAI sample. |
| Zoom / pan / reset | Общий диапазон трёх дорожек; масштабирование и pan не перематывают видео. Легенды Plotly переключают отдельные кривые. |
| Playhead / seek | Щелчок по дорожке, ввод времени с Go или ползунок playhead перематывают видео. |
| Follow playback | Диапазон следует за воспроизведением; отключите для просмотра другого участка во время playback. |
| Technical data & full XAI artifact | Raw predictions, исходные inference artifacts, полный XAI и диагностика. |

![ORAGEN: перекрывающиеся окна в момент 2,5 секунды](../assets/studio/oragen-overlap.webp)

![Current Segment: перекрывающиеся предсказания и signed delta модальностей](../assets/studio/current-segment.webp)

Светлая/тёмная тема и адаптивная вёрстка меняют только отображение. Действия на timeline не перезапускают inference.

## Точная временная агрегация

Studio строит границы по реальным началам и концам prediction- и XAI-окон. Между соседними границами вычисляется **невзвешенное арифметическое среднее валидных активных окон** внутри совместимой task/output-группы. Интервалы полуоткрытые `[start, end)`; последний включает правую границу. Наблюдения нулевой длительности остаются точками. Произвольная временная сетка и интерполяция не вводятся.

- Векторы классификации усредняются покомпонентно в пространстве вероятностей. Studio не применяет softmax к произвольным scores и не объявляет logits вероятностями.
- Регрессионные outputs усредняются в заявленных единицах. Разные outputs, units и semantics не смешиваются.
- Для XAI усредняются **signed delta** отдельно по output, модальности, политике вмешательства, единицам и семантике score. Положительные и отрицательные эффекты могут компенсироваться; это не абсолютная важность.
- Вклад учитывается только при статусе `evaluated` и конечных значениях всего вектора. Missing/null/nonfinite и unsupported/already-missing исключаются, а не заменяются нулями. Без валидных наблюдений показывается недоступное значение/разрыв.
- `active_count` — число активных наблюдений, `valid_count` — число участвующих в среднем для этой группы. UI показывает counts и причины. Идентичные записи с явным ID дедуплицируются; конфликтующие значения одной identity вызывают ошибку.
- Raw windows, raw XAI samples и исходные predictions сохраняются. Переключение вида их не изменяет.

**Temporal aggregation относится только к отображению: она не меняет inference и глобальные predictions конвейера.** Overview может использовать собственное правило итоговой агрегации примера, поэтому не обязан совпадать со средним графика по времени.

## Как читать XAI

Существующий [`XAIStep`](../user-guide/xai.md) оборачивает prediction step с callback. `baseline` — выбранный score на исходном batch. Для каждой модальности `delta = baseline − intervened_score`. Положительная delta означает снижение score при вмешательстве, отрицательная — увеличение.

`ablation_policy: remove` удаляет input и связанные masks. `mask` сохраняет feature tensors и обнуляет соответствующие validity masks. Эффект зависит от того, как модель обрабатывает маски. **Маскирование признаков — эксперимент по чувствительности, а не доказательство причинного удаления модальности из реального мира.** Studio не меняет алгоритм.

| Статус | Интерпретация |
| --- | --- |
| `evaluated` | Вмешательство вычислено; signed delta доступна на валидных позициях output. |
| `unsupported` | Модель отклонила вмешательство; смотрите `reason`. Отсутствие delta не означает ноль. |
| `already_missing` | Модальность уже была недоступна для sample; дополнительный вклад не утверждается. |

По умолчанию сравнивается `ModelOutput.preds`: это могут быть **logits**, **probabilities** или **regression scores**. Delta логита не равна изменению вероятности. XAI возраста ORAGEN выражен в pre-sigmoid score, а не в годах, хотя отображаемое предсказание возраста дано в годах. XAI Affective States использует logits эмоций/тональности, а prediction charts — вероятности.

Необязательный `output_metadata` сопоставляет flattened keys (например, `"0"`, `"1"`) с `task`, `label`, `unit`, `semantics`. Это подписи существующих scores, а не их преобразование. Без metadata используются общие имена и unspecified units. Явный `sample_id` связывает XAI sample с временной записью; позиции в массивах не используются как надёжная временная связь.

## Интеграция своего конвейера

Используйте существующий [API prediction step](custom-steps.md) и [plugin entry point](../extending/plugins.md). Шаг реализует `run(ctx: InferenceContext) -> InferenceContext`, регистрируется в `INFERENCE_STEPS` и публикует predictions через `ctx.set_artifact("predictions", value)`. Studio загружает тот же YAML через `build_inference_pipeline`. Новый обязательный schema или Studio-wrapper модели не нужен.

Для overview достаточно JSON-совместимых predictions. Для timeline добавьте реальные времена в секундах в `predictions["windows"]` или `predictions["segments"]`, например:

```python
ctx.set_artifact("predictions", {
    "temperature": 18.5,
    "windows": [
        {"sample_id": "window-0", "start": 0.0, "end": 2.0, "temperature": 18.0},
        {"sample_id": "window-1", "start": 1.0, "end": 3.0, "temperature": 19.0},
    ],
    "output_metadata": {
        "temperature": {
            "task": "Temperature", "label": "Temperature", "unit": "°C", "semantics": "regression"
        }
    },
})
```

Также распознаются `start_sec`/`end_sec`; `time_sec`/`timestamp` обозначают точечные предсказания. Вложенный output вида `{"emotion": {"probabilities": {"happy": 0.7, "sad": 0.3}}}` распознаётся как вектор вероятностей. Ключи metadata адресуют flattened outputs, например `emotion.happy`. Времена должны быть конечными, неотрицательными и упорядоченными. Не придумывайте временные позиции для глобальных outputs.

Для XAI prediction step предоставляет `on_prediction` и вызывает его с моделью, фактическими `Batch` и `ModelOutput` после каждого forward. Задайте стабильные IDs в `Batch.meta["sample_ids"]` и соответствующие `sample_id`/временные записи в predictions или artifacts. Оберните шаг через `xai_step` в YAML. Существующий `artifacts["xai"]` содержит `ablation_policy`, `modalities`, `samples` (с `sample_id`, `baseline`, а также `status`, `reason`, `delta` по модальностям) и необязательный `output_metadata`. Сигнатура callback и политики описаны в [контракте XAI](../user-guide/xai.md). Без XAI или времён соответствующие графики недоступны, но raw data остаются для просмотра.

## Устранение проблем {#troubleshooting}

| Симптом | Что проверить |
| --- | --- |
| Startup-events HTTP 500 или ошибка локального запуска Gradio при proxy | Добавьте обход proxy для localhost: `export NO_PROXY=localhost,127.0.0.1,::1` и `export no_proxy="$NO_PROXY"`, затем перезапустите Studio. При необходимости сохраните существующие bypass entries. |
| Пустой waveform | Проверьте `ffmpeg`, `ffprobe` в `PATH` и audio status. Видео без аудиодорожки корректно имеет пустой waveform. Предсказания всё ещё доступны. |
| Ошибки импорта/регистрации примеров | Используйте `pip check`, `chimera-ml plugins list`, `chimera-ml registry list --type inference_steps`. Согласуйте зависимости; переустановите старые editable installs после обновления. |
| Старый YAML не находит `fusion_step` или `extract_features_step` | Шаги примеров теперь имеют префиксы `affective_states_recognition_` или `oragen_`. Обновите names, `after` и вложенный prediction step XAI. Built-in steps и model keys не изменены. |
| Нет prediction timeline | Глобальные значения не задают временную ось. Опубликуйте реальные границы windows/segments; проверьте Technical Data. |
| Нет XAI timeline | Проверьте callback-контракт `xai_step`, совпадающие явные sample IDs/времена и статусы вмешательств. XAI необязателен. |
| Неверные единицы XAI | Сопоставьте metadata с фактическим model output, а не с постобработанным предсказанием. |
| Длинное видео работает медленно | Стоимость inference/extraction зависит от модели. Число waveform peaks ограничено 2048, но raw windows, точные overlap-интервалы, XAI и Plotly требуют памяти и времени браузера. Локальный stress test использует 2000 синтетических окон на 120 секундах; это не гарантия для произвольно длинных записей. |

Каждый inference создаёт собственный временный рабочий каталог. Временные outputs и model caches не являются неограниченным in-memory cache результатов Studio, но занимают диск. Учитывайте checkpoint/cache settings конвейера и удаляйте ненужные временные каталоги после использования. Смена input отбрасывает устаревший результат UI, но не прерывает принудительно model forward и не удаляет его файлы.
