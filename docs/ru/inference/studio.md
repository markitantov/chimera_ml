# Chimera ML Studio

Studio — необязательный интерфейс Gradio для существующих inference-конвейеров Chimera ML. Он запускает выбранный YAML и показывает предсказания и XAI рядом с исходным видео. Studio не обучает модели и не вычисляет дополнительные одномодальные предсказания.

## Установка и запуск

Используйте Python **3.12–3.14** и виртуальное окружение. Установка ядра не устанавливает Gradio и Plotly:

```bash
pip install chimera-ml
pip install "chimera-ml[studio]"
```

Extra `studio` добавляет Gradio, Plotly и Jinja2. Ограничения зависимостей ядра зависят от версии Python; см. [установку](../getting-started/installation.md). Для waveform нужны системные **FFmpeg и ffprobe** в `PATH` (`ffmpeg -version`, `ffprobe -version`). Python extra не устанавливает эти исполняемые файлы. Например, в Debian/Ubuntu оба входят в пакет `sudo apt install ffmpeg`.

Из клона репозитория установите нужные плагины:

```bash
pip install -e examples/affective_states_recognition -e examples/oragen
pip check
chimera-ml plugins list
chimera-ml registry list --type inference_steps
chimera-ml studio
```

Примеры фиксируют согласованные версии PyTorch/torchaudio/torchvision/torchcodec и Transformers 4.x. Их установка может изменить версии зависимостей окружения ядра. Используйте окружение, совместимое с обоими манифестами примеров: поддержка Python 3.12–3.14 ядром не гарантирует наличие всех внешних model-зависимостей на каждой платформе. Пакеты и inference keys двух примеров изолированы и могут работать совместно. Инструкции по pretrained weights находятся в README примеров; первый inference может скачать чекпоинты и предобученные экстракторы.

По умолчанию Studio рекурсивно ищет файлы `inference.yaml` в `examples`. Wheel содержит ресурсы Studio, но не исходники примеров, YAML, видео или веса моделей. При запуске из другого каталога укажите пути явно:

```bash
chimera-ml studio \
  --config-path examples/affective_states_recognition/configs/inference.yaml \
  --config-path examples/oragen/configs/inference.yaml \
  --host 127.0.0.1 --port 7860
```

`--config-path` (или `-c`) можно повторять. Остальные параметры: `--search-root`, `--host`, `--port`, `--share`; значения по умолчанию доступны через `chimera-ml studio --help`. Device выбирается **в интерфейсе**, а не CLI-параметром Studio. Выберите inference YAML, устройство `auto`, `cpu` или `cuda`, загрузите видео и нажмите **Run inference**.

Смена видео или конфигурации очищает overview, оба result timeline, Current Segment, raw predictions/artifacts, диагностику и статус. Старый запрос может закончить вычисления, но после смены выбора его результаты и ошибки отбрасываются. Конфигурации двух примеров переключаются в одном процессе без перезапуска. Waveform текущего видео используется повторно при смене конфигурации и повторном inference; сессия хранит waveform только одного видео.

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
