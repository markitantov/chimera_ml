# Chimera ML Studio

Studio — необязательный интерфейс Gradio для существующих inference-конвейеров Chimera ML. Он запускает выбранный YAML и показывает предсказания и XAI рядом с исходным видео. Studio не обучает модели и не вычисляет дополнительные одномодальные предсказания.

## Быстрый старт

Этот путь предназначен для первого запуска готовых моделей в Studio. Ядро библиотеки поддерживает Python **3.12–3.14**; для готовых примеров рекомендуется **Python 3.12**, с которым проверены их внешние model-зависимости.

1. Создайте окружение Python 3.12 (Linux/macOS):

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   Windows PowerShell:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Установите Studio и любые из трёх готовых inference-плагинов:

   ```bash
   python -m pip install "chimera-ml[studio]"
   python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/oragen"
   python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/affective_states_recognition"
   python -m pip install "chimera-ml-ambivalence-recognition[inference] @ git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/ambivalence_recognition"
   ```

   Установка по Git URL требует Git и доступного релизного тега `v0.4.0`. Альтернатива из локального клона: `python -m pip install -e ./examples/oragen`, `python -m pip install -e ./examples/affective_states_recognition` и/или `python -m pip install -e "./examples/ambivalence_recognition[inference]"`. Editable-установка сохраняет синхронизацию плагина с checkout. Основной пакет содержит Studio; каждый пример поставляет свой Python-плагин и inference YAML без весов моделей.

3. Установите системные **FFmpeg** и **ffprobe**, добавив оба исполняемых файла в `PATH`. Для Debian/Ubuntu: `sudo apt install ffmpeg`. Проверьте команды `ffmpeg -version` и `ffprobe -version`.

4. Запустите из любого каталога:

   ```bash
   python -m pip check
   chimera-ml studio
   ```

   Установленные задачи автоматически появятся с понятными названиями. Выберите задачу, загрузите видео, выберите устройство и нажмите **Run inference**. Обнаружение задач не создаёт модели и не скачивает веса. При inference загружаются необходимые pretrained checkpoints; обучение и тренировочные данные не нужны. Если плагины задач не установлены, Studio показывает **Нет установленных задач распознавания** и отключает **Run inference**. Диагностика поясняет ошибки конфигураций и отсутствие ключей Registry.

### Пользовательские конфигурации и разработка

Явные параметры `--config-path` заменяют автоматическое обнаружение и сохраняют порядок. `--search-root` добавляет рекурсивный поиск локальных `inference.yaml` к установленным задачам. Одинаковые конфигурации отображаются один раз. Для установленных примеров эти параметры не обязательны:

```bash
chimera-ml studio --config-path /absolute/path/to/custom.yaml
chimera-ml studio --search-root /absolute/path/to/pipelines
```

## Готовые модели примеров

| Пример | Установка и конфигурация | Веса при первом запуске и вход | Результат Studio |
| --- | --- | --- | --- |
| Affective States Recognition | `python -m pip install -e ./examples/affective_states_recognition`; `examples/affective_states_recognition/configs/inference.yaml` | Скачивает `emoaffectnet.pt` и `lefsa.pt` с Hugging Face в `~/.cache/chimera_ml/checkpoints/`; Whisper и Ultralytics YOLO также могут скачать свои pretrained-файлы. Нужен читаемый видеофайл; речь и видимые лица дают наиболее полезные сегменты. | Метки/вероятности эмоций и тональности по сегментам, транскрипция и доступность модальностей; signed delta XAI для логитов audio, video и text. |
| ORAGEN | `python -m pip install -e ./examples/oragen`; `examples/oragen/configs/inference.yaml` | Скачивает `audio_model.pt`, `image_model.pt` и `multimodal_model.pt` с Hugging Face в `~/.cache/chimera_ml/checkpoints/`; Ultralytics YOLO может скачать `yolo26n.pt`. Нужен читаемый аудиовизуальный файл с речью и обнаруживаемыми лицами. | Вероятности пола, оценка возраста, окна и число лиц; signed delta XAI для gender logits audio/image и pre-sigmoid age score. |
| Ambivalence Recognition | `python -m pip install -e './examples/ambivalence_recognition[inference]'`; `examples/ambivalence_recognition/configs/inference.yaml` | Скачивает опубликованные checkpoints TOMAR из [Hugging Face](https://huggingface.co/markitantov/TOMAR) в `~/.cache/chimera_ml/checkpoints/`. Нужен читаемый видеофайл; pipeline использует audio, face, scene и transcript признаки. | Video-level вероятности Absence/Presence, транскрипция и доступность модальностей; signed delta XAI для четырёх модальностей. |
| VA Estimation | `python -m pip install -e ./examples/va_estimation` | Поставляемого `inference.yaml` и готового Studio-сценария нет. Для обучения/оценки нужны данные задачи и совместимые checkpoints. | В Studio недоступен. |

Studio создаёт новый временный `work_dir` для каждого inference. Канонические
конфигурации примеров используют постоянный
`~/.cache/chimera_ml/checkpoints/`, поэтому скачанные resolver-файлы можно
повторно использовать между запусками, а промежуточные артефакты остаются
изолированными. Временный каталог удаляется после успешного или ошибочного
запуска Studio; исходное видео, пользовательские output-файлы и абсолютный
checkpoint cache не удаляются. Относительный пользовательский `cache_dir`
разрешается внутри текущего `work_dir`. Параллельные загрузки могут выполнить
несколько HTTP-запросов, но каждая использует свой временный файл и атомарно
публикует полный checkpoint. `force_download: true` явно заменяет кэшированный
файл; изменение содержимого по неизменному URL автоматически не обнаруживается.
Внешние библиотеки моделей могут иметь собственные кэши. Тренировочные корпуса
для inference не скачиваются.

## Интерфейс

Компактный header содержит конфигурацию, устройство, запуск inference, статус и переключатели темы/языка. По умолчанию EN; RU переводит интерфейс, но не outputs модели и транскрипцию. Причина ошибки отображается в статусе header. Кнопка «Подробности» открывает полное сообщение об ошибке или диагностику обнаружения задач. Запуск доступен после выбора задачи и подготовки видеофайла.

Кнопки «К анализу» и «К обзору» прокручивают страницу между видео с результатами и областью анализа. Header и нижняя панель остаются доступными; воспроизведение и выбранные параметры анализа сохраняются.

До первого успешного результата видео находится в центре обзора и доступно для загрузки, записи и воспроизведения. Анализ открывается после получения актуальных результатов. Нажмите миниатюру в нижней панели, чтобы увеличить текущий кадр. Управление воспроизведением остаётся доступным. Закрыть просмотр можно клавишей Escape, кнопкой закрытия, повторным нажатием миниатюры или нажатием вне изображения в рабочей области.

| Область или элемент | Назначение |
| --- | --- |
| Обзор | Исходное видео и все итоговые распределения классов, значения регрессии и текст. Кнопка «К анализу» открывает рабочую область. |
| Графики (Timeline) | Prediction и XAI используют общий видимый диапазон и playhead. Легенды рядом с заголовками переключают кривые. |
| Сегменты (Segments) | Список фактических интервалов с собственной прокруткой и нумерацией с единицы. В деталях: предсказание, signed XAI delta, baseline/ablated scores, единицы, статусы и причины недоступности. |
| Временные окна, Задача, Выход / класс XAI | «Задача» управляет обоими графиками и сегментами. «Выход / класс XAI» выбирает объяснение этой задачи. Результаты без графика предсказаний доступны в пунктах «только XAI». «Исходные» показывают отдельные окна, включая перекрывающиеся. «Агрегированные» показывают интервалы перекрытий и число активных и валидных наблюдений. |
| Нижняя панель навигации | Текущий кадр из основного видео, огибающая аудио на всю длительность, воспроизведение/пауза, масштаб/сдвиг, следование и сброс масштаба. |
| Waveform | Щелчок или перетаскивание перематывают видео. Обзор полной длительности сохраняется при zoom; навигация работает и без аудиодорожки. |
| Видимый диапазон | Перемещение увеличенной области графиков без перемотки видео. Рядом показаны границы и масштаб. |
| Следовать (Follow) | Диапазон следует за воспроизведением; отключите для просмотра другого участка. |

Выбор сегмента перематывает видео к его началу. Перекрывающееся raw-окно остаётся выбранным, пока позиция находится внутри него. Нумерация не меняет sample IDs. Смена вкладки, языка и темы сохраняет выбор сегмента, outputs, позицию видео и zoom; навигация не запускает inference повторно.

Studio передаёт только карточки predictions, временные predictions и XAI, отображаемую транскрипцию и компактную огибающую аудио. Внутренние артефакты pipeline, feature tensors и исходное аудио не сериализуются и не сохраняются в результатах Studio или состоянии сессии. XAI deltas сохраняют знак и исходные единицы; недоступные вмешательства не показываются как нулевой вклад.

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

Для XAI prediction step предоставляет `on_prediction` и вызывает его с моделью, фактическими `Batch` и `ModelOutput` после каждого forward. Задайте стабильные IDs в `Batch.meta["sample_ids"]` и соответствующие `sample_id`/временные записи в predictions или artifacts. Оберните шаг через `xai_step` в YAML. Существующий `artifacts["xai"]` содержит `ablation_policy`, `modalities`, `samples` (с `sample_id`, `baseline`, а также `status`, `reason`, `delta` по модальностям) и необязательный `output_metadata`. Сигнатура callback и политики описаны в [контракте XAI](../user-guide/xai.md). XAI samples без временных границ отображаются один раз под карточками predictions; искусственные интервалы им не назначаются. XAI с временной привязкой показывается только в workspace. Для временных связей только через artifacts используются `windows`, `segments`, `fusion_predictions`, `temporal_predictions` или `timeline`; посторонние артефакты не обходятся.

## Устранение проблем {#troubleshooting}

| Симптом | Что проверить |
| --- | --- |
| Startup-events HTTP 500 или ошибка локального запуска Gradio при proxy | Добавьте обход proxy для localhost: `export NO_PROXY=localhost,127.0.0.1,::1` и `export no_proxy="$NO_PROXY"`, затем перезапустите Studio. При необходимости сохраните существующие bypass entries. |
| Пустой waveform | Проверьте `ffmpeg`, `ffprobe` в `PATH` и audio status. Видео без аудиодорожки корректно имеет пустой waveform. Предсказания всё ещё доступны. |
| Ошибки импорта/регистрации примеров | Используйте `pip check`, `chimera-ml plugins list`, `chimera-ml registry list --type inference_steps`. Согласуйте зависимости; переустановите старые editable installs после обновления. |
| Старый YAML не находит `fusion_step` или `extract_features_step` | Шаги примеров теперь имеют префиксы `affective_states_recognition_` или `oragen_`. Обновите names, `after` и вложенный prediction step XAI. Built-in steps и model keys не изменены. |
| Нет prediction timeline | Глобальные значения не задают временную ось. Опубликуйте реальные границы windows/segments. |
| Нет XAI timeline | Проверьте callback-контракт `xai_step`, совпадающие явные sample IDs/времена и статусы вмешательств. XAI необязателен. |
| Неверные единицы XAI | Сопоставьте metadata с фактическим model output, а не с постобработанным предсказанием. |
| Длинное видео работает медленно | Стоимость inference/extraction зависит от модели. Число waveform peaks ограничено 2048, но raw windows, точные overlap-интервалы, XAI и Plotly требуют памяти и времени браузера. Локальный stress test использует 2000 синтетических окон на 120 секундах; это не гарантия для произвольно длинных записей. |

Каждый inference создаёт собственный временный рабочий каталог; Studio удаляет
его после завершения, в том числе после ошибки. Постоянный checkpoint cache и
кэши внешних библиотек моделей остаются на диске. Смена input отбрасывает
устаревший результат UI, но не прерывает принудительно model forward и не
удаляет его файлы.

Ось XAI **Влияние** показывает исходную знаковую разность между базовой оценкой и оценкой после исключения модальности. Единицы доступны в подсказках графика и в сегментах. Вероятности классификации показываются в процентах. Переводы классов плагина действуют в пределах задачи.
