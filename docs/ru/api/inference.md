# API инференса

Инференс выполняет настроенную последовательность шагов или граф зависимостей. Конфигурация
описывает конвейер, функции построения получают фабрики шагов из `INFERENCE_STEPS`,
каждый шаг читает и записывает артефакты в `InferenceContext`, а конвейер
возвращает обновлённый контекст. Сценарии CLI описаны в
[разделе об инференсе](../user-guide/inference.md).

## Конфигурация

`InferenceConfig` предоставляет имя конвейера, параллельный режим, шаги и
запрошенное устройство выполнения из словаря YAML-конфигурации инференса.

::: chimera_ml.inference.config.InferenceConfig

## Контекст и граф

`InferenceContext` — изменяемое хранилище артефактов, передаваемое шагам.
`InferenceGraphNode` связывает один шаг с его зависимостями из `after`.

::: chimera_ml.inference.context.InferenceContext

::: chimera_ml.inference.pipeline.InferenceGraphNode

## Конвейер

`InferencePipeline` проверяет идентификаторы узлов и зависимости, планирует готовые
узлы, изолирует контексты шагов и объединяет записанные артефакты. В параллельном
режиме независимые узлы могут выполняться одновременно; конфликтующие записи
отклоняются, если граф зависимостей не задаёт порядок перезаписи.

В `InferencePipeline.run()` можно передать `threading.Event` через параметр
`cancel_event`. После получения сигнала планировщик перестаёт запускать новые
узлы и отменяет ещё не начатые задачи. Уже выполняющиеся шаги, включая последний,
могут завершиться. Конвейер дожидается рабочих потоков и оставляет исходные
артефакты без изменений. При отмене он выдаёт `InferenceCancelledError`.
Если выполняющийся шаг завершается с ошибкой во время отмены, передаётся
исключение этого шага. Без `cancel_event` вызов работает как прежде.

По умолчанию `run()` вызывает необязательный метод шага
`release_resources()` после его завершения. Вызов
`run(context, retain_resources=True)` сохраняет ресурсы для последовательных
запусков на одном устройстве. Такой pipeline лениво создаёт один executor и
переиспользует его рабочие потоки между запусками. Вызовы без сохранения
ресурсов используют временный executor, который завершается до возврата из
`run()`. Для каждого запуска создавайте новый контекст.
После последнего запуска, ошибки или отмены вызовите `pipeline.close()`.
Метод очистки освобождает только ресурсы шага, сохраняет доступность
возвращённых артефактов и допускает повторный вызов. `XAIStep` передаёт
очистку вложенному шагу и восстанавливает исходный callback после каждого запуска.

::: chimera_ml.inference.pipeline.InferencePipeline

::: chimera_ml.inference.pipeline.InferenceProgress

::: chimera_ml.inference.pipeline.InferenceCancelledError

## Функции построения и вспомогательные функции

Используйте `build_inference_step` для одного шага, построенного через реестр, и
`build_inference_pipeline` для полного `InferenceConfig`. Выбор устройства
(`auto`, `cpu`, `cuda`) выполняет `resolve_inference_device`.

::: chimera_ml.inference.builders.build_inference_step

::: chimera_ml.inference.builders.build_inference_pipeline

::: chimera_ml.inference.utils.resolve_inference_device

## Объяснимый ИИ (XAI)

Компоненты XAI измеряют чувствительность зарегистрированного шага предсказания
к исключению одной модальности. `XAIStep` оборачивает шаг, который вызывает
`on_prediction` после каждого прямого прохода модели, `explain_batch` выполняет
исходный прогон и вмешательства, `xai_step` является фабрикой из реестра. Подробности
приведены в [руководстве по XAI](../user-guide/xai.md).

::: chimera_ml.inference.steps.xai_steps.XAIStep

::: chimera_ml.inference.steps.xai_steps.explain_batch


::: chimera_ml.inference.steps.xai_steps.xai_step

## Протокол шагов и встроенные компоненты

Пользовательский шаг реализует небольшой протокол `run(ctx) -> ctx`. Встроенный
шаг контрольных точек разрешает локальные ссылки или ссылки HTTP(S) в кэше; шаги
JSON записывают или печатают артефакт `predictions`.

::: chimera_ml.inference.steps.base.BaseInferenceStep

::: chimera_ml.inference.steps.checkpoint_steps.ResolveCheckpointsStep

::: chimera_ml.inference.steps.checkpoint_steps.resolve_checkpoints_step

::: chimera_ml.inference.steps.output_steps.WriteJsonPredictionsStep

::: chimera_ml.inference.steps.output_steps.write_json_predictions_step

::: chimera_ml.inference.steps.output_steps.PrintJsonPredictionsStep

::: chimera_ml.inference.steps.output_steps.print_json_predictions_step


## Контракт плагина Ambivalence Recognition

Отдельный пример регистрирует `ambivalence_recognition_fusion_model` с аргументом
`checkpoint_path`. `inference.fusion.FusionModel.forward(Batch)` возвращает
`ModelOutput.preds` формы `[B, 2]` в порядке Absence, Presence. Входы — статистики
и внутренние logits формы `[B, 4*D+2]` под ключами `face`, `scene`, `audio`, `text`.
Канонические `<modality>_mask` имеют форму `[B]`.
`ambivalence_recognition_fusion_step` предоставляет `on_prediction(model, batch, output)`
для встроенного XAI. См. [описание примера](../user-guide/inference.md#ambivalence-recognition).


## Объявления Studio {#studio-declarations}

См. [разработку плагинов](../extending/plugins.md#studio-plugin-configuration).

::: chimera_ml.studio.config.StudioConfig

::: chimera_ml.studio.config.TaskSpec

::: chimera_ml.studio.config.TaskType

::: chimera_ml.studio.config.ModalitySpec

::: chimera_ml.studio.config.SampleSpec
