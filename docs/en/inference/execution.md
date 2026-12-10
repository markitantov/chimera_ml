# Sequential and parallel pipelines

See [Inference and XAI Component Interaction](pipeline.md#inference-and-xai-component-interaction) for the relationship between prediction, XAI, artifacts, and writers.

## Sequential execution

When `pipeline.parallel` is omitted or `false`, the builder links steps in configuration order. The first step has no dependency; every later step depends on the previous one, so it receives all artifacts written upstream.

```yaml
pipeline:
  name: sequential-demo
  parallel: false
steps:
  - name: prepare_input_step
  - name: resolve_checkpoints_step
    params:
      checkpoints: {model: /models/model.pt}
  - name: prediction_step
    after: [ignored-for-sequential-scheduling]
    params: {checkpoint_key: model}
  - name: write_json_predictions_step
```

The `after` field is not used to reorder a sequential pipeline. The CLI `--output` can create or override the JSON writer in this mode. The writer's default path is the input path with its suffix replaced by `.json`.

## Parallel DAG execution

With `pipeline.parallel: true`, `after` is authoritative. Node IDs default to `name`; repeated registry names require explicit unique IDs. Nodes without `after` are independent roots and may run concurrently. A downstream node starts after all listed dependencies complete.

```text
prepare ─────┬──> audio_features ──┐
             └──> video_features ──┴──> predict ──> write_json
```

```yaml
pipeline:
  name: dag-demo
  parallel: true
steps:
  - name: prepare_input_step
  - id: audio
    name: extract_audio_step
    after: [prepare_input_step]
  - id: video
    name: extract_video_step
    after: [prepare_input_step]
  - name: prediction_step
    after: [audio, video]
  - name: write_json_predictions_step
    after: [prediction_step]
```

The step names above are illustrative plugin keys; verify them in your environment. The DAG mechanism itself is core behavior.

Each node receives a copy of the current artifact mapping. Only keys written with `set_artifact` are merged back. A downstream node may overwrite an upstream key when it depends on that owner; unrelated branches may not write the same key. This is artifact scheduling, not automatic batching or parallelization inside a model.

The builder/pipeline rejects missing dependencies, self-dependencies, duplicate IDs, and dependency cycles. In parallel mode, unordered conflicting writes raise an artifact ownership `ValueError`. If parallel mode has multiple nodes but no `after` fields, the builder emits a warning because all nodes are independent roots. Output writers must be declared explicitly with their dependency chain.

## Observing pipeline execution

Pass an optional keyword-only callback to `InferencePipeline.run`. The immutable `InferenceProgress` snapshot contains `total`, `completed`, and `active_steps`, a tuple of active node IDs in configuration order. The first snapshot has zero completed nodes. Worker threads report start and exit, and the scheduler increments completion only after a successful merge. Callbacks for one run are serialized across scheduler and worker threads. Keep them brief and thread-safe across independent runs. Ordinary observer exceptions are logged without replacing inference or merge errors. A failed step or merge does not increase the completed count. Snapshots report changes in scheduler state, so they carry neither elapsed times nor an estimated time remaining. An observer does not control cancellation. Steps and CLI callers can continue using `run(ctx)`.

```python
from chimera_ml.inference import InferenceProgress, build_inference_pipeline


def report(progress: InferenceProgress) -> None:
    print(progress.completed, progress.total, progress.active_steps)


result = build_inference_pipeline(config).run(context, progress_callback=report)
```
