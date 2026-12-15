# Architecture

The `src/chimera_ml` package is split by runtime responsibility:

- `core`: `Batch`, `ModelOutput`, `ExperimentConfig`, and `Registry`;
- `data`: datamodule and loader normalization/collation helpers;
- `models`, `losses`, and `metrics`: model boundary and built-in training
  primitives;
- `training`: `Trainer`, builders, optimizer/scheduler factories, and sweeps;
- `callbacks` and `logging`: lifecycle hooks, local logs, and MLflow;
- `inference`: YAML-driven steps, shared artifacts, and sequential/DAG
  execution;
- `utils`: entry-point loading, seeds, sweep helpers, and source snapshots.

The CLI composes these pieces. It does not contain task-specific datasets or
models. Those live in an installed plugin and register factories under the
same process-wide registry objects.

The model boundary is explicit: a dataloader yields `Batch`, a model accepts
`Batch` and returns `ModelOutput`, losses consume both, and metrics update from
both. This keeps a plugin independent of the CLI's command implementation.

## Component interaction diagrams

### Training and Validation Component Interaction

[![Training and Validation Component Interaction](../assets/architecture/training-validation.png)](../assets/architecture/training-validation.pdf)

### Inference and XAI Component Interaction

[![Inference and XAI Component Interaction](../assets/architecture/inference-xai.png)](../assets/architecture/inference-xai.pdf)

The diagrams are conceptual component interactions, not exact call traces. In a
parallel inference DAG, every node receives a copy of the artifacts and only
artifacts explicitly written through `set_artifact` are merged. An `XAIStep`
wraps a prediction step, temporarily installs its collector as `on_prediction`,
and restores the original callback; the prediction step calls that callback
after its model forward pass. Its remove and mask policies alter the selected
modality for the intervention.
`ModelOutput.aux` is model-specific, and the JSON writer exports predictions
rather than every XAI artifact. Held-out evaluation is a separate workflow.

The diagram shows one run. Studio discovers installed `StudioConfig` entry points
before inference. An opted-in pipeline can retain models and its executor
across runs, while each run starts with a fresh context and artifacts.
