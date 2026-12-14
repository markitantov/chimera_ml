# Inference API

Inference executes a configured sequence or dependency graph of steps. The
configuration describes the pipeline, builders resolve step factories from
`INFERENCE_STEPS`, each step reads/writes artifacts in an
`InferenceContext`, and the pipeline returns the updated context. For command
line usage, see [Inference](../user-guide/inference.md).

## Configuration

`InferenceConfig` exposes pipeline name, parallel mode, steps, and requested
runtime device from an inference YAML mapping.

::: chimera_ml.inference.config.InferenceConfig

## Context and graph

`InferenceContext` is the mutable artifact store passed to steps. An
`InferenceGraphNode` associates one step with its `after` dependencies.

::: chimera_ml.inference.context.InferenceContext

::: chimera_ml.inference.pipeline.InferenceGraphNode

## Pipeline

`InferencePipeline` validates node identifiers and dependencies, schedules
ready nodes, isolates step contexts, and merges written artifacts. In parallel
mode, unrelated nodes may run concurrently; conflicting artifact writes are
rejected unless the dependency graph makes the overwrite ordered.

Pass an optional `threading.Event` as `cancel_event` to `InferencePipeline.run()`.
Once the scheduler observes the signal, it stops submitting nodes and cancels
futures that have not started. Steps already executing are allowed to finish,
including the last step. The pipeline waits for its workers and leaves the
caller's artifacts unchanged. It raises `InferenceCancelledError` on
cancellation. If an active step fails while the pipeline is draining, its
exception takes precedence. Calls without `cancel_event` behave as before.

By default, `run()` releases resources exposed by a step's optional
`release_resources()` hook after that step finishes. Use
`run(context, retain_resources=True)` with a fresh context for each sequential
run to reuse resources on the same device. The retained pipeline lazily creates
one executor and reuses its workers across these runs. Calls without retention
use a temporary executor that is shut down before `run()` returns. Call `pipeline.close()` after the
last run and after a failed or cancelled retained run. The hook must release
only step-owned resources, leave returned artifacts usable, and be safe to
call more than once. `XAIStep` forwards cleanup to its wrapped step and
restores the original prediction callback after each run.

::: chimera_ml.inference.pipeline.InferencePipeline

::: chimera_ml.inference.pipeline.InferenceProgress

::: chimera_ml.inference.pipeline.InferenceCancelledError

## Builders and utilities

Use `build_inference_step` for one registry-backed step and
`build_inference_pipeline` for a complete `InferenceConfig`. Device selection
accepts `auto`, `cpu`, or `cuda` through `resolve_inference_device`.

::: chimera_ml.inference.builders.build_inference_step

::: chimera_ml.inference.builders.build_inference_pipeline

::: chimera_ml.inference.utils.resolve_inference_device

## Explainable AI

The XAI components measure leave-one-modality-out sensitivity for a registered
prediction step. `XAIStep` wraps a step that calls `on_prediction` after each
model forward, `explain_batch` performs the baseline and modality interventions,
`xai_step` is the registry factory. See the [XAI guide](../user-guide/xai.md) for the
callback contract, intervention policies, and artifact schema.

::: chimera_ml.inference.steps.xai_steps.XAIStep

::: chimera_ml.inference.steps.xai_steps.explain_batch


::: chimera_ml.inference.steps.xai_steps.xai_step

## Step protocol and built-ins

Custom steps implement the small `run(ctx) -> ctx` protocol. The built-in
checkpoint step resolves local or HTTP(S) references into a cache; JSON steps
write or print the `predictions` artifact.

::: chimera_ml.inference.steps.base.BaseInferenceStep

::: chimera_ml.inference.steps.checkpoint_steps.ResolveCheckpointsStep

::: chimera_ml.inference.steps.checkpoint_steps.resolve_checkpoints_step

::: chimera_ml.inference.steps.output_steps.WriteJsonPredictionsStep

::: chimera_ml.inference.steps.output_steps.write_json_predictions_step

::: chimera_ml.inference.steps.output_steps.PrintJsonPredictionsStep

::: chimera_ml.inference.steps.output_steps.print_json_predictions_step


## Ambivalence Recognition plugin contract

The optional example registers `ambivalence_recognition_fusion_model` with a
`checkpoint_path` argument. `inference.fusion.FusionModel.forward(Batch)`
returns `ModelOutput.preds` of shape `[B, 2]`, ordered Absence, Presence.
Inputs are packed `[B, 4*D+2]` statistics and internal logits, keyed by `face`,
`scene`, `audio`, `text`. Canonical `<modality>_mask` values have shape `[B]`.
`ambivalence_recognition_fusion_step` exposes `on_prediction(model, batch, output)`
for the built-in XAI wrapper. See the [example overview](../user-guide/inference.md#ambivalence-recognition-example).


## Studio declarations

See [Authoring a plugin](../extending/plugins.md#studio-plugin-configuration).

::: chimera_ml.studio.config.StudioConfig

::: chimera_ml.studio.config.TaskSpec

::: chimera_ml.studio.config.TaskType

::: chimera_ml.studio.config.ModalitySpec

::: chimera_ml.studio.config.SampleSpec
