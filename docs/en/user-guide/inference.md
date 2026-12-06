# Inference overview

Inference is an independent, configuration-driven execution mechanism. It runs an `InferencePipeline` over one input path and a shared `InferenceContext`; it is not a training or evaluation shortcut.

```text
Input
  -> InferenceContext
  -> input preparation
  -> checkpoint resolution
  -> plugin prediction step
  -> optional XAI
  -> postprocessing
  -> output artifacts
```

This is a conceptual flow, not a mandatory fixed pipeline. A real application chooses the steps it needs.

## Training, evaluation, and inference

| Operation | Runtime | Updates parameters? | Typical input/output |
| --- | --- | --- | --- |
| Training | `Trainer.fit` | Yes | DataLoaders with targets -> checkpoints and logs |
| Evaluation | `Trainer.evaluate` via `chimera-ml eval` | No | Configured splits + compatible checkpoint -> metrics/cache |
| Inference | `InferencePipeline` via `chimera-ml inference` | No | One input path -> shared artifacts and optional JSON |

Training YAML sections such as `data`, `loss`, `optimizer`, and `train` do not configure an inference pipeline. Inference YAML has `pipeline`, optional `runtime`, and `steps` instead. `Trainer.evaluate` is for labeled split metrics; inference is for application execution and prediction export.

## What the framework and application provide

The core provides `InferenceConfig`, `InferenceContext`, pipeline scheduling, the `INFERENCE_STEPS` registry, checkpoint resolution, JSON output, and the universal XAI wrapper. The application or plugin provides input preparation, feature extraction, model construction, checkpoint loading, and prediction steps for a particular task. There is no universal core prediction step for every model.

Steps communicate through the context:

- `ctx.input_path` is the CLI input path;
- `ctx.work_dir` is the persistent or temporary working directory;
- `ctx.device` is the resolved `cpu` or `cuda` string;
- `ctx.get_artifact(name, default)` reads upstream values;
- `ctx.set_artifact(name, value)` publishes a value and records ownership for DAG merging;
- `ctx.predictions` is the conventional `predictions` artifact.

A prediction step normally loads a model in evaluation mode, constructs `Batch` objects from prepared data, runs `ModelOutput` under `torch.inference_mode()`, and publishes JSON-compatible predictions. Output steps then print or write those predictions.

Continue with [Run inference](../inference/run.md), [pipeline configuration](../inference/pipeline.md), [built-in steps](../inference/built-in-steps.md), and [XAI](xai.md).


## Ambivalence Recognition example

The separately installed `examples/ambivalence_recognition` package implements
four-modality video-level TOMAR inference. Its registry prefix and Python
namespace are `ambivalence_recognition`. Install it with
`pip install -e 'examples/ambivalence_recognition[inference]'` from the repository.
Studio discovers **Ambivalence Recognition** through the standard inference-config
entry point, including outside the repository. The canonical YAML uses built-in
`resolve_checkpoints_step`, `xai_step` and JSON output steps. It enables
`pipeline.parallel: true` by default, with dependencies referring to step names.
Transformers and Ultralytics first-use initialization is serialized by the
example's initialization lock because both can mutate global PyTorch state;
ordinary feature inference remains parallel and Chimera remains the only DAG
scheduler.

The published [`markitantov/TOMAR`](https://huggingface.co/markitantov/TOMAR)
repository provides the ten task checkpoints pinned by the canonical YAML to
revision `587a5795b8381eaa496ea06aaeb5c51bb8844690`. The example README lists
the files, preprocessing contracts, DAG dependencies and the CLI/Studio commands.
Predictions are video-level, with
Absence/Presence class probabilities; XAI ablates complete feature/logit bundles
without rerunning the extractors. The example-specific fusion step uses
`ambivalence_recognition_fusion_model` and does not replace the built-in
`tomar_fusion_model`.

The canonical TOMAR configuration uses `openai/whisper-large-v3-turbo` at
revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`. This is an inference
configuration change relative to the original research pipeline, not a change
to TOMAR checkpoints or fusion architecture. The original large-v3 remains
available by overriding both `model_name` and its matching revision; known
model/revision mismatches are rejected. No labelled TOMAR development or
validation split is available, so runtime and prediction-stability comparisons
do not establish WER, accuracy, F1, or preserved classification quality.

The canonical face step uses deterministic stratified `frame_limit: 500` with
seed 42. It reports source frames, selected face frames, detected-face frames,
face embeddings and final sequence length. Scene extraction independently uses
16 evenly distributed frames, and audio/text use the complete audio track.
Set `frame_limit: null` to reproduce all decoded face frames.

For Studio browser acceptance behind an HTTP proxy, set loopback exclusions
for both proxy variable spellings and install Chromium once:

```bash
NO_PROXY=127.0.0.1,localhost,::1 \\
no_proxy=127.0.0.1,localhost,::1 \\
STUDIO_BROWSER_TESTS=1 python -m pytest tests/studio/test_browser.py -v
playwright install chromium
```

Studio does not bypass proxy settings automatically.
