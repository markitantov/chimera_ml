# Ambivalence Recognition

The inference integration uses `configs/inference.yaml` and `src/ambivalence_recognition/plugin.py`. The package exposes `ambivalence_recognition.plugin:register` and `ambivalence_recognition.plugin:get_studio_config` through the Chimera ML plugin entry points.

Studio discovers optional local demonstration clips and matching JPEG previews from
`examples/ambivalence_recognition/samples/demo/`. The directory is intentionally ignored
by Git and is not included in wheel or sdist builds. The clips are derived from the BAH
dataset and must not be redistributed without the dataset licensor's written approval.

Four-modality, video-level TOMAR inference using Chimera ML's inference DAG,
checkpoint resolver, XAI callback and Studio discovery. The Python namespace,
entry-point names and custom registry keys use `ambivalence_recognition`.
The distribution is `chimera-ml-ambivalence-recognition`.

## Install

This example requires Chimera ML 0.4.1 or later.

From the Chimera ML checkout, using Python 3.12:

```bash
python -m pip install -e '.[studio]'
python -m pip install -e 'examples/ambivalence_recognition'
```

Install FFmpeg separately and put it on PATH (or set `FFMPEG_BINARY`). The
example package installs the reference `mamba-ssm-macos==1.0.2` implementation;
its pure PyTorch Mamba also runs on CPU/Linux. Do not silently substitute another
Mamba backend when comparing checkpoints. Registration and Studio discovery defer
feature extractor loading until inference runs.

The reference used torch 2.4.1, torchvision 0.19.1, transformers 4.46.3 and
ultralytics 8.4.56. The example allows newer compatible versions so it can be
installed alongside ORAGEN and Affective States Recognition. Reproduction must
compare both implementations in the same environment; dependency upgrades are
not proof of numerical equivalence. CPU execution is supported. CUDA retains the
reference's float16 wav2vec2/VideoMAEv2 backbones and float32 temporal heads; no
additional precision conversion is introduced.

The portable installation uses `mamba-ssm-macos==1.0.2` for the checkpoint-
compatible `mamba_ssm.modules.mamba_simple.Mamba` API on CPU and CUDA. The
installed package in the supported portable setup does not provide
`selective_scan_cuda` or `causal_conv1d` extensions, so this is the reference
PyTorch execution path. Do not install the official `mamba-ssm` distribution in
the same environment: it exports the same `mamba_ssm` namespace. An optimized
CUDA backend may be tested only in a separate environment after strict
state-dict, output, XAI and performance comparisons; no such backend is enabled
by default.

## Published TOMAR checkpoints

The published model repository is [`markitantov/TOMAR`](https://huggingface.co/markitantov/TOMAR).
The canonical YAML pins its public checkpoint URLs to revision
`587a5795b8381eaa496ea06aaeb5c51bb8844690` and resolves these **ten files**:

| Local source under your weight directory | HF repository path / checkpoint key |
| --- | --- |
| `face/yolov8n-face.pt` | same path; `face_detector` |
| `face/torchscript_model_0_66_37_wo_gl.pth` | same path; `face_extractor` |
| `face/best_face_model.pt` | same path; `face` |
| `scene/mamba_trial_0758.pt` | same path; `scene` |
| `audio/a_bimamba_bc2c58ce_24.pt` | same path; `audio` |
| `fusion/best_multimodal_model_four_modalities.pt` | same path; `fusion` |
| `text/roberta_bah/model.safetensors` | same path; `text` |
| `text/roberta_bah/config.json` | same path; `text_config` |
| `text/roberta_bah/tokenizer.json` | same path; `text_tokenizer` |
| `text/roberta_bah/tokenizer_config.json` | same path; `text_tokenizer_config` |

Do not upload the three-modality fusion checkpoint for this pipeline. Source
modules, videos and pretrained backbone copies are not needed in this repository.
The pretrained backbones retain their original upstream repositories and revisions:

| Backbone | Repository | Revision |
| --- | --- | --- |
| Scene | `OpenGVLab/VideoMAEv2-Base` | `78c337a418cc4adaf7f1ff6c7ba343418393966b` |
| Audio | `facebook/wav2vec2-large-robust` | `2493a2c576276145c3e066d9243b0e391fab673a` |
| Transcription | `openai/whisper-large-v3-turbo` | `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` |

`resolve_checkpoints_step` handles every task checkpoint, using its normal cache
and local-path support. The default `cache_dir` is persistent, so repeat runs
reuse the downloaded files. The current built-in HTTP resolver supports public
URLs; for a private repository, download with authenticated HF tooling first and
configure local file paths. No custom resolver or credential handling is added.

For offline verification, copy `configs/inference.yaml` to an ignored local
configuration and replace checkpoint URLs with matching local filenames. Paths
must be absolute if Studio is launched from another working directory. The four
RoBERTa files must retain their canonical filenames.

## CLI and Studio

```bash
chimera-ml inference --input /path/to/video.mp4 \
  --config-path examples/ambivalence_recognition/configs/inference.yaml
chimera-ml studio
```

After package installation, Studio discovers **Ambivalence Recognition** from any
working directory via `chimera_ml.inference_configs`. The installed YAML is built
from the single canonical `configs/inference.yaml`; there is no second source copy.
Install the plugin in editable mode to use the checkout’s canonical YAML in Studio. Use
`chimera-ml inference --config-path PATH` to run a standalone configuration.

The result contains the final `Absence`/`Presence` probabilities (class indices
0/1), modality availability and the full transcript. It also includes
`predictions.segments` with independent predictions and XAI linked by
`sample_id`. Studio shows the raw segments and an aggregated view of their
overlaps. The video summary averages the segment probabilities.

## DAG and parallel execution

```mermaid
flowchart LR
    segments[build_segments_step]
    extract[extract_audio_step]
    weights[resolve_checkpoints_step]
    extract --> transcribe[transcribe_audio_step]
    segments --> transcribe
    weights --> visual[extract_face_features_step: Face and Scene]
    segments --> visual
    extract --> audio[extract_audio_features_step]
    segments --> audio
    weights --> audio
    transcribe --> text[extract_text_features_step]
    weights --> text
    visual --> xai[xai_step wrapping fusion_step]
    audio --> xai
    text --> xai
    xai --> output[print_json_predictions_step]
```

The canonical YAML uses `pipeline.parallel: true`. The build step takes
`seg_max_length: 4`, `seg_shift: 2` and `seg_min_length: 1` in seconds and
uses the video timeline even when no audio is present. The visual step
feeds both models from one decode. Whisper, the audio extractor and the visual
step all read the same segment plan. Set `pipeline.parallel: false` in a
configuration copy for a sequential comparison. To disable XAI, replace the
`xai_step` node with `name: "ambivalence_recognition_fusion_step"`, remove its
`params`, retain its `after` dependencies and update the output step's `after` to
`["ambivalence_recognition_fusion_step"]`.

The steps live in `inference/segments.py`, `inference/preprocessing.py`,
`inference/extract_features.py` and `inference/fusion.py`. The segment plan
is required. `inference/visual_segments.py` supplies the shared decoder for
one or several segments. Transformers and Ultralytics initialization is guarded by a
process-wide lock because both can mutate global PyTorch state; ordinary feature
inference remains parallel. Chimera remains the only DAG scheduler. There is no
profiling step; fusion reports the reference RTF summary after all branches
finish. In parallel mode branch timings overlap, so their sum is not wall time.

Chimera deep-copies artifacts for each scheduled step. The visual step retains
sampled RGB Scene frames and prepared face tensors only for active windows.
The modality feature sequences, logits and shapes are keyed by `sample_id`.
FFmpeg decodes audio once. Audio features and segment transcription always
use the segment's audio slice. The full audio track provides the video
transcript, which Whisper reuses for a segment that covers the entire waveform. Concurrent backbones increase
peak memory and may compete for the same GPU. Thread limits such as
`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` can help avoid CPU oversubscription; benchmark
rather than assuming parallel execution is faster.

## Reuse and new components

| Component | Reuse / reason for example-specific implementation |
| --- | --- |
| Configuration, context, DAG, registry injection | Existing `InferenceConfig`, `InferenceContext`, `InferencePipeline`, `INFERENCE_STEPS`; no new framework or scheduler |
| Checkpoint downloads and JSON output | Built-in `resolve_checkpoints_step`, `print_json_predictions_step`; `write_json_predictions_step` can be appended with `after: ["xai_step"]` |
| `ambivalence_recognition_extract_face_features_step` | ORAGEN/ASR detection uses different sampling, tracking and preprocessing; this checkpoint needs largest-face detection, an in-memory JPEG round trip, nearest resize and BGR mean subtraction; shared scene sampling uses the same decode pass |
| `ambivalence_recognition_extract_audio_step` | ORAGEN/ASR extraction/VAD/windowing does not preserve the reference's full-track FFmpeg float32 decode and absent-track behavior; one array feeds both audio and Whisper |
| `ambivalence_recognition_build_segments_step` | Builds the shared window plan from the video frame count and rate, including videos without audio |
| `ambivalence_recognition_extract_audio_features_step` | Existing emotion/audio extractors differ in PCM16 round trip, full-track sample-standard-deviation normalization, layer 10 selection, pair pooling and BiMamba/head logits |
| `ambivalence_recognition_extract_text_features_step` | Must preserve Whisper revision/settings, silence behavior and RoBERTa hidden states for valid tokens plus classifier logits |
| `ambivalence_recognition_fusion_step` | Built-in `tomar_fusion_model` uses different projection, residual/gate activations and head; this example-specific step loads the actual checkpoint strictly and preserves its parameter keys |
| XAI | Existing `xai_step` and `on_prediction(model, batch, output)`; only compact features are reevaluated |

All custom inference keys above use `name` plus optional `params`. The registered
model factory is `ambivalence_recognition_fusion_model(checkpoint_path=...)`.
`inference.fusion.FusionStep` loads `models.fusion_model.FusionModel`, which
accepts a checkpoint mapping and implements `BaseModel.forward(Batch) -> ModelOutput`.

## Features and XAI

`Batch.inputs[modality]` stores population mean/std and first-difference mean/std,
followed by **both internal logits**. Packed widths are audio 1026, text 3074,
face 514 and scene 514. Canonical `Batch.masks["<modality>_mask"]` contains `[B]`
availability. Empty extraction results become missing modalities before the original statistics
function is called, avoiding empty-sequence NaNs without changing that function.

Every mask/remove intervention excludes the complete modality bundle. The actual
reference supports an absent text anchor by setting its base to zero, so text
ablation is evaluated. Present modalities report `evaluated`; missing modalities
report `already_missing`. A modality that the model cannot ablate is reported as
`unsupported` with a reason; it is not treated as a zero contribution. Signed
delta is baseline minus ablated **class logit**, with class labels and units
declared in YAML. Gate values and residual magnitudes are not advertised as
importance. Heavy extractors do not rerun during ablation.

The inference configuration uses Whisper large-v3-turbo (revision
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9`) instead of the original research
pipeline's large-v3 configuration. Whisper uses eager attention on Apple MPS. The original model remains available by
setting both `model_name: openai/whisper-large-v3` and its matching revision
`06f233fe06e710322aca913c1bc4249a0d71fce1`; known model/revision mismatches are
rejected. This is a runtime and prediction-stability optimization, not a
classification-quality claim: no labelled TOMAR development or validation
split was available, so WER, CER, accuracy and F1 are not reported.

The canonical face branch uses deterministic stratified `frame_limit: 500`
per segment with seed 42. Scene receives 16 uniformly sampled frames per
segment, while audio and text features use the corresponding waveform slice.
The full transcript is generated separately from the continuous audio track. Set
`frame_limit: null` to process all decoded face frames.

For local Studio browser acceptance in an environment with an HTTP proxy,
allow loopback connections explicitly and install the Chromium runtime once:

```bash
NO_PROXY=127.0.0.1,localhost,::1 \\
no_proxy=127.0.0.1,localhost,::1 \\
STUDIO_BROWSER_TESTS=1 python -m pytest tests/studio/test_browser.py -v
playwright install chromium
```

The application does not bypass proxy settings automatically. Browser tests
also require a locally installed Chromium runtime.

## Source preservation

The model modules, including the VideoMAEv2 sources, preserve the supplied
architecture, state-dict names and preprocessing. The VideoMAEv2 source carries
its upstream MIT notice in the package. The published package contains all
runtime sources it needs.
