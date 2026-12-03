# Ambivalence Recognition

Four-modality, video-level TOMAR inference using Chimera ML's inference DAG,
checkpoint resolver, XAI callback and Studio discovery. The Python namespace,
entry-point names and custom registry keys use `ambivalence_recognition`.
The distribution is `chimera-ml-ambivalence-recognition`.

## Install

From the Chimera ML checkout, using Python 3.12:

```bash
python -m pip install -e '.[studio]'
python -m pip install -e 'examples/ambivalence_recognition[inference]'
```

Install FFmpeg separately and put it on PATH (or set `FFMPEG_BINARY`). The
`inference` extra includes the reference `mamba-ssm-macos==1.0.2` implementation;
its pure PyTorch Mamba also runs on CPU/Linux. Do not silently substitute another
Mamba backend when comparing checkpoints. Registration and Studio discovery do
not import the optional feature-extraction dependencies.

The reference used torch 2.4.1, torchvision 0.19.1, transformers 4.46.3 and
ultralytics 8.4.56. The example allows newer compatible versions so it can be
installed alongside ORAGEN and Affective States Recognition. Reproduction must
compare both implementations in the same environment; dependency upgrades are
not proof of numerical equivalence. CPU execution is supported. CUDA retains the
reference's float16 wav2vec2/VideoMAEv2 backbones and float32 temporal heads; no
additional precision conversion is introduced.

## Hugging Face upload manifest

The planned repository is `markitantov/TOMAR` (Git remote
`git@hf.co:markitantov/TOMAR`). It does **not** exist yet. The canonical YAML contains
its planned HTTPS resolve URLs; they will work after you create the repository
and upload these **ten files**, preserving the relative paths:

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

Checksums for these ten files are in `HF_UPLOAD_MANIFEST.sha256`.

Do not upload the three-modality fusion checkpoint for this pipeline. Source
modules, videos and pretrained backbone copies are not needed in this repository.
The pretrained backbones retain their original upstream repositories and revisions:

| Backbone | Repository | Revision |
| --- | --- | --- |
| Scene | `OpenGVLab/VideoMAEv2-Base` | `78c337a418cc4adaf7f1ff6c7ba343418393966b` |
| Audio | `facebook/wav2vec2-large-robust` | `2493a2c576276145c3e066d9243b0e391fab673a` |
| Transcription | `openai/whisper-large-v3` | `06f233fe06e710322aca913c1bc4249a0d71fce1` |

`resolve_checkpoints_step` handles every task checkpoint, using its normal cache
and local-path support. For repeat runs, set its `cache_dir` to a persistent
location. After publishing, replace `main` in URLs with a fixed commit SHA for
reproducible runs. The current built-in HTTP resolver supports public URLs; for a
private repository, download with authenticated HF tooling first and configure
local file paths. No custom resolver or credential handling is added.

For local verification before publishing, copy `configs/inference.yaml` to an
ignored `inference.local.yaml` and replace each checkpoint URL with the matching
local filename. Paths must be absolute if Studio is launched from another working
directory. The four RoBERTa files are linked into a run-local directory with their
canonical filenames (using symlinks across filesystems; copied only if neither link type is available).

## CLI and Studio

```bash
chimera-ml inference --input /path/to/video.mp4 \
  --config-path examples/ambivalence_recognition/configs/inference.yaml
chimera-ml studio
```

After package installation, Studio discovers **Ambivalence Recognition** from any
working directory via `chimera_ml.inference_configs`. The installed YAML is built
from the single canonical `configs/inference.yaml`; there is no second source copy.
Before HF publication, launch Studio with the local configuration:

```bash
chimera-ml studio --config-path /absolute/path/to/inference.local.yaml
```

The result contains the final `Absence`/`Presence` probabilities (class indices
0/1), modality availability and transcript. Studio shows the original input and
one explicitly labelled **video-level prediction** spanning the video, with
`sample_id=video-0` shared by prediction and XAI. No frame-level or unimodal
predictions are published. Missing files and dependencies raise normal pipeline
errors visible in CLI/Studio diagnostics.

## DAG and parallel execution

```mermaid
flowchart LR
    extract[extract_audio_step] --> weights[resolve_checkpoints_step]
    weights --> face[extract_face_features_step]
    face --> scene[extract_scene_features_step]
    weights --> audio[extract_audio_features_step]
    weights --> text[extract_text_features_step]
    face --> xai[xai_step wrapping fusion_step]
    scene --> xai
    audio --> xai
    text --> xai
    xai --> output[print_json_predictions_step]
```

The canonical YAML uses `pipeline.parallel: true`. Dependencies refer directly to
step names; there are no `id` fields or separate runtime section. Audio is
extracted first, then checkpoints are resolved before feature branches start.
Scene waits for face's shared video decode. Set `pipeline.parallel: false` in a
configuration copy for a sequential comparison. To disable XAI, replace the
`xai_step` node with `name: "ambivalence_recognition_fusion_step"`, remove its
`params`, retain its `after` dependencies and update the output step's `after` to
`["ambivalence_recognition_fusion_step"]`.

The steps live in `inference/preprocessing.py`, `inference/extract_features.py`
and `inference/fusion.py`. `utils.py` retains the reference's shared decoding
and `StageTimings`. Transformers and Ultralytics initialization is guarded by a
process-wide lock because both can mutate global PyTorch state; ordinary feature
inference remains parallel. Chimera remains the only DAG scheduler. There is no
profiling step; fusion reports the reference RTF summary after all branches
finish. In parallel mode branch timings overlap, so their sum is not wall time.

Chimera deep-copies artifacts for each scheduled step. Face processing therefore
streams video rather than retaining every frame; only sixteen scene frames and
CPU feature sequences/logits are passed downstream. Audio is decoded once, but
its full waveform is copied into branch contexts. Concurrent backbones increase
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
| `ambivalence_recognition_extract_scene_features_step` | Existing image/scene extractors do not implement this VideoMAEv2 token path, sixteen frames, 14×14 spatial pooling and checkpoint-specific Mamba head |
| `ambivalence_recognition_extract_audio_features_step` | Existing emotion/audio extractors differ in PCM16 round trip, full-track sample-standard-deviation normalization, layer 10 selection, pair pooling and BiMamba/head logits |
| `ambivalence_recognition_extract_text_features_step` | Must preserve Whisper revision/settings, silence behavior and RoBERTa hidden states for valid tokens plus classifier logits |
| `ambivalence_recognition_fusion_step` | Built-in `tomar_fusion_model` uses different projection, residual/gate activations and head; this adapter loads the actual checkpoint strictly and preserves its parameter keys |
| XAI | Existing `xai_step` and `on_prediction(model, batch, output)`; only compact features are reevaluated |

All custom inference keys above use `name` plus optional `params`. The registered
model factory is `fusion_model(checkpoint_path=...)`.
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
report `already_missing`. Signed delta is baseline minus ablated **class logit**,
with class labels and units declared in YAML. Gate values and residual magnitudes
are not advertised as importance. Heavy extractors do not rerun during ablation.

Measured CPU/CUDA results and known limitations are recorded in the project
review reports; rerun the supplied local configuration before publishing new
weights.

## Source preservation

The model modules, including the VideoMAEv2 sources, preserve the supplied
architecture, state-dict names and preprocessing. The VideoMAEv2 source carries
its upstream MIT notice in the package. There are no runtime imports from
`_vendor`.
