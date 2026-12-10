# ORAGEN Example Plugin

This example requires Chimera ML 0.4.0 or later.

The inference integration uses `configs/inference.yaml` and `src/oragen/plugin.py`. The package exposes `oragen.plugin:register` and `oragen.plugin:get_studio_config` through the Chimera ML plugin entry points.

The package includes five existing demonstration clips and matching JPEG frames. Open **Demo videos** in Studio after installation. To update the gallery, place the video and its matching JPEG (same stem) in `samples/demo/`. Keep the selection to five pairs.

The selection uses existing showcase clips introduced in commit `c5eeb12`. The [ORAGEN project page](https://smil-spcras.github.io/ORAGEN/) describes the research. Individual upstream clip sources and license identifiers are not recorded in this repository. The project owner approved packaging these existing clips with this example. The filenames are historical identifiers.

This directory contains an example plugin package for `chimera-ml` based on
the ORAGEN approach from the original project:

- project page: https://smil-spcras.github.io/ORAGEN/
- original repository: https://github.com/markitantov/ORAGEN

ORAGEN is an audio-visual approach for occlusion-robust gender recognition and
age estimation. In the original work, the bimodal model uses intermediate
features from unimodal transformer-based models together with Multi-Task
Cross-Modal Attention (MTCMA) blocks and can jointly predict gender, age, and
protective mask type.

This `chimera-ml` example provides:

- audio pipeline (`audio_*` configs),
- multimodal fusion pipeline (`multimodal_*` configs),
- registry-driven video inference pipeline (`inference.yaml`),
- registry components loaded via entry point `chimera_ml.plugins`.

Code lives in `src/oragen/`, training configs in `configs/`, the inference config in
`configs/inference.yaml`, and the helper export script in `scripts/`. The Python package is
`oragen`; its plugin entry point is `oragen = oragen.plugin:register`. The
distribution name remains `chimera-ml-oragen`.

Registered components:

- datamodules: `agender_audio_datamodule`, `agender_fusion_datamodule`
- models: `agender_audio_w2v2_model`, `agender_audio_hubert_model`,
  `agender_sota_model`, `agender_image_vit_gsa_model`,
  `agender_image_vit_dpal_model`, `agender_multimodal_model_v1`,
  `agender_multimodal_model_v2`, `agender_multimodal_model_v3`
- loss: `agender_loss`
- metrics: `age_mae_metric`, `age_pcc_metric`,
  `gender_prf_macro_metric`, `mask_uar_metric`
- callback: `grouping_callback`
- inference steps: `oragen_extract_audio_step`, `oragen_vad_step`, `oragen_face_detection_step`,
  `oragen_build_windows_step`, `oragen_extract_audio_features_step`,
  `oragen_extract_image_features_step`, `oragen_fusion_step`,
  `oragen_aggregate_windows_step`
- built-in inference output steps used by the config:
  `print_json_predictions_step`, `write_json_predictions_step`

Packaging note: `setuptools` discovers the `oragen` package and its subpackages
under `src`.

## 1) Install

For the no-training Studio path, follow the [Studio Quick Start](../../docs/en/inference/studio.md#quick-start).

From repository root:

```bash
python -m pip install -e ./examples/oragen
```

Alternative with Poetry:

```bash
poetry add ./examples/oragen
```

After installation, `chimera-ml` discovers this plugin automatically.

## 2) Verify Plugin Registration

```bash
chimera-ml plugins list
chimera-ml registry list --type datamodules
chimera-ml registry list --type models
```

Note: `chimera_ml` command alias also works, but docs use `chimera-ml`.

## 3) Update Config Paths

Before running, edit paths in YAML configs to match your machine.

Audio configs (`configs/audio_train.yaml`, `configs/audio_test.yaml`):

- `data.params.features_root`
- `data.params.corpora.*.data_root`
- `data.params.corpora.*.labels_file_path`
- `data.params.corpora.*.vad_path`

Multimodal configs (`configs/multimodal_train.yaml`,
`configs/multimodal_test.yaml`):

- `data.params.features_root`
- `data.params.corpora.*.data_root`
- `data.params.corpora.*.labels_file_path`
- `data.params.corpora.*.vad_path`
- `data.params.audio_feature_extractor.checkpoint_path`
- `data.params.image_feature_extractor.checkpoint_path`

The multimodal pipeline expects ORAGEN-style cached `.dat` files with
`acoustic_features` and `visual_features`. Generate these features with the
original ORAGEN extraction pipeline first, or point `features_root` to an
existing cache.

## 4) Validate Config

```bash
chimera-ml validate-config --config-path examples/oragen/configs/multimodal_train.yaml
```

## 5) Run Experiments

Inference from video:

```bash
chimera-ml inference \
  --input video.mp4 \
  --config-path examples/oragen/configs/inference.yaml
```

The canonical parallel configuration prints the JSON envelope to stdout. To
write a file with `--output`, use a copy of the configuration that explicitly
adds `write_json_predictions_step` after `oragen_aggregate_windows_step`.

The ready-to-run inference config expects:

- a readable input video path
- Python dependencies from `examples/oragen/pyproject.toml` installed
- either a working `torchcodec` runtime for your platform, or `ffmpeg` available as a fallback
- network access for the first checkpoint download, or already cached/local ORAGEN checkpoints
- enough writable space in `~/.cache/chimera_ml/checkpoints/` (or an explicitly
  configured cache directory)

Current inference flow:

- convert input video to mono `16 kHz` audio
- run Silero VAD
- sample video at `1 fps`
- detect the best face on each sampled frame with `YOLO("yolo26n.pt")`
- build fixed `4s` windows
- resolve ORAGEN audio/image/fusion checkpoints with `resolve_checkpoints_step`
- extract audio and image features in independent DAG branches
- run `agender_multimodal_model_v3`
- aggregate window predictions for the whole video

The ORAGEN inference config resolves model weights into the shared `checkpoints`
artifact before downstream steps run:

```yaml
- name: "resolve_checkpoints_step"
  params:
    cache_dir: "~/.cache/chimera_ml/checkpoints"
    checkpoints:
      audio: "https://huggingface.co/markitantov/ORAGEN/resolve/main/audio_model.pt"
      image: "https://huggingface.co/markitantov/ORAGEN/resolve/main/image_model.pt"
      fusion: "https://huggingface.co/markitantov/ORAGEN/resolve/main/multimodal_model.pt"

- name: "oragen_extract_audio_features_step"
  after: ["oragen_build_windows_step", "resolve_checkpoints_step"]
  params:
    gender_class_names: ["female", "male"]

- name: "oragen_extract_image_features_step"
  after: ["oragen_build_windows_step", "resolve_checkpoints_step"]

- name: "oragen_fusion_step"
  after: ["oragen_extract_audio_features_step", "oragen_extract_image_features_step"]
  params:
    gender_class_names: ["female", "male"]
    age_scale: 100.0
```

On the first run, `resolve_checkpoints_step` prints where each checkpoint is
downloaded and stores it under `~/.cache/chimera_ml/checkpoints/`. Files can be
reused across runs because this is independent of the per-run `work_dir`. Studio
deletes that temporary `work_dir` after each successful or failed inference,
while the persistent checkpoint cache remains. The cache is a disk cache for
downloaded files; it is separate from model objects loaded into memory. A
concurrent download may issue more than one HTTP request, but each writer uses
its own temporary file and atomically publishes a complete result. Set
`force_download: true` to replace a cached file explicitly. The resolver does
not detect remote content changes when the URL is unchanged.

If a checkpoint key is missing from `artifacts["checkpoints"]`, or the resolved
path is not a file, inference now fails early with a direct message from the
step that requested it.

`yolo26n.pt` is still resolved separately by Ultralytics and may use its own
model cache.

DAG inference:

You can also describe inference as a small DAG instead of a purely sequential
list of steps. For that, annotate steps with:

- each step still has the same shape as before: `name` plus optional `params`
- set `pipeline.parallel: true` to switch the whole inference config into DAG mode
- without `pipeline.parallel: true`, steps still run sequentially in config order
- `after`: which earlier steps must finish before this one starts in DAG mode.
  The canonical pipeline runs audio and image feature extraction concurrently
  after the shared windows and checkpoint stages; Fusion joins records by
  explicit window index.

By default, a DAG node is identified by its step `name`. If the same step name
is reused multiple times in one DAG, assign explicit `id` values only to those
repeated steps and reference them from `after`.

If two DAG steps write the same artifact key, the pipeline raises an error.
If DAG mode is enabled but no step uses `after`, the builder emits a warning.

Example where only repeated steps need `id`:

```yaml
pipeline:
  parallel: true

steps:
  - name: extract_audio_step
    params:
      sample_rate: 16000

  - name: vad_step
    after: [extract_audio_step]

  - id: detector_fast
    name: face_detection_step
    after: [extract_audio_step]
    params:
      conf: 0.25
      model: yolo26n.pt
      fps: 1.0

  - id: detector_accurate
    name: face_detection_step
    after: [extract_audio_step]
    params:
      conf: 0.5
      model: yolo26n.pt
      fps: 1.0

  - name: build_windows_step
    after: [vad_step, detector_fast, detector_accurate]
    params:
      win_max_length: 4
      win_shift: 2
      win_min_length: 1
```

Multimodal training:

```bash
chimera-ml train --config-path examples/oragen/configs/multimodal_train.yaml
```

Multimodal evaluation:

```bash
chimera-ml eval --config-path examples/oragen/configs/multimodal_test.yaml --checkpoint-path path/to/checkpoint.pt
```

Audio training:

```bash
chimera-ml train --config-path examples/oragen/configs/audio_train.yaml
```

Audio evaluation:

```bash
chimera-ml eval --config-path examples/oragen/configs/audio_test.yaml --checkpoint-path path/to/checkpoint.pt
```

Optional diagnostics:

```bash
chimera-ml doctor
```

## 6) Related publications

Markitantov M., Ryumina E., Karpov A. Audio-visual occlusion-robust gender recognition and age estimation approach based on multi-task cross-modal attention. // Expert Systems with Applications. 2026. vol. 296. ID 127473. https://doi.org/10.1016/j.eswa.2025.127473

BibTeX:

```bibtex
@article{markitantov2026oragen,
  author = {Markitantov, Maxim and Ryumina, Elena and Karpov, Alexey},
  title = {Audio-visual occlusion-robust gender recognition and age estimation approach based on multi-task cross-modal attention},
  journal = {Expert Systems with Applications},
  volume = {296},
  pages = {127473},
  year = {2026},
  month = jan,
  doi = {10.1016/j.eswa.2025.127473},
  url = {https://doi.org/10.1016/j.eswa.2025.127473}
}
```

## Package isolation

The Python package is `oragen`. Both example plugins can be installed
in the same environment. Example-owned inference registry keys now start with
`oragen_`; use the updated `configs/inference.yaml` or add that prefix
to the example step names and `after` references in older custom YAML files,
including the nested fusion step inside `xai_step`. Built-in steps such as
`xai_step` and model registry keys are unchanged. Reinstall an older editable
installation after updating the source tree.

The distribution name remains `chimera-ml-oragen`. The shorter Python package
name does not change checkpoint parameter names or require new pretrained weights.
The training wrapper can be invoked with `python -m oragen.train`.
When building a wheel from an existing checkout, remove the example’s generated
`build/` directory first so stale package files are not included.

The installed package includes its inference YAML and automatically adds its task to `chimera-ml studio` from any directory. Git URL installation requires Git and an available release tag. Python 3.12 is recommended for ready examples. Every Studio inference creates a new temporary `work_dir`; checkpoints in the persistent cache are reused between runs when the URL and cache path are unchanged.

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/oragen"
chimera-ml studio
```
