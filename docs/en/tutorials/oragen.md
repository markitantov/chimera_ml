# ORAGEN

This example requires Chimera ML 0.4.0 or later.

## Task and architecture

ORAGEN demonstrates audio-visual gender recognition and age estimation with occlusion-robust multimodal fusion. Audio and multimodal training/evaluation are separate workflows. The shipped video inference uses the plugin model agender_multimodal_model_v3, not a core built-in fusion model.

Fusion returns gender logits followed by one age logit. Inference applies softmax to gender and sigmoid(age_logit) * 100 to age, then averages probabilities and age over windows.

## Install and inspect

~~~bash
python -m pip install chimera-ml
python -m pip install -e ./examples/oragen
chimera-ml plugins list
chimera-ml registry list --type inference_steps
chimera-ml registry list --type models
~~~

The plugin entry point is oragen = oragen.plugin:register. Relevant files are configs/audio_{train,test}.yaml, configs/multimodal_{train,test}.yaml, configs/inference.yaml, scripts/export_inference_checkpoint.py, and the audio/, fusion/, common/, and inference/ packages under `src/oragen/`.

Inference uses torchcodec or the plugin ffmpeg fallback, Silero VAD, Ultralytics YOLO, and remote/local Hugging Face weights. The first run needs network access unless all weights are cached.

## Data, caches, and training

Audio configs require features_root, each corpus data_root, labels_file_path, and vad_path. Labels provide gender and age. The dataset reads 16 kHz audio and uses 4-second windows with 2-second shift.

Multimodal configs use VOXCELEB2 and BRAVE-MASKS. Their labels include gender and age and may include mask_type. VAD and media files build windows. features_root contains ORAGEN-style cached records with acoustic_features and visual_features. If absent, configured audio/image feature-extractor checkpoints are needed to create them. The project does not download corpora.

Change features_root, corpora.*.data_root, labels_file_path, vad_path, audio_feature_extractor.checkpoint_path, image_feature_extractor.checkpoint_path, and train_subsets/val_subsets before use. Validate and run paired configs:

~~~bash
chimera-ml validate-config --config-path examples/oragen/configs/audio_train.yaml
chimera-ml train --config-path examples/oragen/configs/audio_train.yaml
chimera-ml eval --config-path examples/oragen/configs/audio_test.yaml \
  --checkpoint-path logs/your_experiment/your_run/checkpoints/last.pt
~~~

~~~bash
chimera-ml validate-config --config-path examples/oragen/configs/multimodal_train.yaml
chimera-ml train --config-path examples/oragen/configs/multimodal_train.yaml
chimera-ml eval --config-path examples/oragen/configs/multimodal_test.yaml \
  --checkpoint-path logs/your_experiment/your_run/checkpoints/last.pt
~~~

Expected artifacts are logs, checkpoints, grouped metrics, optional confusion figures, and snapshots beneath the configured run directory.

## Video inference

The shipped config is a parallel-capable DAG:

    input video -> {oragen_extract_audio_step, resolve_checkpoints_step}
      -> {oragen_vad_step, oragen_face_detection_step} -> oragen_build_windows_step
      -> {oragen_extract_audio_features_step, oragen_extract_image_features_step}
      -> xai_step(oragen_fusion_step) -> oragen_aggregate_windows_step -> print_json_predictions_step

Run it with shipped media:

~~~bash
chimera-ml inference \
  --input examples/oragen/samples/demo/f_25.mp4 \
  --config-path examples/oragen/configs/inference.yaml \
  --work-dir runs/oragen
~~~

The canonical parallel configuration prints the JSON envelope to stdout. To
use `--output`, provide a copy of the configuration with an explicit
`write_json_predictions_step` after `oragen_aggregate_windows_step`.

`resolve_checkpoints_step` uses the persistent `cache_dir:
~/.cache/chimera_ml/checkpoints`, so audio, image, and fusion weights can be
reused across runs independently of the temporary Studio `work_dir`. YOLO
resolves `yolo26n.pt` separately. CPU is a fallback when CUDA is unavailable. A representative final object uses `gender` (`label`, `class_index`, `probabilities`), `age` (`value`), `num_windows`, `windows` (`index`, `start_sec`, `end_sec`, gender fields, `age_pred`, `num_faces`, `num_frames`), and `debug`. No windows produces null `gender`/`age`, `num_windows` 0, `windows` [], and status `no_predictions`. Probabilities are softmax probabilities and age is a scaled sigmoid output, not calibrated uncertainty.

## XAI and troubleshooting

The shipped YAML enables `xai_step` with `ablation_policy: mask` around `oragen_fusion_step`. Gender explanations use logits; age explanations use the pre-sigmoid age score, not years. See [Studio](../inference/studio.md) for temporal overlap and explicit sample IDs.


## Prediction artifact and JSON envelope

AggregateWindowsStep writes the predictions artifact with gender, age, and
num_windows. When include_windows is true it also contains windows; when
include_debug is true it contains debug.

~~~json
{
  "gender": {
    "label": "female",
    "class_index": 0,
    "probabilities": {"female": 0.73, "male": 0.27}
  },
  "age": {"value": 34.2},
  "num_windows": 2,
  "windows": [
    {
      "index": 0,
      "start_sec": 0.0,
      "end_sec": 4.0,
      "gender_probs": {"female": 0.70, "male": 0.30},
      "gender_pred_index": 0,
      "gender_pred_label": "female",
      "age_pred": 33.8,
      "num_faces": 1,
      "num_frames": 4
    },
    {
      "index": 1,
      "start_sec": 4.0,
      "end_sec": 8.0,
      "gender_probs": {"female": 0.76, "male": 0.24},
      "gender_pred_index": 0,
      "gender_pred_label": "female",
      "age_pred": 34.6,
      "num_faces": 1,
      "num_frames": 4
    }
  ],
  "debug": {
    "speech_segments_sec": [{"start_sec": 0.0, "end_sec": 3.5}],
    "selected_face_track": null
  }
}
~~~

The fusion step creates one window record per feature item. Gender
probabilities are softmax probabilities over the configured class names;
age_pred is sigmoid(age logit) multiplied by age_scale, which is 100. The
aggregate step takes the arithmetic mean of window probabilities and age, then
selects the maximum mean gender probability. It does not report calibrated
confidence.

The built-in JSON writer wraps this artifact as
{"input": "path/to/video.mp4", "predictions": {the artifact above}}. With no
windows the predictions artifact is {"gender": null, "age": null,
"num_windows": 0, "windows": [], "status": "no_predictions"}.

## Studio

For a first ready-model run, install this package editable with `python -m pip install -e ./examples/oragen` from the clone and follow the [Studio Quick Start](../inference/studio.md#quick-start). No training corpus or training run is required for its supplied `inference.yaml`.

The isolated package is `oragen` and its entry point is `oragen = oragen.plugin:register`. Example inference keys use the `oragen_` prefix. Update older YAML names, dependencies (`after`), and nested XAI step names. The model keys are unchanged. Both plugins can be installed together; see the [Studio guide](../inference/studio.md).

The distribution name remains `chimera-ml-oragen`. Reinstall the example after updating its sources. The package rename preserves checkpoint parameter names and existing pretrained weights; no inference YAML changes are required for this rename. The training wrapper is available as `python -m oragen.train`.

The installed package includes its inference YAML and automatically adds its task to `chimera-ml studio` from any directory. Git URL installation requires Git and an available release tag. Python 3.12 is recommended for ready examples. Every Studio inference creates a new temporary `work_dir`; checkpoints in the persistent cache are reused between runs when the URL and cache path are unchanged.

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/oragen"
chimera-ml studio
```
