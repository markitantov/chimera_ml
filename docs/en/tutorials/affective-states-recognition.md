# Affective states recognition

This example requires Chimera ML 0.4.1 or later.

## Task and project

This plugin predicts seven emotions and three sentiments from audio, video, and
text. The model registry key is lefsa_model. Its prediction tensor contains
emotion logits followed by sentiment logits. The inference step applies softmax
separately and emits the predictions artifact described below.

## Install and prepare data

~~~bash
python -m pip install chimera-ml
python -m pip install -e ./examples/affective_states_recognition
chimera-ml plugins list
chimera-ml registry list --type datamodules
chimera-ml registry list --type inference_steps
chimera-ml validate-config --config-path examples/affective_states_recognition/configs/multimodal_train.yaml
~~~

Training requires prepared CMU-MOSEI, MELD, or RAMAS media, label CSV files,
VAD pickles, transcript/ASR columns, and cached feature files. The paths in
the shipped YAML are placeholders. Set features_root, corpus roots, label
paths, VAD paths, and compatible cached features before training.

The configured feature mapping is a: wav2vec2, v: emoaffectnet, and t: jinaai.
Windows are at most 3 seconds, shift by 2 seconds, and require at least
2 seconds. Video features use 10 fps and text uses max length 48. The project
does not download or preprocess these datasets.

~~~bash
chimera-ml train --config-path examples/affective_states_recognition/configs/multimodal_train.yaml
chimera-ml eval --config-path examples/affective_states_recognition/configs/multimodal_test.yaml   --checkpoint-path "logs/your_experiment/your_run/checkpoints/last.pt"
~~~

## Inference DAG

The shipped inference.yaml is a parallel DAG. These are its actual
dependencies:

~~~text
affective_states_recognition_extract_audio_step
        |
        v
affective_states_recognition_vad_step
        |
        v
affective_states_recognition_build_segments_step
        |
        v
affective_states_recognition_transcribe_segments_step    resolve_checkpoints_step
        |                            |
        +------------+---------------+
                     |
                     v
             affective_states_recognition_face_detection_step
                     |
                     v
             affective_states_recognition_extract_features_step
                     |
                     v
                 xai_step (affective_states_recognition_fusion_step)
                     |
                     v
         write_json_predictions_step
                     |
                     v
         print_json_predictions_step
~~~

Audio extraction and checkpoint resolution are independent root steps. In the
configuration, face detection explicitly waits for both
resolve_checkpoints_step and affective_states_recognition_transcribe_segments_step. Subsequent steps follow
their declared dependencies: feature extraction waits for face detection; fusion
waits for feature extraction; the writer waits for fusion; printing waits for the
writer. The implemented stages are audio
decoding, Silero VAD, fixed segment construction, Whisper transcription, YOLO
face detection, audio/video/text feature extraction, checkpoint-backed fusion,
and JSON output.

The build-segments step takes `seg_max_length: 3`, `seg_shift: 2`,
and `seg_min_length: 2` in seconds. It slices the audio into overlapping
segments and uses VAD intersections to mark speech. A clip of up to three
seconds forms one segment. On longer clips, a final partial segment is
included if it meets the minimum duration. Put the three segmentation settings
under the build-segments step when migrating a custom YAML. Remove
`use_vad_boundaries`, `max_segment_length`, `max_pause_length`,
`min_segment_length`, and the feature step's `win_*` settings.

Whisper supplies text for each segment. The video transcript comes from
the whole waveform, so overlapping segment texts are never concatenated
into it. Feature extraction produces one audio, video, and text input per
segment using the trained LEFSA input sizes, with 10 fps video and up to
48 text tokens.

Face detection passes cropped faces with timestamps and sampled-frame indices
to feature extraction. Full-size frames are processed one at a time.
After feature extraction succeeds, the step clears the intermediate `faces`
artifact. The detection summary (`selected_face_track`) and sampling rate
(`fps`) remain available. Fusion and XAI use the prepared features, which
include segment timings and the `has_faces` flag.

~~~bash
chimera-ml inference   --input examples/affective_states_recognition/samples/demo/07_neutral_neutral_cmumosei.mp4   --output prediction.json   --config-path examples/affective_states_recognition/configs/inference.yaml   --work-dir runs/affective
~~~

The configured pipeline resolves emoaffectnet and lefsa into
`~/.cache/chimera_ml/checkpoints/`. Whisper and YOLO
also need their external weights. CPU is supported but can be slow.

## Prediction artifact

Fusion writes this artifact to InferenceContext.predictions:

~~~json
{
  "emotion": {
    "label": "happy",
    "class_index": 1,
    "probabilities": {"neutral": 0.10, "happy": 0.60, "sad": 0.04, "anger": 0.03, "surprise": 0.09, "disgust": 0.06, "fear": 0.08}
  },
  "sentiment": {
    "label": "positive",
    "class_index": 2,
    "probabilities": {"negative": 0.08, "neutral": 0.17, "positive": 0.75}
  },
  "text": "example transcript",
  "segments": [
    {
      "index": 0,
      "sample_id": "0",
      "start_sec": 0.0,
      "end_sec": 3.0,
      "duration_sec": 3.0,
      "speech_duration_sec": 2.4,
      "weight": 3.0,
      "text": "example transcript",
      "has_text": true,
      "has_speech": true,
      "has_faces": true,
      "num_windows": 1,
      "emotion": {"label": "happy", "class_index": 1, "probabilities": {"neutral": 0.10, "happy": 0.60, "sad": 0.04, "anger": 0.03, "surprise": 0.09, "disgust": 0.06, "fear": 0.08}},
      "sentiment": {"label": "positive", "class_index": 2, "probabilities": {"negative": 0.08, "neutral": 0.17, "positive": 0.75}}
    }
  ]
}
~~~

Each segment contains its identifier, time bounds, duration, speech duration,
transcription, modality flags, and emotion and sentiment probabilities. The
legacy `weight` field reports the segment duration, and `num_windows` is one
per segment. For the video-level prediction, fusion averages the audio and
video feature tensors across segments separately and uses text features from
the complete transcript. One additional LEFSA forward produces video-level
emotion and sentiment logits. Each task applies softmax and selects the
class with the highest probability. The additional forward contributes
only to the video-level result. Segment predictions and XAI remain linked
by `sample_id`.

The JSON writer adds an outer envelope:

~~~json
{"input": "path/to/input.mp4", "predictions": {"emotion": null, "sentiment": null, "text": "", "segments": [], "status": "no_predictions"}}
~~~

With no features, the predictions artifact is exactly:

~~~json
{"emotion": null, "sentiment": null, "text": "", "segments": [], "status": "no_predictions"}
~~~

Thus num_windows belongs to each segment, not to the top-level predictions
object. Training outputs and inference output are separate workflows.

## XAI and limitations

The FusionStep exposes `on_prediction`, and the inference configuration wraps
it with the existing `xai_step` using mask interventions for audio/video/text
features. The `xai` artifact contains baseline scores and signed modality
deltas for each segment, linked by `sample_id`; this is sensitivity analysis, not causal importance. See the generic
XAI guide for the artifact contract. External data, model weights, media
decoding, network access, and writable cache space remain prerequisites.

## Studio

For a first ready-model run, install this package editable with `python -m pip install -e ./examples/affective_states_recognition` from the clone and follow the [Studio Quick Start](../inference/studio.md#quick-start). No training corpus or training run is required for its supplied `inference.yaml`.

The isolated package is `affective_states_recognition` and its entry point is `affective_states_recognition = affective_states_recognition.plugin:register`. Example inference keys use the `affective_states_recognition_` prefix. Update older YAML names, dependencies (`after`), and nested XAI step names. The model keys are unchanged. Both plugins can be installed together; see the [Studio guide](../inference/studio.md).

The distribution name remains `chimera-ml-affective_states_recognition`. Reinstall the example after updating its sources. The package rename preserves checkpoint parameter names and existing pretrained weights; no inference YAML changes are required for this rename. The training wrapper is available as `python -m affective_states_recognition.train`.

The installed package includes its inference YAML and automatically adds its task to `chimera-ml studio` from any directory. Git URL installation requires Git and an available release tag. Python 3.12 is recommended for ready examples. Every Studio inference creates a new temporary `work_dir`; checkpoints in the persistent cache are reused between runs when the URL and cache path are unchanged.

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/affective_states_recognition"
chimera-ml studio
```
