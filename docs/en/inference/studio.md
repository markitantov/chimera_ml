# Chimera ML Studio

Studio is the optional Gradio interface for running installed Chimera ML inference pipelines and viewing predictions and XAI alongside the source video.

## Demo videos

If the selected task provides samples, open **Demo videos** below the player and choose a file. Studio loads it into the source player and prepares its waveform. Select **Run inference** to analyze it. The gallery is hidden for tasks without samples. Upload and webcam remain available.

The ORAGEN and Affective States Recognition packages each include five demo clips with frame previews. Install either example to use its gallery. Ambivalence Recognition can display licensed local video and preview pairs in `examples/ambivalence_recognition/samples/demo/` when running from an editable checkout. The BAH clips and previews are excluded from Git, wheels and source distributions. Redistribution requires approval from the dataset licensor.

Only ORAGEN and Affective States Recognition package MP4, MOV and JPG files from `samples/demo/`. To replace one of their bundled clips, add a video and JPEG with the same filename stem, then rebuild and reinstall that package. The plugins discover videos in filename order and locate previews via `importlib.resources` after installation. Ambivalence Recognition uses local demo files only and excludes them from its distributions. Gallery cards show still previews, and Studio loads the selected video.

## Quick Start

This path is for a new user who wants to run the supplied models in Studio. The core library supports Python **3.12–3.14**; use **Python 3.12** for the ready-to-run examples, whose external model dependencies are tested with it.

1. Create a Python 3.12 environment (Linux/macOS):

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   Windows PowerShell:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install Studio and any of the three ready inference plugins:

   ```bash
   python -m pip install "chimera-ml[studio]"
   python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/oragen"
   python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/affective_states_recognition"
   python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/ambivalence_recognition"
   ```

   Git URL installation requires Git and an available `v0.4.1` release tag. Alternatively, from a local clone, run `python -m pip install -e ./examples/oragen`, `python -m pip install -e ./examples/affective_states_recognition`, and/or `python -m pip install -e "./examples/ambivalence_recognition"`. Editable installation keeps the example plugin synchronized with the checkout. The core wheel contains Studio; each example package supplies its own Python plugin and inference YAML, without model weights.

3. Install system **FFmpeg** (including **ffprobe**) and put both executables on `PATH`. On Debian/Ubuntu use `sudo apt install ffmpeg`. Confirm with `ffmpeg -version` and `ffprobe -version`.

4. Start from any directory:

   ```bash
   python -m pip check
   chimera-ml studio
   ```

   Installed tasks appear automatically under readable names. Choose a task, upload a video, choose a device and select **Run inference**. Discovery does not construct models or download weights. Inference obtains required pretrained checkpoints; training data and a training run are not needed. When no task plugins are installed, Studio shows **No inference tasks installed** and disables **Run inference**. Diagnostics explain unavailable configurations or registry keys.

### Custom configurations and development

To add a custom Studio task, [register a `StudioConfig` entry point](../extending/plugins.md) and install its package. Use `chimera-ml inference --config-path PATH` for a standalone YAML file.

## Ready-to-run example models

| Example | Install and configuration | First-run weights and input | Studio result |
| --- | --- | --- | --- |
| Affective States Recognition | `python -m pip install -e ./examples/affective_states_recognition`; `examples/affective_states_recognition/configs/inference.yaml` | Downloads `emoaffectnet.pt` and `lefsa.pt` from Hugging Face into `~/.cache/chimera_ml/checkpoints/`; Whisper and Ultralytics YOLO may also download their pretrained files. Provide a readable video; speech and visible faces produce the most useful segments. | Emotion and sentiment labels/probabilities by segment, transcript and modality availability; XAI signed deltas for audio, video, and text logits. |
| ORAGEN | `python -m pip install -e ./examples/oragen`; `examples/oragen/configs/inference.yaml` | Downloads `audio_model.pt`, `image_model.pt`, and `multimodal_model.pt` from Hugging Face into `~/.cache/chimera_ml/checkpoints/`; Ultralytics YOLO may download `yolo26n.pt`. Provide a readable audio-video file with speech and detectable faces. | Gender probabilities, age prediction, windows and face counts; XAI signed deltas for audio/image gender logits and the pre-sigmoid age score. |
| Ambivalence Recognition | `python -m pip install -e './examples/ambivalence_recognition'`; `examples/ambivalence_recognition/configs/inference.yaml` | Downloads the published TOMAR checkpoints from [Hugging Face](https://huggingface.co/markitantov/TOMAR) into `~/.cache/chimera_ml/checkpoints/`. Provide a readable video; the pipeline uses audio, face, scene and transcript features. | Segment-level Absence/Presence probabilities and signed XAI deltas for all four modalities. The video summary averages segment probabilities and shows the full-track transcript. |
| VA Estimation | `python -m pip install -e ./examples/va_estimation` | No supplied `inference.yaml` or ready pretrained Studio flow. It needs its task data and compatible checkpoints for training/evaluation. | Not available in Studio. |

Studio creates a new temporary `work_dir` for every inference. The canonical
example configurations use the persistent `~/.cache/chimera_ml/checkpoints/`
directory, so resolver downloads can be reused between runs while intermediate
artifacts remain isolated. The temporary directory is removed after successful
or failed Studio execution; the input video, user output files, and absolute
checkpoint cache are not removed. A custom relative `cache_dir` is resolved
inside that run's `work_dir`. Concurrent downloads may make multiple requests,
but each uses a unique temporary file and atomically publishes a complete
checkpoint. `force_download: true` explicitly replaces a cached file; unchanged
URLs are not checked for remote content changes. External model libraries may
maintain separate model caches. No training corpora are downloaded for
inference.

## Interface

Affective and Ambivalence load Whisper with eager attention on Apple MPS to avoid NaN logits observed with SDPA. CPU and CUDA retain their default attention selection.

The compact header contains configuration, device, Run inference, status, and theme/language controls. EN is the default; RU changes interface labels without translating model outputs or transcription. The header shows why inference is unavailable or failed. Open **Details** for the full error or discovery diagnostics. **Run inference** becomes available after a task is selected and the video file is ready.

When Gradio detects that the run's connection has closed, for example after a reload or tab closure, Studio requests cancellation. Active steps finish before another run can start. The new page starts with an empty workspace.

The bundled examples opt in to model reuse with `pipeline.reuse_pipeline: true`.
Studio loads models on the first run and retains one pipeline per app, across
browser sessions. Changing the configuration or device releases the previous
pipeline before loading another. Each run has its own video, temporary directory,
artifacts, and cancellation signal. Failed or cancelled pipeline runs release
their retained models. Each third-party configuration must opt in explicitly.

**View analysis** and **Back to overview** animate the transition between the two screens. The header and video navigation stay available. Playback and analysis selections are preserved.

In Overview, choose **Upload** for a file or **Webcam** to record. Grant the browser access to the camera and microphone, start recording, then stop to prepare the resulting file and waveform. Choose **Auto**, **CPU**, **CUDA**, or **MPS** before running. Auto uses the first available backend in CUDA, MPS, CPU order. Before the first successful result, Overview centers the video. Analysis becomes available when the current selection has results. Click the footer thumbnail to enlarge the current frame while continuing to use the playback controls. Close the preview with Escape, its close button, the thumbnail, or a click outside the image in the workspace.

| Area or control | Meaning |
| --- | --- |
| Overview | Original video and all final classification distributions, regression values and text. Use View analysis to move to the workspace. |
| Timeline | Prediction and XAI plots share a viewport and playhead. Legends beside their titles toggle curves. |
| Segments | Scrollable list of actual intervals with one-based display numbers. Details show predictions, signed XAI deltas, baseline/ablated scores, units, statuses and unavailable reasons. |
| Segments, Task, XAI output / class | Task selects what both timelines and Segments show. XAI output / class selects the explanation for that task. Tasks without predictions remain available as XAI only. Segments appears when the selected task has timed observations. When the timelines show multiple segments, Raw shows the original observations and Aggregated shows overlap intervals and valid/active counts. |
| Navigation footer | Current-frame thumbnail from the existing video, full-duration audio envelope, Play/Pause, Zoom/Pan, Follow and Reset zoom. |
| Waveform | Click or drag to seek. It remains a full-duration overview during zoom and works without an audio track. |
| Visible range | Move the zoomed plot viewport without seeking. The adjacent label shows boundaries and zoom factor. |
| Follow | Keep the plot viewport near playback; disable to inspect another range. |

Select a segment to seek its start. An overlapping raw window remains selected while playback is within it. Display numbering does not change sample IDs. The two tabs, language and theme preserve selection, outputs, playback position and zoom; no navigation action reruns inference.

Studio transfers only prediction cards, temporal predictions and XAI, displayed transcription, and a compact audio envelope. Internal pipeline artifacts, feature tensors and raw audio are not serialized or retained in Studio results or session state. XAI deltas retain their signed score units; missing interventions are not shown as zero contributions.

During inference, the header shows an active DAG step and rotates labels when multiple steps run in parallel. The progress bar counts successfully merged nodes and can reach 100% while Studio prepares the display. Switch languages to relabel the active step. If you change the input during a run, Studio discards its stale result and waits for the previous run to finish. Refreshing the page starts a fresh Studio session.

## Exact temporal aggregation

Aggregated is the default view. Valid adjacent intervals join as steps at their shared time boundary. Gaps remain breaks, and isolated observations remain points. Raw shows the original intervals with endpoint markers, including overlaps.

Studio builds boundaries from the actual starts and ends of prediction and XAI windows. Between adjacent boundaries, it takes the **unweighted arithmetic mean of the valid active windows** within a compatible task/output group. Intervals are half-open `[start, end)`; the final interval includes its right boundary. Zero-duration observations remain points and are not stretched into intervals. No arbitrary time grid or interpolation is introduced.

- Classification vectors are averaged componentwise in probability space. Studio does not apply softmax to arbitrary scores or reinterpret logits as probabilities.
- Regression outputs are averaged in their declared units. Different outputs, units, and semantics are kept separate.
- XAI averages **signed deltas** separately by output, modality, intervention policy, units, and score semantics. Positive and negative effects can cancel; values are not absolute importance scores.
- An observation contributes only when its status is `evaluated` and its complete vector is finite. Missing/null/nonfinite values and unsupported/already-missing interventions are excluded, not replaced with zero. No valid observations means an unavailable value/gap.
- `active_count` counts active observations, while `valid_count` counts contributing observations for that group. The UI exposes counts and reasons. Explicit identical sample records are deduplicated; conflicting values for the same identity raise an error.
- Raw windows, raw XAI samples, and original predictions remain available. Switching views does not mutate them.

**Temporal aggregation is presentation only: it changes neither inference nor the pipeline's global predictions.** The overview may use the example's own global aggregation rule, so it need not equal the time-averaged chart.

## Reading XAI correctly

The existing [`XAIStep`](../user-guide/xai.md) wraps a callback-capable prediction step. Its `baseline` is the selected score on the original batch. For each modality, `delta = baseline − intervened_score`. A positive delta means the score decreased under the intervention; a negative delta means it increased.

`ablation_policy: remove` removes the input and relevant masks. `mask` retains feature tensors and clears the relevant validity masks. How that intervention affects the output depends on the model's mask handling. **Feature masking is a sensitivity experiment, not evidence of causal removal of a real-world modality.** The algorithm is unchanged by Studio.

| Status | Interpretation |
| --- | --- |
| `evaluated` | The intervention was evaluated; a signed delta is available at valid output positions. |
| `unsupported` | The model rejected this intervention; inspect `reason`, and do not interpret the missing delta as zero. |
| `already_missing` | The modality was already unavailable for this sample; no additional contribution is asserted. |

By default XAI compares `ModelOutput.preds`, which may contain **logits**, **probabilities**, or **regression scores** depending on the model. Logit deltas are not probability changes. ORAGEN's age XAI is a pre-sigmoid score delta, not years, even though its displayed age prediction is in years. Affective States XAI uses emotion/sentiment logits while its prediction charts display probabilities.

Optional `output_metadata` maps flattened output keys (for example `"0"`, `"1"`) to `task`, `label`, `unit`, and `semantics`. Use `class_id` for indexed classification scores to link them to the task’s semantic class ID. This labels existing scores; it does not transform them. Without metadata, Studio displays generic names/unspecified units. Explicit `sample_id` values link XAI samples to their temporal records; array positions are never a reliable temporal join.

## Integrating your pipeline

Use the existing [custom prediction step API](custom-steps.md) and [plugin entry point](../extending/plugins.md). A step implements `run(ctx: InferenceContext) -> InferenceContext`, is registered in `INFERENCE_STEPS`, and publishes predictions with `ctx.set_artifact("predictions", value)`. Studio loads the same YAML through `build_inference_pipeline`. No Studio-specific model wrapper or mandatory new schema is required.

For an overview, publish JSON-compatible prediction values. To get a useful timeline, include real times in seconds in `predictions["windows"]` or `predictions["segments"]`, for example:

```python
ctx.set_artifact(
    "predictions",
    {
        "temperature": 18.5,
        "windows": [
            {"sample_id": "window-0", "start": 0.0, "end": 2.0, "temperature": 18.0},
            {"sample_id": "window-1", "start": 1.0, "end": 3.0, "temperature": 19.0},
        ],
        "output_metadata": {
            "temperature": {"task": "Temperature", "label": "Temperature", "unit": "°C", "semantics": "regression"}
        },
    },
)
```

`start_sec`/`end_sec` are also recognized; `time_sec`/`timestamp` represent point predictions. A nested classification output such as `{"emotion": {"probabilities": {"happy": 0.7, "sad": 0.3}}}` is recognized as a probability vector. Metadata keys address flattened output names, such as `emotion.happy`. Times must be finite, nonnegative, and ordered. Do not fabricate temporal positions for global predictions.

For XAI, the prediction step exposes `on_prediction` and calls it with the model, the actual `Batch`, and `ModelOutput` after each forward. Supply stable IDs in `Batch.meta["sample_ids"]` and matching `sample_id`/time records in predictions or artifacts. Wrap the step with `xai_step` in YAML; the existing `artifacts["xai"]` contains `ablation_policy`, `modalities`, `samples` (each with `sample_id`, `baseline`, per-modality `status`, `reason`, and `delta`), and optional `output_metadata`. See the [XAI contract](../user-guide/xai.md) for the callback signature and policies. XAI samples without temporal boundaries appear once below the prediction cards; they are not assigned artificial intervals. Temporally linked XAI is shown only in the workspace. Artifact-only temporal links use `windows`, `segments`, `fusion_predictions`, `temporal_predictions`, or `timeline`; unrelated artifacts are not traversed.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Startup-events HTTP 500 or local Gradio startup fails when a proxy is set | Ensure localhost bypasses the proxy: `export NO_PROXY=localhost,127.0.0.1,::1` and `export no_proxy="$NO_PROXY"`, then restart Studio. Add these hosts to existing bypass entries if needed. |
| Empty waveform | Check `ffmpeg` and `ffprobe` on `PATH` and inspect the audio status. A video with no audio track legitimately has an empty waveform. Predictions can still be inspected. |
| Example import/registration errors | Use `pip check`, `chimera-ml plugins list`, and `chimera-ml registry list --type inference_steps`. Match the example dependencies; reinstall older editable installs after updating. |
| Old custom YAML cannot resolve `fusion_step` or `extract_features_step` | Example-owned steps now use `affective_states_recognition_` or `oragen_` prefixes. Update names, `after` references, and the nested XAI prediction step. Built-in steps and model keys are unchanged. |
| No prediction timeline | Global values alone have no time axis. Publish real window/segment boundaries. |
| No XAI timeline | Check the `xai_step` callback contract, explicit matching sample IDs/times, and intervention statuses. XAI is optional. |
| Wrong XAI units | Verify metadata against the actual model output, not the postprocessed display prediction. |
| Long video is slow | Inference/extraction cost is model-dependent. Waveform peaks are bounded (2048), but raw windows, exact overlap intervals, XAI, and Plotly traces still consume memory and browser time. Local stress coverage uses 2000 synthetic windows over 120 seconds; this is not a guarantee for arbitrarily long recordings. |

Each inference uses its own temporary working directory; Studio removes it when
the run finishes, including failed runs. Persistent checkpoint and external
model caches remain on disk. Changing inputs discards stale UI results; it does
not forcibly interrupt a model forward or remove its output files.

The XAI axis **Influence** shows the original signed ablation delta, baseline minus ablated. Hover over the chart or open Segments for the actual score units. Classification probabilities are percentages. Plugin-supplied class translations apply within each task.
