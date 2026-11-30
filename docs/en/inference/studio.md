# Chimera ML Studio

Studio is the optional Gradio interface for existing Chimera ML inference pipelines. It runs the selected YAML and displays its predictions and XAI artifacts alongside the source video. It does not train models or generate extra unimodal predictions.

## Install and launch

Use Python **3.12–3.14** in a virtual environment. Core-only installation does not install Gradio or Plotly:

```bash
pip install chimera-ml
pip install "chimera-ml[studio]"
```

The Studio extra adds Gradio, Plotly, and Jinja2. Core dependency constraints vary by Python version; see [installation](../getting-started/installation.md). Install **FFmpeg and ffprobe** on `PATH` for audio waveform extraction (`ffmpeg -version`, `ffprobe -version`). They are system executables, not supplied by the Python extra. For example, Debian/Ubuntu provides both through `sudo apt install ffmpeg`.

From a repository checkout, install the task plugins you intend to use:

```bash
pip install -e examples/affective_states_recognition -e examples/oragen
pip check
chimera-ml plugins list
chimera-ml registry list --type inference_steps
chimera-ml studio
```

The examples pin a matched PyTorch/torchaudio/torchvision/torchcodec stack and Transformers 4.x. Installing them can change the core environment's dependency versions. Use an environment compatible with both example manifests; core support for Python 3.12–3.14 does not guarantee that every external model dependency has wheels for every platform. The two example packages and inference keys are isolated and can coexist. Obtain their pretrained weights as described in their READMEs; inference may download checkpoints and pretrained extractors on first use.

By default, Studio searches `examples` recursively for files named `inference.yaml`. Installed wheels contain Studio assets, but do not contain example source trees, YAMLs, sample videos, or model weights. From another directory, provide explicit paths:

```bash
chimera-ml studio \
  --config-path examples/affective_states_recognition/configs/inference.yaml \
  --config-path examples/oragen/configs/inference.yaml \
  --host 127.0.0.1 --port 7860
```

`--config-path` (or `-c`) is repeatable. Other options are `--search-root`, `--host`, `--port`, and `--share`; inspect `chimera-ml studio --help` for defaults. Device is selected **in the interface**, not via a Studio CLI flag. Choose an inference YAML, select `auto`, `cpu`, or `cuda`, upload a video, and click **Run inference**.

Changing the video or configuration clears the overview, both result timelines, Current Segment, raw predictions/artifacts, diagnostics, and status. An old request may finish computing, but its results and errors are discarded after a selection change. The same process can switch between the two example configurations. Waveform data for the current video is reused across configuration changes and repeated inference; only one video's waveform is kept per session.

## Interface

![Affective States in Studio: video, overview, and unified workspace](../assets/studio/affective-states.webp)

The screenshots show the current interface with real sample videos and recorded outputs from the example models; replaying those artifacts for browser verification does not rerun the models.

| Area or control | Meaning |
| --- | --- |
| Prediction Overview | Final multimodal outputs produced by the pipeline, including classification distributions, regression values, and text. |
| Unified Timeline Workspace | Audio Waveform, Prediction Timeline, and XAI Timeline share one time axis and playhead. |
| Audio Waveform | Bounded peak envelope of the source audio; not a learned feature or explanation. |
| Prediction Timeline | Select an output/task to inspect probabilities or numeric predictions over time. |
| XAI Timeline | Select a task/output and inspect signed modality deltas in their original score units. |
| Current Segment | Values at the playhead, active/valid counts, sample IDs, baseline/intervened scores, and unavailable reasons where present. |
| Aggregated / Raw windows | Switch between means of overlapping windows and the preserved individual samples; select a raw window/XAI sample explicitly. |
| Zoom / pan / reset | Shared range across all three tracks; zooming or panning does not seek the video. Plotly legends toggle individual traces. |
| Playhead / seek | Click a track, enter a time and use Go, or move the playhead slider to seek the video. |
| Follow playback | Keep the time viewport near playback; disabling it lets you inspect another range while playback continues. |
| Technical data & full XAI artifact | Raw predictions, raw inference artifacts, the complete XAI summary, and diagnostics. |

![ORAGEN overlapping windows at 2.5 seconds](../assets/studio/oragen-overlap.webp)

![Current Segment with overlapping predictions and signed modality deltas](../assets/studio/current-segment.webp)

Light/dark themes and responsive layout change presentation only. No timeline interaction reruns inference.

## Exact temporal aggregation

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

Optional `output_metadata` maps flattened output keys (for example `"0"`, `"1"`) to `task`, `label`, `unit`, and `semantics`. This labels existing scores; it does not transform them. Without metadata, Studio displays generic names/unspecified units. Explicit `sample_id` values link XAI samples to their temporal records; array positions are never a reliable temporal join.

## Integrating your pipeline

Use the existing [custom prediction step API](custom-steps.md) and [plugin entry point](../extending/plugins.md). A step implements `run(ctx: InferenceContext) -> InferenceContext`, is registered in `INFERENCE_STEPS`, and publishes predictions with `ctx.set_artifact("predictions", value)`. Studio loads the same YAML through `build_inference_pipeline`. No Studio-specific model wrapper or mandatory new schema is required.

For an overview, publish JSON-compatible prediction values. To get a useful timeline, include real times in seconds in `predictions["windows"]` or `predictions["segments"]`, for example:

```python
ctx.set_artifact("predictions", {
    "temperature": 18.5,
    "windows": [
        {"sample_id": "window-0", "start": 0.0, "end": 2.0, "temperature": 18.0},
        {"sample_id": "window-1", "start": 1.0, "end": 3.0, "temperature": 19.0},
    ],
    "output_metadata": {
        "temperature": {
            "task": "Temperature", "label": "Temperature", "unit": "°C", "semantics": "regression"
        }
    },
})
```

`start_sec`/`end_sec` are also recognized; `time_sec`/`timestamp` represent point predictions. A nested classification output such as `{"emotion": {"probabilities": {"happy": 0.7, "sad": 0.3}}}` is recognized as a probability vector. Metadata keys address flattened output names, such as `emotion.happy`. Times must be finite, nonnegative, and ordered. Do not fabricate temporal positions for global predictions.

For XAI, the prediction step exposes `on_prediction` and calls it with the model, the actual `Batch`, and `ModelOutput` after each forward. Supply stable IDs in `Batch.meta["sample_ids"]` and matching `sample_id`/time records in predictions or artifacts. Wrap the step with `xai_step` in YAML; the existing `artifacts["xai"]` contains `ablation_policy`, `modalities`, `samples` (each with `sample_id`, `baseline`, per-modality `status`, `reason`, and `delta`), and optional `output_metadata`. See the [XAI contract](../user-guide/xai.md) for the callback signature and policies. Without XAI or timing, the corresponding charts remain unavailable while raw data can still be inspected.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Startup-events HTTP 500 or local Gradio startup fails when a proxy is set | Ensure localhost bypasses the proxy: `export NO_PROXY=localhost,127.0.0.1,::1` and `export no_proxy="$NO_PROXY"`, then restart Studio. Add these hosts to existing bypass entries if needed. |
| Empty waveform | Check `ffmpeg` and `ffprobe` on `PATH` and inspect the audio status. A video with no audio track legitimately has an empty waveform. Predictions can still be inspected. |
| Example import/registration errors | Use `pip check`, `chimera-ml plugins list`, and `chimera-ml registry list --type inference_steps`. Match the example dependencies; reinstall older editable installs after updating. |
| Old custom YAML cannot resolve `fusion_step` or `extract_features_step` | Example-owned steps now use `affective_states_recognition_` or `oragen_` prefixes. Update names, `after` references, and the nested XAI prediction step. Built-in steps and model keys are unchanged. |
| No prediction timeline | Global values alone have no time axis. Publish real window/segment boundaries; inspect Technical Data. |
| No XAI timeline | Check the `xai_step` callback contract, explicit matching sample IDs/times, and intervention statuses. XAI is optional. |
| Wrong XAI units | Verify metadata against the actual model output, not the postprocessed display prediction. |
| Long video is slow | Inference/extraction cost is model-dependent. Waveform peaks are bounded (2048), but raw windows, exact overlap intervals, XAI, and Plotly traces still consume memory and browser time. Local stress coverage uses 2000 synthetic windows over 120 seconds; this is not a guarantee for arbitrarily long recordings. |

Each inference uses its own temporary working directory; temporary outputs and model caches are not an unbounded in-memory Studio result cache, but may consume disk space. Follow the pipeline's checkpoint/cache settings and remove unneeded temporary run directories when no longer in use. Changing inputs discards stale UI results; it does not forcibly interrupt a model forward or remove its output files.
