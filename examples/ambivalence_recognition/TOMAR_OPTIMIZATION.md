# TOMAR inference optimization report

## Scope and reproducibility

This report records the pre-acceptance comparison for the TOMAR inference
example. The code path, checkpoints, cache, device, dtype, seed (`42`), audio
preprocessing, 30-second Whisper chunks, `transcribe` task, RoBERTa text
encoder, and fusion checkpoint were held constant. The runs used the warm
local checkpoint cache and the four available videos `361.mp4`, `f_25.mp4`,
`f_26.mp4`, and `m_21.mp4`.

The new default is `openai/whisper-large-v3-turbo` at revision
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9`. The original large-v3 model remains
available by explicitly setting its model and matching revision. Known model /
revision mismatches are rejected at configuration construction time.

## CUDA frame-limit comparison

The long clip `361.mp4` is 153.55 seconds, 4,602 source frames at 29.97 FPS,
and is the useful case for measuring face sampling. Values in the stage table
are the measured profile total and stage durations; the external process wall
clock was recorded separately. RTF is profile total divided by video duration.

| configuration | face frames selected / detected | Whisper (s) | Face (s) | Scene (s) | Audio (s) | Text (s) | Fusion/XAI (s) | total (s) | RTF | prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Turbo, `None` | 4,602 / 4,561 | 4.94 | 25.89 | 1.62 | 1.80 | 0.18 | 0.02 | 27.54 | 0.179 | Presence (0.5301) |
| Turbo, `1000` | 1,000 / 992 | 4.89 | 8.31 | 1.60 | 1.80 | 0.21 | 0.01 | 9.95 | 0.065 | Presence (0.5303) |
| Turbo, `500` | 500 / 497 | 4.91 | 5.61 | 1.57 | 1.78 | 0.18 | 0.01 | 7.22 | 0.047 | Presence (0.5303) |
| Turbo, `256` | 256 / 254 | 5.37 | 3.43 | 1.60 | 1.84 | 0.16 | 0.01 | 5.87 | 0.038 | Presence (0.5350) |
| Turbo, `128` | 128 / 126 | 5.26 | 2.43 | 1.84 | 1.89 | 0.16 | 0.02 | 5.76 | 0.038 | Presence (0.5356) |
| Original large-v3, `None` | 4,602 / 4,561 | 11.59 | 27.49 | 1.59 | 1.92 | 0.18 | 0.01 | 29.11 | 0.190 | Absence (0.5556) |

Audio extraction was approximately 0.31 seconds in these runs and is omitted
from the compact table. Stages run in parallel are not added as if they were
serial wall time. CUDA synchronization was performed around measured stages.
The Turbo `500` run was repeated with the same warm cache; the prediction was
stable and the direct profile reported 3,640 MiB peak RAM and 2,728 MiB peak
allocated VRAM.

Relative to unlimited Turbo sampling, `frame_limit: 500` reduced the measured
profile total by about 74% while changing Presence probability by less than
0.0003 on `361.mp4`. The smaller limits were faster but moved the probability
by about 0.0049 (`256`) and 0.0055 (`128`). The canonical configuration
therefore uses the conservative `500` value.

## CPU/CUDA cross-device checks

The three shorter videos were run for every Turbo frame variant on both CPU
and CUDA. Their source lengths are below 128 frames in the available clips,
so limits `None`, `1000`, `500`, and `256` selected all source frames; only
the `128` variant changed the selected count where applicable.

| video | device | `None` | `1000` | `500` | `256` | `128` |
| --- | --- | --- | --- | --- | --- | --- |
| `f_25.mp4` | CPU | Presence 0.6757 | Presence 0.6757 | Presence 0.6757 | Presence 0.6757 | Presence 0.6756 |
| `f_25.mp4` | CUDA | Presence 0.6756 | Presence 0.6756 | Presence 0.6756 | Presence 0.6756 | Presence 0.6756 |
| `f_26.mp4` | CPU | Presence 0.5288 | Presence 0.5288 | Presence 0.5288 | Presence 0.5288 | Presence 0.5293 |
| `f_26.mp4` | CUDA | Presence 0.5288 | Presence 0.5288 | Presence 0.5288 | Presence 0.5288 | Presence 0.5293 |
| `m_21.mp4` | CPU | Presence 0.5039 | Presence 0.5039 | Presence 0.5039 | Presence 0.5039 | Presence 0.5039 |
| `m_21.mp4` | CUDA | Presence 0.5038 | Presence 0.5038 | Presence 0.5038 | Presence 0.5038 | Presence 0.5038 |

Representative external CUDA wall time for `f_25.mp4` was 4.42–4.53 s
(RTF approximately 0.75–0.76); CPU wall time was 52.7–54.2 s (RTF
approximately 8.9–9.1). For `f_26.mp4`, CUDA was 4.38–4.48 s and CPU
52.9–54.2 s. For `m_21.mp4`, CUDA was 4.27–4.34 s and CPU 52.7–53.0 s.

## Sampling and output diagnostics

The pipeline now distinguishes the following quantities in the
`ambivalence_recognition_face_sampling` artifact:

- `total_video_frames` and `source_fps`: all decoded source frames;
- `selected_face_frames`: frames passed to face processing after deterministic
  stratified sampling with seed 42;
- `frames_with_detected_faces`: selected frames where a face was detected;
- `face_embeddings`: embeddings emitted by the face extractor;
- `final_face_sequence_length`: sequence length after checkpoint-specific
  `frames_per_video` restriction.

Scene sampling remains 16 independent frames. Audio and text use the full
track. A representative Turbo `500` profile produced face temporal shape
`[1, 497, 128]`, scene `[1, 8, 128]`, audio `[1, 3839, 256]`, and text
`[1, 124, 768]`; all four modalities were available and fusion logits had
shape `[1, 2]`. Fusion/XAI signed logit deltas for that run were:

| intervention | Absence delta | Presence delta |
| --- | ---: | ---: |
| face | -0.0109 | 0.1417 |
| scene | -0.0817 | -0.0779 |
| audio | 0.2319 | 0.0852 |
| text | -0.4569 | -0.1555 |

These are signed model-logit changes, not feature importance or accuracy.
There are no labels for these clips, so this report makes no accuracy, F1, or
quality claim. In particular, the CUDA comparison shows that changing the
Whisper checkpoint can change the predicted class: large-v3 predicted
`Absence` on `361.mp4`, while Turbo predicted `Presence`. The Turbo switch is
therefore a declared runtime configuration change, not a claim of numerical
equivalence to the original research pipeline.

The `null` frame limit remains supported and preserves unlimited face-frame
sampling for reproducibility and research comparisons.
