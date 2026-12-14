# Ambivalence Recognition

Ambivalence Recognition is the four-modality TOMAR inference example. It runs
segment-level audio, face, scene and transcript feature extraction, multimodal
fusion and XAI through Chimera ML's inference DAG. It is an inference example;
this package does not provide a ready-made TOMAR training workflow.

Install the core Studio extra and the example package.

```bash
python -m pip install "chimera-ml[studio]"
python -m pip install -e "./examples/ambivalence_recognition"
```

After the `v0.4.0` tag is published, the plugin can be installed from GitHub:

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/ambivalence_recognition"
```

The canonical configuration uses the published [TOMAR checkpoints on Hugging
Face](https://huggingface.co/markitantov/TOMAR) and a persistent checkpoint
cache at `~/.cache/chimera_ml/checkpoints/`. Install FFmpeg and ffprobe before
running a video. The package's [README](https://github.com/markitantov/chimera_ml/blob/main/examples/ambivalence_recognition/README.md)
documents preprocessing, the pinned revisions and offline local-path usage.

The canonical pipeline uses Whisper large-v3-turbo at pinned revision
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9`; the original large-v3 remains
available by overriding its model name and matching revision. Face extraction
uses `frame_limit: 500` per segment. Set it to `null` to process every decoded face frame.

Run the pipeline directly or discover it in Studio:

```bash
chimera-ml inference --input /path/to/video.mp4 \
  --config-path examples/ambivalence_recognition/configs/inference.yaml
chimera-ml studio
```

The `ambivalence_recognition_build_segments_step` uses video duration,
including for videos without audio. Its default parameters are
`seg_max_length: 4`, `seg_shift: 2` and `seg_min_length: 1` in seconds.
The build step is required. Each segment has a shared `sample_id` and time
bounds for all four modalities.
Face and Scene share one video decoding pass. Scene samples 16 frames per
segment, repeating indices when needed. The visual step retains only the scene
frames and prepared face tensors for active windows, using the same stream
for one or several segments.

Each segment gets a TOMAR prediction and its own signed XAI deltas.
`predictions.segments` supplies the Raw timeline in Studio. Aggregated mode
combines overlaps on that timeline. The video summary reports the arithmetic
mean of all segment probabilities and assigns the class with the highest mean.
The video transcript comes from the full audio track. Audio features and
segment transcripts use the bounded audio slice even for a single segment.
Whisper reuses the full transcript when that slice covers the complete
waveform. RoBERTa uses the transcript for the segment.
