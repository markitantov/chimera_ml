# Ambivalence Recognition

Ambivalence Recognition is the four-modality TOMAR inference example. It runs
video-level audio, face, scene and transcript feature extraction, multimodal
fusion and XAI through Chimera ML's inference DAG. It is an inference example;
this package does not provide a ready-made TOMAR training workflow.

Install the core Studio extra and the example inference extra:

```bash
python -m pip install "chimera-ml[studio]"
python -m pip install "./examples/ambivalence_recognition[inference]"
```

After the `v0.4.0` tag is published, the plugin can be installed from GitHub:

```bash
python -m pip install "chimera-ml-ambivalence-recognition[inference] @ git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/ambivalence_recognition"
```

The canonical configuration uses the published [TOMAR checkpoints on Hugging
Face](https://huggingface.co/markitantov/TOMAR) and a persistent checkpoint
cache at `~/.cache/chimera_ml/checkpoints/`. Install FFmpeg and ffprobe before
running a video. The package's [README](https://github.com/markitantov/chimera_ml/blob/main/examples/ambivalence_recognition/README.md)
documents preprocessing, the pinned revisions and offline local-path usage.

Run the pipeline directly or discover it in Studio:

```bash
chimera-ml inference --input /path/to/video.mp4 \
  --config-path examples/ambivalence_recognition/configs/inference.yaml
chimera-ml studio
```

The result is a video-level Absence/Presence prediction with modality
availability, transcript and signed XAI deltas for the four modalities.
