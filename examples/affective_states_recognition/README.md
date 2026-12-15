# Affective States Recognition Example Plugin

This example requires Chimera ML 0.4.1 or later.

The inference integration uses `configs/inference.yaml` and `src/affective_states_recognition/plugin.py`. The package exposes `affective_states_recognition.plugin:register` and `affective_states_recognition.plugin:get_studio_config` through the Chimera ML plugin entry points.

The package includes five existing demonstration clips and matching JPEG frames. Open **Demo videos** in Studio after installation. To update the gallery, place the video and its matching JPEG (same stem) in `samples/demo/`. Keep the selection to five pairs.

The selection uses existing showcase clips introduced in commit `d740389`. The original filenames identify four [CMU-MOSEI](https://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) clips and one RAMAS clip. See the [MASAI project page](https://smil-spcras.github.io/MASAI/) for research context. The project owner approved packaging these existing clips with this example. The filenames retain their historical text and do not provide verified labels.

Example plugin for `chimera-ml` for multi-modal emotion and sentiment
recognition from audio, video, and text.

Targets:

- emotions: `neutral`, `happy`, `sad`, `anger`, `surprise`, `disgust`, `fear`
- sentiment: `negative`, `neutral`, `positive`
- corpora: `CMU-MOSEI`, `MELD`, `RAMAS`

Main files:

- training configs: `configs/multimodal_train.yaml`, `configs/multimodal_test.yaml`
- inference config: `configs/inference.yaml`
- code: `src/affective_states_recognition/`

## 1) Install

```bash
python -m pip install -e ./examples/affective_states_recognition
```

## 2) Verify Plugin Registration

```bash
chimera-ml plugins list
chimera-ml registry list --type inference_steps
```

## 3) Update Config Paths

Before running, update dataset paths in:

- `configs/multimodal_train.yaml`
- `configs/multimodal_test.yaml`

Check:

- `data.params.features_root`
- `data.params.corpora.*.audio_root`
- `data.params.corpora.*.video_root`
- `data.params.corpora.*.labels_file_path`
- `data.params.corpora.*.vad_path`

## 4) Validate Config

```bash
chimera-ml validate-config --config-path examples/affective_states_recognition/configs/multimodal_train.yaml
```

## 5) Run Experiments

```bash
chimera-ml train --config-path examples/affective_states_recognition/configs/multimodal_train.yaml
```

```bash
chimera-ml eval \
  --config-path examples/affective_states_recognition/configs/multimodal_test.yaml \
  --checkpoint-path path/to/checkpoint.pt
```

## 6) Inference

For the no-training Studio path, follow the [Studio Quick Start](../../docs/en/inference/studio.md#quick-start).

```bash
chimera-ml inference \
  --input video.mp4 \
  --output out.json \
  --config-path examples/affective_states_recognition/configs/inference.yaml \
  --work-dir examples/affective_states_recognition/123
```

The inference config resolves checkpoints into
`~/.cache/chimera_ml/checkpoints/` and runs:

```yaml
- name: "resolve_checkpoints_step"
  params:
    cache_dir: "~/.cache/chimera_ml/checkpoints"
    checkpoints:
      emoaffectnet: "https://huggingface.co/markitantov/lefsa/resolve/main/emoaffectnet.pt"
      lefsa: "https://huggingface.co/markitantov/lefsa/resolve/main/lefsa.pt"
```

The pipeline uses VAD and overlapping speech segments (maximum 3 s, shift 2 s, minimum 2 s). Each segment has its own emotion and sentiment predictions and XAI. The video-level LEFSA prediction uses mean audio and video features and the independently transcribed full audio track. Whisper uses eager attention on Apple MPS.

## 7) Related Publications

Markitantov M., Ryumina E., Kaya H., Karpov A. Multi-Modal Multi-Task
Affective States Recognition Based on Label Encoder Fusion //
In Proc. Interspeech 2025, pp. 3010-3014.
https://doi.org/10.21437/Interspeech.2025-2060

BibTeX:

```bibtex
@inproceedings{markitantov25_interspeech,
  title     = {{Multi-Modal Multi-Task Affective States Recognition Based on Label Encoder Fusion}},
  author    = {Maxim Markitantov and Elena Ryumina and Heysem Kaya and Alexey Karpov},
  year      = {2025},
  booktitle = {{Interspeech 2025}},
  pages     = {3010--3014},
  doi       = {10.21437/Interspeech.2025-2060},
  issn      = {2958-1796}
}
```

Markitantov M., Ryumina E., Dvoynikova A., Karpov A. Multi-lingual approach
for multi-modal emotion and sentiment recognition based on triple fusion //
Information Fusion, 2026, vol. 132, article 104207.
https://doi.org/10.1016/j.inffus.2026.104207

BibTeX:

```bibtex
@article{markitantov2026triplefusion,
  title   = {Multi-lingual approach for multi-modal emotion and sentiment recognition based on triple fusion},
  author  = {Markitantov, Maxim and Ryumina, Elena and Dvoynikova, Anastasia and Karpov, Alexey},
  journal = {Information Fusion},
  volume  = {132},
  pages   = {104207},
  year    = {2026},
  doi     = {10.1016/j.inffus.2026.104207},
  url     = {https://doi.org/10.1016/j.inffus.2026.104207}
}
```

## Package isolation

The Python package is `affective_states_recognition`. Both example plugins can be installed
in the same environment. Example-owned inference registry keys now start with
`affective_states_recognition_`; use the updated `configs/inference.yaml` or add that prefix
to the example step names and `after` references in older custom YAML files,
including the nested fusion step inside `xai_step`. Built-in steps such as
`xai_step` and model registry keys are unchanged. Reinstall an older editable
installation after updating the source tree.

The plugin entry point is `affective_states_recognition = affective_states_recognition.plugin:register`. The distribution name remains `chimera-ml-affective_states_recognition`. The shorter Python package
name does not change checkpoint parameter names or require new pretrained weights.
The training wrapper can be invoked with `python -m affective_states_recognition.train`.
When building a wheel from an existing checkout, remove the example’s generated
`build/` directory first so stale package files are not included.

The installed package includes its inference YAML and automatically adds its task to `chimera-ml studio` from any directory. Git URL installation requires Git and an available release tag. Python 3.12 is recommended for ready examples. Every Studio inference creates a new temporary `work_dir`; checkpoints in the persistent cache are reused between runs when the URL and cache path are unchanged.

```bash
python -m pip install "git+https://github.com/markitantov/chimera_ml.git@v0.4.1#subdirectory=examples/affective_states_recognition"
chimera-ml studio
```
