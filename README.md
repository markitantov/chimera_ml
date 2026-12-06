# Chimera ML

[English](https://github.com/markitantov/chimera_ml/blob/main/README.md) | [Русский](https://github.com/markitantov/chimera_ml/blob/main/README.ru.md)

**Chimera ML — Cross-modal Hierarchical Merging of Embeddings and Representations** is a configuration-driven machine learning framework for unimodal and multimodal models, training, validation, evaluation, inference, plugin-based extensions, explainable AI, and the optional Studio interface.

## Installation

Tested with Python 3.12–3.14.

```bash
pip install chimera-ml
```

```bash
pip install "chimera-ml[studio]"
chimera-ml studio
chimera-ml studio --help
```

See the [installation guide](https://chimera-ml.readthedocs.io/en/latest/getting-started/installation/) and [Studio guide](https://chimera-ml.readthedocs.io/en/latest/inference/studio/).

Ready inference tasks require separately installed example plugins (ORAGEN, Affective States Recognition, or Ambivalence Recognition). Their packaged configurations are discovered automatically by `chimera-ml studio`; see the Studio Quick Start in the documentation.

Ambivalence Recognition provides four-modality inference, XAI, and Studio support. From a local checkout, install it editable with `python -m pip install -e "./examples/ambivalence_recognition[inference]"`. After the `v0.4.0` tag is published, use `python -m pip install "chimera-ml-ambivalence-recognition[inference] @ git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/ambivalence_recognition"`; its published checkpoints are available in the [TOMAR Hugging Face repository](https://huggingface.co/markitantov/TOMAR). The implementation follows the [TOMAR paper](https://openreview.net/pdf?id=mdHET3onT2); this example documents inference and does not provide a ready-made training workflow.

## Documentation

[Getting started](https://chimera-ml.readthedocs.io/en/latest/getting-started/) · [Installation](https://chimera-ml.readthedocs.io/en/latest/getting-started/installation/) · [Architecture](https://chimera-ml.readthedocs.io/en/latest/concepts/architecture/) · [Training and validation](https://chimera-ml.readthedocs.io/en/latest/training/) · [Evaluation](https://chimera-ml.readthedocs.io/en/latest/user-guide/evaluation/)

[Inference](https://chimera-ml.readthedocs.io/en/latest/user-guide/inference/) · [Studio](https://chimera-ml.readthedocs.io/en/latest/inference/studio/) · [Explainable AI](https://chimera-ml.readthedocs.io/en/latest/user-guide/xai/) · [Models and fusion architectures](https://chimera-ml.readthedocs.io/en/latest/components/fusion/) · [Plugin development](https://chimera-ml.readthedocs.io/en/latest/extending/plugins/) · [CLI reference](https://chimera-ml.readthedocs.io/en/latest/cli/reference/) · [Hyperparameter sweeps](https://chimera-ml.readthedocs.io/en/latest/user-guide/sweeps/)

## Architecture

### Training and Validation Component Interaction

[![Training and Validation Component Interaction](https://raw.githubusercontent.com/markitantov/chimera_ml/main/docs/en/assets/architecture/training-validation.png)](https://github.com/markitantov/chimera_ml/blob/main/docs/en/assets/architecture/training-validation.pdf)

See [architecture](https://chimera-ml.readthedocs.io/en/latest/concepts/architecture/) and [training and validation](https://chimera-ml.readthedocs.io/en/latest/training/).

### Inference and XAI Component Interaction

[![Inference and XAI Component Interaction](https://raw.githubusercontent.com/markitantov/chimera_ml/main/docs/en/assets/architecture/inference-xai.png)](https://github.com/markitantov/chimera_ml/blob/main/docs/en/assets/architecture/inference-xai.pdf)

See [architecture](https://chimera-ml.readthedocs.io/en/latest/concepts/architecture/) and the [inference pipeline](https://chimera-ml.readthedocs.io/en/latest/inference/pipeline/).

## Examples

| Example | Task | Supported workflows | Documentation | Source code |
| --- | --- | --- | --- | --- |
| Affective States Recognition | Emotion and sentiment recognition | Training, evaluation, inference, XAI, Studio | [Tutorial](https://chimera-ml.readthedocs.io/en/latest/tutorials/affective-states-recognition/) | [Directory](https://github.com/markitantov/chimera_ml/tree/main/examples/affective_states_recognition/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/affective_states_recognition/README.md) |
| ORAGEN | Audio-visual gender recognition and age estimation | Training, evaluation, inference, XAI, Studio | [Tutorial](https://chimera-ml.readthedocs.io/en/latest/tutorials/oragen/) | [Directory](https://github.com/markitantov/chimera_ml/tree/main/examples/oragen/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/oragen/README.md) |
| Ambivalence Recognition | Four-modality video-level ambivalence recognition | Inference, XAI, Studio | [Tutorial](https://chimera-ml.readthedocs.io/en/latest/tutorials/ambivalence-recognition/) | [Directory](https://github.com/markitantov/chimera_ml/tree/main/examples/ambivalence_recognition/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/ambivalence_recognition/README.md) |
| VA Estimation | Valence-arousal estimation | Training, evaluation | [Tutorial](https://chimera-ml.readthedocs.io/en/latest/tutorials/va-estimation/) | [Directory](https://github.com/markitantov/chimera_ml/tree/main/examples/va_estimation/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/va_estimation/README.md) |

## License

Chimera ML is distributed under the [MIT License](https://github.com/markitantov/chimera_ml/blob/main/LICENSE).

## Citation

Related research publications.

### Journal articles

- [PULSE: Psychological characteristics unified learning via speech-based estimation](https://doi.org/10.1016/j.eswa.2026.134789)

**BibTeX:**

```bibtex
@article{abdulkadirov2027pulse,
  author = {Abdulkadirov, Timur and Ryumina, Elena and Ryumin, Dmitry and Karpov, Alexey},
  title = {{PULSE}: Psychological characteristics unified learning via speech-based estimation},
  journal = {Expert Systems with Applications},
  year = {2027},
  volume = {334},
  pages = {134789},
  issn = {0957-4174},
  publisher = {Elsevier},
  doi = {10.1016/j.eswa.2026.134789},
  url = {https://doi.org/10.1016/j.eswa.2026.134789}
}
```

- [Audio-visual occlusion-robust gender recognition and age estimation approach based on multi-task cross-modal attention](https://doi.org/10.1016/j.eswa.2025.127473)

**BibTeX:**

```bibtex
@article{markitantov2026oragen,
  author = {Markitantov, Maxim and Ryumina, Elena and Karpov, Alexey},
  title = {Audio-visual occlusion-robust gender recognition and age estimation approach based on multi-task cross-modal attention},
  journal = {Expert Systems with Applications},
  year = {2026},
  volume = {296},
  pages = {127473},
  issn = {0957-4174},
  publisher = {Elsevier},
  doi = {10.1016/j.eswa.2025.127473},
  url = {https://doi.org/10.1016/j.eswa.2025.127473}
}
```

- [Multi-lingual approach for multi-modal emotion and sentiment recognition based on triple fusion](https://doi.org/10.1016/j.inffus.2026.104207)

**BibTeX:**

```bibtex
@article{markitantov2026triple,
  author = {Markitantov, Maxim and Ryumina, Elena and Dvoynikova, Anastasia and Karpov, Alexey},
  title = {Multi-lingual approach for multi-modal emotion and sentiment recognition based on triple fusion},
  journal = {Information Fusion},
  year = {2026},
  volume = {132},
  pages = {104207},
  issn = {1566-2535},
  publisher = {Elsevier},
  doi = {10.1016/j.inffus.2026.104207},
  url = {https://doi.org/10.1016/j.inffus.2026.104207}
}
```

- [ExPAM: Explainable Personality Assessment Method Using Heterogeneous Linguistic Features and Off-the-Shelf LLMs](https://doi.org/10.3390/bdcc10080254)

**BibTeX:**

```bibtex
@article{ryumina2026expam,
  author = {Ryumina, Elena and Ryumin, Dmitry and Markitantov, Maxim and Karpov, Alexey},
  title = {{ExPAM}: Explainable Personality Assessment Method Using Heterogeneous Linguistic Features and Off-the-Shelf {LLMs}},
  journal = {Big Data and Cognitive Computing},
  year = {2026},
  volume = {10},
  number = {8},
  pages = {254},
  issn = {2504-2289},
  publisher = {MDPI},
  doi = {10.3390/bdcc10080254},
  url = {https://doi.org/10.3390/bdcc10080254}
}
```

### Conference papers

- [From Faces to Behavior Analysis: Adaptive Multimodal Fusion for Valence-Arousal Estimation in-the-Wild](https://openaccess.thecvf.com/content/CVPR2026W/ABAW/html/Ryumina_From_Faces_to_Behavior_Analysis_Adaptive_Multimodal_Fusion_for_Valence-Arousal_CVPRW_2026_paper.html)

**BibTeX:**

```bibtex
@inproceedings{ryumina2026faces,
  author = {Ryumina, Elena and Markitantov, Maxim and Axyonov, Alexandr and Ryumin, Dmitry and Dolgushin, Mikhail and Dresvyanskiy, Denis and Karpov, Alexey},
  title = {From Faces to Behavior Analysis: Adaptive Multimodal Fusion for Valence-Arousal Estimation in-the-Wild},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year = {2026},
  month = jun,
  pages = {5419--5428},
  publisher = {IEEE},
  address = {Denver, USA},
  url = {https://openaccess.thecvf.com/content/CVPR2026W/ABAW/html/Ryumina_From_Faces_to_Behavior_Analysis_Adaptive_Multimodal_Fusion_for_Valence-Arousal_CVPRW_2026_paper.html}
}
```

- [TOMAR: Text-Oriented Multimodal Ambivalence Recognition Approach](https://github.com/SMIL-SPCRAS/ECCVW-26)

**BibTeX:**

```bibtex
@inproceedings{ryumina2026tomar,
  author = {Ryumina, Elena and Markitantov, Maxim and Axyonov, Alexandr and Shchetinin, Fedor and Abdulkadirov, Timur and Ryumin, Dmitry and Karpov, Alexey},
  title = {{TOMAR}: Text-Oriented Multimodal Ambivalence Recognition Approach},
  booktitle = {European Conference on Computer Vision (ECCV) Workshops},
  year = {2026},
  month = sep,
  address = {Malm{\"o}, Sweden},
  url = {https://github.com/SMIL-SPCRAS/ECCVW-26}
}
```

- [Zero-Shot Multimodal Compound Expression Recognition Approach using Off-the-Shelf Large Visual-Language Models](https://doi.org/10.1109/ICCVW69036.2025.00013)

**BibTeX:**

```bibtex
@inproceedings{ryumina2025zeroshot,
  author = {Ryumina, Elena and Markitantov, Maxim and Axyonov, Alexandr and Ryumin, Dmitry and Dolgushin, Mikhail and Karpov, Alexey},
  title = {Zero-Shot Multimodal Compound Expression Recognition Approach using Off-the-Shelf Large Visual-Language Models},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops},
  year = {2025},
  month = oct,
  pages = {71--79},
  publisher = {IEEE},
  address = {Honolulu, USA},
  doi = {10.1109/ICCVW69036.2025.00013},
  url = {https://doi.org/10.1109/ICCVW69036.2025.00013}
}
```
