# Chimera ML

[English](https://github.com/markitantov/chimera_ml/blob/main/README.md) | [Русский](https://github.com/markitantov/chimera_ml/blob/main/README.ru.md)

**Chimera ML — Cross-modal Hierarchical Merging of Embeddings and Representations** — программная библиотека кросс-модального объединения информации для одномодальных и мультимодальных моделей, обучения, валидации, оценки, инференса, расширений через плагины, объяснимого ИИ и опционального интерфейса Studio.

## Установка

Проверено с Python 3.12–3.14.

```bash
pip install chimera-ml
```

```bash
pip install "chimera-ml[studio]"
chimera-ml studio
chimera-ml studio --help
```

См. [установку](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/getting-started/installation.md) и [руководство Studio](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/inference/studio.md).

Готовые задачи inference требуют отдельной установки example plugins (ORAGEN, Affective States Recognition или Ambivalence Recognition). Команда `chimera-ml studio` автоматически обнаруживает их конфигурации; см. быстрый старт Studio в документации.

Ambivalence Recognition предоставляет четырёхмодальный inference, XAI и поддержку Studio. Из локального checkout установите плагин в editable-режиме командой `python -m pip install -e "./examples/ambivalence_recognition[inference]"`. После публикации тега `v0.4.0` используйте `python -m pip install "chimera-ml-ambivalence-recognition[inference] @ git+https://github.com/markitantov/chimera_ml.git@v0.4.0#subdirectory=examples/ambivalence_recognition"`; опубликованные checkpoints доступны в [репозитории TOMAR на Hugging Face](https://huggingface.co/markitantov/TOMAR). Реализация следует [статье TOMAR](https://openreview.net/pdf?id=mdHET3onT2); пример документирует inference и не предоставляет готового сценария обучения.

## Документация

[Начало работы](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/getting-started/index.md) · [Установка](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/getting-started/installation.md) · [Архитектура](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/development/architecture.md) · [Обучение и валидация](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/training/index.md) · [Оценка](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/user-guide/evaluation.md)

[Инференс](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/user-guide/inference.md) · [Studio](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/inference/studio.md) · [Объяснимый ИИ](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/user-guide/xai.md) · [Модели и архитектуры слияния](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/components/fusion.md) · [Разработка плагинов](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/extending/plugins.md) · [Справочник CLI](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/cli/reference.md) · [Переборы гиперпараметров](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/user-guide/sweeps.md)

## Архитектура

### Взаимодействие компонентов при обучении и валидации

[![Взаимодействие компонентов при обучении и валидации](https://raw.githubusercontent.com/markitantov/chimera_ml/main/docs/ru/assets/architecture/training-validation.png)](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/assets/architecture/training-validation.pdf)

См. [архитектуру](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/development/architecture.md) и [обучение и валидацию](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/training/index.md).

### Взаимодействие компонентов при инференсе и XAI

[![Взаимодействие компонентов при инференсе и XAI](https://raw.githubusercontent.com/markitantov/chimera_ml/main/docs/ru/assets/architecture/inference-xai.png)](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/assets/architecture/inference-xai.pdf)

См. [архитектуру](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/development/architecture.md) и [конвейер инференса](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/inference/pipeline.md).

## Примеры

| Пример | Задача | Поддерживаемые сценарии | Документация | Исходный код |
| --- | --- | --- | --- | --- |
| Affective States Recognition | Распознавание эмоций и тональности | Обучение, оценка, инференс, XAI, Studio | [Tutorial](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/tutorials/affective-states-recognition.md) | [Каталог](https://github.com/markitantov/chimera_ml/tree/main/examples/affective_states_recognition/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/affective_states_recognition/README.md) |
| ORAGEN | Аудиовизуальное распознавание пола и оценка возраста | Обучение, оценка, инференс, XAI, Studio | [Tutorial](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/tutorials/oragen.md) | [Каталог](https://github.com/markitantov/chimera_ml/tree/main/examples/oragen/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/oragen/README.md) |
| Ambivalence Recognition | Четырёхмодальное распознавание амбивалентности по видео | Инференс, XAI, Studio | [Tutorial](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/tutorials/ambivalence-recognition.md) | [Каталог](https://github.com/markitantov/chimera_ml/tree/main/examples/ambivalence_recognition/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/ambivalence_recognition/README.md) |
| VA Estimation | Оценка valence-arousal | Обучение, оценка | [Tutorial](https://github.com/markitantov/chimera_ml/blob/main/docs/ru/tutorials/va-estimation.md) | [Каталог](https://github.com/markitantov/chimera_ml/tree/main/examples/va_estimation/) · [README](https://github.com/markitantov/chimera_ml/blob/main/examples/va_estimation/README.md) |

## Лицензия

Chimera ML распространяется по [лицензии MIT](https://github.com/markitantov/chimera_ml/blob/main/LICENSE).

## Цитирование

Связанные научные публикации

### Журнальные статьи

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

### Конференционные публикации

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
