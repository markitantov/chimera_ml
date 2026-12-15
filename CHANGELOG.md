# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic Versioning.

## [Unreleased]

## [0.4.1] - 2026-12-15

### Added

- Studio supports opt-in inference model reuse with one retained pipeline per app and fresh input, work directory, artifacts, and results for each run. Retained parallel pipelines lazily reuse a `ThreadPoolExecutor` across runs and shut it down when closed.
- Affective States Recognition and Ambivalence Recognition publish predictions and XAI for overlapping segments. Both transcribe the full audio track independently of the overlapping segment text and reuse that transcript when a single segment covers the track.
- Ambivalence Recognition supports optional local demo clips and JPEG previews in Studio. BAH media stays outside Git and package distributions. Redistribution requires permission from the dataset licensor.

### Changed

- **Breaking (Studio API and CLI):** Studio discovers tasks exclusively through installed `chimera_ml.inference_configs` entry points that expose `StudioConfig`. Registration of inference components still uses `chimera_ml.plugins`, and `chimera-ml inference --config-path` still accepts standalone YAML.
- Affective computes video-level emotion and sentiment with a separate LEFSA forward pass using mean audio and video features and the full transcript. Ambivalence averages segment probabilities and selects the class with the highest mean. ORAGEN continues to average window gender probabilities and age estimates.
- Affective avoids storing full-size frames in inference artifacts and releases face crops after feature extraction, reducing artifact copies. Ambivalence streams Face and Scene from a shared decode across segments.
- Studio groups gallery, progress, webcam, navigation, and screen behavior into separate JavaScript components. Aggregated remains the default and shows step lines with gaps for missing data. Raw retains interval markers and overlaps.

### Fixed

- Studio aligns the visible-range navigator with the mini waveform across the full video duration.
- Studio uses neutral keyboard focus indicators and changes the demo gallery arrow as soon as the animation reverses. Closing uses reversed keyframes with the opening easing.
- Studio passes the display formatter explicitly to the inference progress component for active-step localization.
- Ambivalence reuses the TOMAR fusion model across retained inference runs and bounds audio features and segment transcription to the video interval, including single-segment inputs.
- Whisper uses eager attention on Apple MPS to avoid NaN logits observed with SDPA. CPU and CUDA retain their existing attention selection.

### Removed

- **Breaking:** Removed Studio's recursive YAML discovery, explicit local configuration paths, and legacy `(display_name, resource)` entries. The Studio CLI no longer accepts `--search-root` or `--config-path`, and its Python discovery and launch functions no longer accept `search_root` or `config_paths`.
- Removed the legacy full-video inference path in Ambivalence. Single-segment inputs use the same segment pipeline as longer videos.
- Removed the root diagnostic scripts directory. The cross-platform package and Chromium smoke checks now live in `tests/platform/`.

## [0.4.0] - 2026-12-10

### Added

- Optional Chimera ML Studio for video inference with installed plugins. Studio supports uploads, webcam recording, animated Overview and Analysis navigation, raw and aggregated predictions, modality XAI, a waveform, synchronized playback, zoom, pan, and Frame Preview.
- TOMAR-based Ambivalence Recognition example with published checkpoints and a packaged inference configuration.
- Optional pipeline progress callbacks report active DAG nodes and successfully merged steps. Studio displays progress and diagnostics for unavailable configurations and failed inference.
- ORAGEN and Affective States Recognition ship five demo videos each with JPEG previews and localized accessible card labels. Studio loads a video on selection and starts inference on request.
- Typed Studio plugin declarations support localized task, class, modality, and step labels alongside legacy declarations.
- English and Russian documentation and component-interaction diagrams cover Studio, inference, XAI, examples, and plugin packaging.
- Inference can select Apple MPS in the CLI and Studio. Auto tries CUDA, MPS, then CPU.

### Changed

- ORAGEN, Affective States Recognition, and Ambivalence Recognition require Chimera ML 0.4.0 or later and install their inference dependencies by default.
- ORAGEN, Affective States Recognition, and VA Estimation now use separate Python namespaces. Distribution names and training, model, and other component registry keys stay the same. Custom inference YAML for ORAGEN and Affective States Recognition must use the task-specific step keys and follow the updated packaged configurations for feature extraction and fusion.
- ORAGEN runs audio and image feature extraction as separate pipeline steps that can execute in parallel. ORAGEN and Affective States Recognition use the shared `xai_step` for fusion and modality explanations.
- TOMAR inference defaults to Whisper large-v3-turbo and a face sampling limit of 500 frames. Whisper large-v3 and unlimited face sampling remain configurable. The example resolves published checkpoints from immutable Hugging Face revision `587a5795b8381eaa496ea06aaeb5c51bb8844690`.
- Checkpoint resolution reuses a persistent cache and protects concurrent downloads. Studio cleans temporary inference work directories. ORAGEN and Affective States Recognition can fall back to FFmpeg for audio extraction.
- Declared support for Python 3.12–3.14 and aligned dependency ranges. CI covers MLflow 2 and 3 compatibility, cross-platform installation, and installed examples.
- Studio stops scheduling inference steps when its browser session disconnects. Active steps finish before another run can start.

### Fixed

- Studio keeps recorded and uploaded video in sync with playback, preserves selections during navigation, and drops results from superseded inputs.
- Ambivalence Recognition uses one semantic task for final predictions, timeline probabilities, and XAI. Studio shows segment controls for applicable data.
- Studio sends only the data used by its views and distinguishes XAI modalities and independent regression outputs.
- Corrected multidimensional XAI mask handling and package namespace and plugin registration conflicts when examples are installed together.

## [0.3.2] - 2026-11-27

### Added

- Completed the registry-backed XAI step with signed per-observation modality sensitivity, callback integration, and model-specific intervention validation.
- Added focused regression coverage for mask resolution, mixed-validity interventions, TFS pooling, and RAAV contextual attention.

### Changed

- TFS now concatenates directed pair sequences within groups, applies mask-aware statistical pooling to each refined group, and averages available group representations arithmetically.
- RAAV uses configurable learnable context latents with separate context compression and frame-to-context attention for each context modality.
- Updated English and Russian documentation for TFS, RAAV, and XAI, including checkpoint compatibility notes.

### Fixed

- XAI mask interventions now follow the effective Batch mask container and preserve unrelated and legacy masks.
- XAI evaluates supported observations independently when a batch contains mixed intervention validity.
- Fully masked and missing context or modality inputs no longer produce invalid attention or prediction values.

## [0.3.1] - 2026-11-24

### Added

- Research-aligned leave-one-modality-out XAI engine, registered `xai_step`, and modality influence summaries.
- Four built-in feature-only fusion architectures: MASAI-style hierarchical TFS, adaptive TFS-DCMMOE, frame/context RAAV, and anchor-conditioned residual TOMAR.
- Public fusion model classes and YAML/registry construction for all four architectures.
- MultimodalSequenceCollate with independent modality padding, presence masks, and dedicated temporal masks; the legacy MaskingCollate remains available.

### Changed

- Fusion models now accept input_dims, shared_dim, and output_dim, project features internally, and create their prediction layers internally.
- TFS uses six directed attention blocks, reciprocal second-level attention, and masked statistical pooling; TFS-DCMMOE adds input-dependent masking-aware pair gates.
- RAAV uses frame/context fusion with bottleneck latents, while TOMAR uses anchor-conditioned gated residual contributions.
- Restructured the English and Russian documentation navigation around getting started, training, inference, components, examples, extension, reference, and development workflows.
- Expanded training, evaluation, inference, plugin, and troubleshooting guides, and added component and callback catalogs.
- Documented the built-in feature-only fusion architectures and practical plugin development and extension workflows.
- Expanded the ORAGEN, Affective States, VA estimation, and XAI tutorials, including the XAI API reference.
- Improved consistency and technical coverage across the English and Russian documentation.

### Fixed

- Masked attention now avoids overflow from invalid scores and returns finite results for zero-length and fully masked modalities.
- Regression and integration coverage now exercises missing modalities, temporal masks, YAML construction, and feature-only model inputs.
- CLI `train` and `eval` now apply a present top-level `collate:` section to
  datamodules that explicitly support the `collate_fn` integration; absent
  configuration preserves the existing datamodule default.
- RAAV skips arbitrary temporal modules for zero-length frame sequences, and
  TFS reports a descriptive error when positional encoding length is exceeded.

### Removed

- External encoders and head constructor dependencies from the built-in fusion models.
- Legacy FeatureFusionModel (feature_fusion_model), PredictionFusionModel (prediction_fusion_model), GatedFusionModel (gated_fusion_model), and GatedPredictionFusionModel (gated_prediction_fusion_model). These four legacy classes and registry keys have no direct drop-in replacement.

## [0.3.0] - 2026-08-10

### Added

- `chimera-ml sweep` now supports Optuna sweeps via `method: optuna`, typed search spaces, and a config-built `sweep_target_callback` that reports the objective value after each normal training run.
- Sweep documentation now describes grid and Optuna execution, dry-run behavior, and the generated sweep artifact directory structure.

### Changed

- Simplified the CLI sweep flow into explicit `grid` and `optuna` branches while keeping trial config generation and manifest persistence in the sweep classes.

## [0.2.5.post1] - 2026-06-29

### Fixed

- `sweep` run names now honor `experiment_info.params.run_name` as the generated run-name base, avoiding duplicated trial identifiers such as `sweep-4713-001_..._sweep-4713-001`.
- `sweep` metadata directories now resolve from `console_file_logger.params.log_path` after applying the first trial overrides, so sweep manifests follow the configured log root when it is changed by the sweep config.

## [0.2.5] - 2026-06-26

### Added

- Sweep runs now keep per-series metadata under `logs/<experiment_name>/_sweeps/<sweep_id>/`, including `base_config.yaml`, `sweep_config.yaml`, `manifest.yaml`, and materialized per-trial configs.
- `chimera-ml sweep` now accepts `--sweep-name`/`-n` to add a human-readable name to sweep series and trial ids.

### Changed

- Sweep trial ids are now scoped to a unique sweep series and recorded in the manifest together with the generated run name.
- `plot_confusion_matrix_callback` now logs confusion matrix artifacts as vector PDF files instead of PNG files.

## [0.2.4] - 2026-05-21

### Added

- New `examples/affective_states_recognition` plugin package with multimodal emotion and sentiment recognition pipelines over audio, video, and text. It includes training/evaluation configs, an inference config, plugin source code, and usage docs for CMU-MOSEI, MELD, and RAMAS-oriented workflows.

### Changed

- Parallel inference artifact merging now tracks artifact keys written through `InferenceContext.set_artifact(...)` instead of inferring updates by deep-comparing full artifact snapshots. This makes DAG execution more robust around shared upstream artifacts while preserving explicit overwrite checks between unrelated branches.

### Fixed

- CLI `inference` now rejects `--output/-o` auto-creation of `write_json_predictions_step` when `pipeline.parallel: true` is enabled; the output step must be declared explicitly in the config together with its `after` dependencies.

## [0.2.3] - 2026-05-04

### Added

- Built-in CLI `inference` flow based on a shared `InferenceContext` and registry-driven inference steps.
- Inference pipeline support for both sequential execution and DAG/parallel execution with explicit `after` dependencies.
- Built-in inference output steps for JSON printing and JSON file export.
- Built-in `resolve_checkpoints_step` for resolving local or remote checkpoints into local cached files and exposing them via `artifacts["checkpoints"]`.
- New `examples/oragen` plugin package with audio and multimodal ORAGEN training/inference pipelines, configs, export helper script, and documentation.
- Automated tests covering inference pipeline execution, DAG behavior, CLI wiring, and checkpoint resolution.

## [0.2.2] - 2026-04-28

### Added

- Focused trainer tests for current trainer behavior.

### Changed

- `build_from_registry(..., smart_inject=True)` docs now clarify that only explicitly declared injected parameters are passed through.

### Fixed

- Trainer/runtime edge cases around factory injection and evaluation flow.

## [0.2.1] - 2026-04-24

### Added

- Per-run `BuildContext` shared across CLI build stages so plugin components can exchange runtime metadata without duplicating YAML config.
- `BuildContext` support in registry builders for datamodules, models, losses, metrics, optimizers, schedulers, callbacks, collates, and loggers.
- Context registration hooks via `BuildContext.register(...)` and `BuildContext.register_many(...)` for components that implement `describe_context(...)`.

### Changed

- CLI `train` and `eval` flows now create and propagate a shared build context before constructing downstream components.
- Plugin authoring flow now favors explicit context-based metadata exchange over ad hoc runtime config mutation.
- `README.md` documentation now includes guidance for using `BuildContext` in plugin factories and components.

## [0.2.0] - 2026-04-22

### Added

- Built-in CLI sweep command for hyperparameter trial series (for example:
  `chimera-ml sweep --base-config ... --sweep-config ...`).

## [0.1.0] - 2026-04-02

### Added

- Initial public package structure for `chimera-ml` (`src/` layout) with core training primitives, registries, callbacks, logging, losses, metrics, and fusion models.
- Data pipeline utilities: generic datamodule, loader helpers, masking collate, and mixed-loader training support.
- New CLI commands: `validate-config`, `doctor`, `registry list`, `plugins list`.
- New confusion-matrix plotting callback (`plot_confusion_matrix_callback`) and cached split-output storage used by prediction collection.
- `examples/va_estimation` plugin package with multimodal and audio pipelines, configs, and training entrypoints.
- Expanded automated tests across callbacks, CLI, core, data, losses, metrics, and trainer integrations.
- Automated PyPI release workflow (`.github/workflows/publish.yml`) with manual trigger support.
- CI gate in publish workflow: PyPI publish is blocked unless `CI` succeeded for the same commit.
- `RELEASING.md` with release and post-publish verification checklist.
- Expanded dependency set for `examples/va_estimation`.

### Changed

- Metrics subsystem migrated away from sklearn-based metrics to internal PRF/regression/confusion-matrix implementations.
- Renamed `mlflow_predictions_callback` to `collect_predictions_callback`.
- Trainer internals refactored for callback/metrics orchestration and prediction caching.
- Config/training plumbing refactored (`yaml_config` removed in favor of the current config flow).
- Documentation refreshed (`README.md`, `CONTRIBUTING.md`, `RELEASING.md`) to match the current CLI and release flow.
- CI now runs `poetry check`, `pre-commit`, `pytest -q`, and `poetry build`.
- Linting policy tightened: line length limit set to 120.
- Linting policy tightened: `E501` enabled.
- Linting policy tightened: additional rule families enabled (`C4`, `PIE`, `RET`, `RUF`, `SIM`).
- Linting now covers `examples/` again.
- Local machine-specific config folders are now ignored via gitignore rules.

### Fixed

- Callback reliability fixes, including snapshot callback behavior.
- Trainer/CLI stability fixes in callback+metrics integration flows.
- Trainer logging for multioutput metrics.
- `examples/va_estimation` regressions in datamodules/callbacks.
- Syntax error in `tests/training/test_trainer_smoke.py`.
- Remaining line-length violations and style issues across `src/`, `tests/`, and `examples/`.
