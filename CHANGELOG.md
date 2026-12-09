# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic Versioning.

## [Unreleased]

### Changed

- Inference examples declare registration and Studio metadata in one module. Studio localizes active steps by exact node ID through the selected plugin.

- Studio uses the approved two-screen layout with animated navigation, compact chart controls, and a summary of final predictions and available video metadata.
- Studio uses compact Timeline/Segments tabs, persistent video navigation, and English/Russian interface controls without rerunning inference.
- Studio restores native plot legends and readable chart spacing, keeps segment numbering consistent with missing XAI, and synchronizes navigation with completed video seeks.
- Studio aligns header controls and places overview predictions at the top of the video row.
- Studio smooths Frame Preview and active inference step transitions, and uses compact localized chart tooltips and two-decimal display values.

### Added

- ORAGEN and Affective States Recognition distribute five demo clips each with frame-only Studio gallery cards, discovered in filename order from each example’s `samples/demo/` selection.

- Studio can show plugin-provided demo videos and load a selected clip into the existing player for manual inference.

- Inference pipelines expose optional progress snapshots. Studio shows active DAG steps and counts successfully merged nodes.

- Studio centers the player until inference results are available and opens an enlarged live frame from the footer thumbnail.

### Fixed

- ORAGEN and Affective States Recognition require Chimera ML 0.4.0 for their Studio integration.
- Studio gives Face and Scene distinct colors in Ambivalence Recognition's XAI chart.

- Studio preserves the last decoded thumbnail while seeking, displays recordings in file orientation, and shows the range focus outline for keyboard navigation.

- Studio exposes a typed plugin configuration, localizes classes per task, and uses the concise Influence label for XAI scores.
- Studio uses consistent result names across Overview and Analysis and distinguishes independent regression outputs.

- Studio loads packaged English and Russian UI strings, accepts localized plugin metadata, and uses one Analysis task selector for predictions and XAI.

- Studio shows actionable status details in the header and fits both timelines on shorter desktop viewports. Analysis uses consistent window, prediction, and XAI labels.
- Studio sizes Analysis filters to their options and labels prediction tasks separately from axis units.
- Studio shows when a previous inference is still running after the video or task changes.
- Studio keeps screen navigation labels readable on hover.
- Studio keeps live webcam previews separate from timeline playback and displays the waveform for completed recordings.

## [0.4.0] - 2026-12-07

### Added

- Studio automatically discovers available installed inference tasks from packaged example configurations.

- Optional Studio extra and CLI for interactive multimodal inference, with a unified workspace for overview, timeline, XAI, waveform playback, zooming, panning, aggregated and raw segments, current-segment metadata, result invalidation, waveform reuse, and browser acceptance coverage.
- English and Russian component-interaction diagrams and concise bilingual documentation for Studio, inference, XAI, examples, and plugin packaging.

### Changed

- TOMAR inference now uses Whisper large-v3-turbo by default and canonical face sampling `frame_limit: 500`; the original large-v3 model and unlimited sampling remain configurable.
- Ambivalence Recognition resolves its published TOMAR checkpoints from immutable Hugging Face revision `587a5795b8381eaa496ea06aaeb5c51bb8844690`.
- Declared support for Python 3.12–3.14 and aligned supported dependency ranges, including MLflow 2 and 3 compatibility coverage.
- Isolated Affective States Recognition, ORAGEN, and VA Estimation example packages under their own import namespaces while retaining distribution names and training/model/component registry keys; Affective States Recognition and ORAGEN inference-step keys now use unique prefixes.
- Added the TOMAR inference example and published checkpoints, parallel ORAGEN feature extraction, persistent checkpoint caching, temporary Studio work-directory cleanup, concurrent-download protection, the FFmpeg fallback, and cross-platform installation and example-integration CI.

### Fixed

- Studio prepares only data used by prediction and XAI views, avoiding browser memory exhaustion from serialized intermediate artifacts; diagnostics now show errors without raw pipeline dumps.
- Corrected multidimensional XAI mask handling and package namespace/plugin registration conflicts when examples are installed together.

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
