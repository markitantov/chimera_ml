# CLI reference

The installed executable is chimera-ml. The underscore alias chimera_ml points to
the same Typer application. Run chimera-ml --help for the version installed in
your environment.

## validate-config

Validate the framework-level experiment YAML without starting training.

~~~text
chimera-ml validate-config --config-path CONFIG_PATH
chimera-ml validate-config -c CONFIG_PATH [--require-experiment-name | --no-require-experiment-name]
~~~

The required option is --config-path/-c. The experiment-name requirement is
enabled by default and can be disabled for structural checks.

~~~bash
chimera-ml validate-config -c config.yaml
~~~

## doctor

Print Python, platform, PyTorch, CUDA, MLflow, registry, and entry-point
diagnostics.

~~~text
chimera-ml doctor [--plugin-group GROUP]
~~~

The default group is chimera_ml.plugins.

~~~bash
chimera-ml doctor
~~~

## train

Run the normal training flow from YAML.

~~~text
chimera-ml train --config-path CONFIG_PATH
chimera-ml train -c CONFIG_PATH
~~~

The option is required. Components are built from registries and the command
calls Trainer.fit.

## eval

Evaluate a checkpoint with the configured data/model/metrics/callbacks.

~~~text
chimera-ml eval --config-path CONFIG_PATH --checkpoint-path CHECKPOINT_PATH [--with-features]
~~~

Both --config-path/-c and --checkpoint-path are required. --with-features asks
Trainer.evaluate to cache model features. When omitted, the option is `None` and feature caching is disabled.

~~~bash
chimera-ml eval -c test.yaml --checkpoint-path checkpoints/last.pt
~~~

## inference

Run a registry-driven pipeline over one input file.

~~~text
chimera-ml inference
  --input INPUT_PATH
  [--output OUTPUT_PATH]
  --config-path CONFIG_PATH
  [--device auto|cpu|cuda|mps]
  [--work-dir WORK_DIR]
~~~

Short options are -i, -o, and -c. input and config-path are required. output
overrides an existing `write_json_predictions_step` in either pipeline mode. It can create that step only for sequential pipelines; parallel pipelines must declare it in YAML with dependencies.

`--output`, `--device`, and `--work-dir` default to `None`. Without `--output`, the YAML output steps are unchanged. Without `--device`, the command uses YAML `runtime.device`, falling back to `auto`. Without `--work-dir`, it creates a fresh temporary directory.

~~~bash
chimera-ml inference -i video.mp4 -o prediction.json -c inference.yaml
~~~

## sweep

Run grid or Optuna trials based on a base experiment config.

~~~text
chimera-ml sweep
  --base-config BASE_CONFIG
  --sweep-config SWEEP_CONFIG
  [--sweep-name NAME]
  [--max-trials N]
  [--dry-run]
~~~

Short options are -b, -s, and -n. base-config and sweep-config are required.
`--sweep-name` and `--max-trials` default to `None`; the generated sweep label defaults to `sweep`, and no CLI trial limit is applied. `max-trials` must be at least 1 when set. `--dry-run` defaults to `False`.

~~~bash
chimera-ml sweep -b config.yaml -s sweep.yaml --dry-run
~~~

See [Sweeps](../user-guide/sweeps.md) for grid syntax, typed Optuna spaces,
objectives, trial ids, and manifests.

## registry list

List registered component keys.

~~~text
chimera-ml registry list [--type TYPE]
~~~

Valid types are datamodules, models, losses, metrics, optimizers, schedulers,
callbacks, collates, loggers, and inference_steps. With `--type` omitted (`None`), all registries are listed.

~~~bash
chimera-ml registry list --type models
~~~

## plugins list

List discovered entry points.

~~~text
chimera-ml plugins list [--group GROUP]
~~~

The default group is chimera_ml.plugins.

~~~bash
chimera-ml plugins list
~~~

Nested commands use syntax command subcommand; for example registry list and
plugins list.

## studio

Install `chimera-ml[studio]` and the desired example plugins, then run:

```bash
chimera-ml studio
```

All Studio options are optional:

```text
chimera-ml studio [--config-path PATH]... [--search-root DIRECTORY] [--host HOST] [--port PORT] [--share]
```

By default, Studio discovers inference configurations from installed Python plugins through `chimera_ml.inference_configs` and recursively finds local `inference.yaml` files below `examples`. Installed tasks do not require a repository clone or a particular working directory. The dropdown shows human-readable task names; configurations with identical parsed YAML content appear once. Registered step keys, including the prediction step nested in `xai_step`, are checked without constructing models or downloading weights. Invalid or unavailable tasks are excluded with diagnostics.

If no available configurations are found, the dropdown shows **No inference tasks found**, **Run inference** is disabled, and Studio displays plugin installation guidance with a Quick Start link.

| Option | Default | Meaning |
| --- | --- | --- |
| `--config-path`, `-c` | Not set | Explicit YAML paths **replace** automatic discovery, including local scanning. Repeat for multiple tasks; their order is preserved and duplicates are removed. |
| `--search-root` | `examples` | Directory recursively scanned for local `inference.yaml` files, in addition to installed tasks. Relative paths are resolved from the working directory. Ignored when explicit configurations are supplied. |
| `--host` | Not set (`None`) | Server bind address; omitted values use Gradio defaults/environment settings. |
| `--port` | Not set (`None`) | Server port; omitted values use Gradio defaults/environment settings. |
| `--share` | `False` | Create a public Gradio share link. |

Select the inference device in the Studio interface; this command has no `--device` option. For custom workflows:

```bash
chimera-ml studio -c /path/to/first.yaml -c /path/to/second.yaml
chimera-ml studio --search-root /path/to/pipelines --host 127.0.0.1 --port 7860
```

See the [Studio Quick Start](../inference/studio.md#quick-start).
