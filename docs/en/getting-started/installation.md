# Installation

## Requirements and installation choices

CHIMERA-ML supports Python `>=3.12`. The core project declares PyTorch `>=2.4` on Python 3.12, `>=2.6` on Python 3.13, and `>=2.9` on Python 3.14, plus NumPy, PyYAML, Typer, tqdm, matplotlib, MLflow, Optuna, and requests. PyTorch's CUDA wheel and driver must be selected for the target machine; CHIMERA-ML does not install a CUDA driver.

Install the published package into a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install chimera-ml
```

Windows PowerShell (Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "chimera-ml[studio]"
```

The two installed entry points are equivalent:

```bash
chimera-ml --help
chimera_ml --help
```

For repository development, install the Poetry groups used by the project:

```bash
poetry install --with dev,docs
poetry run chimera-ml doctor
```

The `docs` group is only needed to build documentation. The example plugins have their own dependencies and should be installed from their directories, for example:

```bash
python -m pip install ./examples/va_estimation
```

This installs the plugin's entry point (`chimera_ml.plugins`) and makes its datamodule/model/loss/metric/callback factories available at process startup. It does not download the VA dataset or feature files. Follow the path requirements in the example configuration and README before training.

## Verify the environment

Run these safe checks after installation:

```bash
chimera-ml doctor
chimera-ml plugins list
chimera-ml registry list
```

`doctor` reports Python, PyTorch, CUDA availability, MLflow, registry counts, and discovered plugins. `plugins list` shows entry points; `registry list` shows the keys actually loaded in the current environment.

## Dependency reproducibility

The version ranges in package metadata describe supported installations. `poetry.lock` records the reproducible development environment and is used by CI in locked mode. Scientific experiments should preserve their own environment lock or export alongside checkpoints; the development lock is not a replacement for an experiment snapshot. CI also checks lowest-direct and latest resolved dependency sets independently of the lock.

## CPU and CUDA

Training's `train.params.device` accepts the requested device string used by `TrainConfig`, normally `cuda` or `cpu`. The Trainer resolves to CPU when CUDA is unavailable. `mixed_precision: true` enables AMP and gradient scaling only when the resolved device is CUDA; on CPU it remains full precision.

Check the actual installation before choosing CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

A CUDA-capable PyTorch wheel and a compatible driver are prerequisites for GPU execution. A CPU run is still a supported way to validate configuration and plugin registration.

## Platform notes

The core package and Studio smoke tests run on Ubuntu x86_64, Windows x86_64,
and macOS Apple Silicon with Python 3.12. Install the PyTorch wheel that matches
the machine before installing an example plugin. The core package does not
install NVIDIA drivers, the CUDA toolkit, or Apple GPU runtimes.

For Windows PowerShell, create and activate the environment as follows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "chimera-ml[studio]"
```

For Ubuntu NVIDIA systems, install the CUDA-enabled PyTorch build recommended
by the [PyTorch selector](https://pytorch.org/get-started/locally/) and verify
`nvidia-smi`, `torch.cuda.is_available()`, and `chimera-ml doctor` before using
`--device cuda`. On Windows, CUDA inference additionally requires a compatible
NVIDIA driver and the matching PyTorch wheel. `auto` selects CUDA only when
PyTorch reports it as available; a requested unavailable device is not silently
relabelled as another device by the CLI resolver.

On macOS Apple Silicon, use the macOS PyTorch wheel. The current inference
contract explicitly supports `cpu` and `cuda`; MPS is not advertised as a
working default because the complete example pipelines and XAI paths have not
been validated on Apple GPU hardware. Use `--device cpu` on macOS until that
verification is available.

Audio/video examples also need a system FFmpeg and ffprobe executable on
`PATH`. `torchcodec` is attempted first where its compatible FFmpeg runtime is
available; the example fallback invokes FFmpeg directly and then decodes the
temporary WAV with the installed audio backend. Paths containing spaces and
Unicode are supported by the subprocess path arguments.

The Ambivalence Recognition example currently ships the portable
`mamba-ssm-macos==1.0.2` reference-compatible backend. Its optional CUDA
extensions (`selective_scan_cuda` and `causal_conv1d`) are not part of the
portable installation, so importing `mamba_ssm` does not imply optimized CUDA
kernels. The official optimized `mamba-ssm` distribution is not installed
alongside it because both provide the `mamba_ssm` namespace; an optimized
backend remains an experimental, separately isolated option until strict
checkpoint and numerical equivalence have been demonstrated.

The repository CI verifies core and Studio installation on Ubuntu, Windows,
and macOS, and runs lightweight CPU checks after installing all four example
packages together. Those checks cover plugin discovery, Registry loading,
packaged inference configurations, DAG construction, temporary work-directory
cleanup, and the FFmpeg fallback without downloading model checkpoints. They
are installation and integration checks, not model-quality evaluation.

Real model-level inference has been run on Ubuntu with the original local
checkpoints. CUDA execution has been physically verified on the project's RTX
4080 environment. Windows CUDA, macOS inference, and MPS remain unverified;
the CI smoke jobs do not establish support for those devices. CI also opens the
installed Studio in headless Chromium on Windows and macOS; this is a startup
and page-load check, not full model inference or screenshot acceptance.

## Main CLI entry points

```text
chimera-ml validate-config --config-path CONFIG.yaml
chimera-ml doctor
chimera-ml train --config-path CONFIG.yaml
chimera-ml eval --config-path CONFIG.yaml --checkpoint-path CHECKPOINT.pt [--with-features]
chimera-ml inference --input INPUT --config-path INFERENCE.yaml [--output OUTPUT.json] [--device auto|cpu|cuda] [--work-dir DIR]
chimera-ml sweep --base-config CONFIG.yaml --sweep-config SWEEP.yaml [--dry-run]
chimera-ml registry list [--type TYPE]
chimera-ml plugins list [--group chimera_ml.plugins]
```

Optional infrastructure is explicit: MLflow tracking needs the installed MLflow dependency and a local or reachable tracking URI; Optuna is required for `method: optuna` sweeps; Telegram notifications additionally need `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

## Optional Studio interface

The supported Python range is 3.12–3.14. Install the UI extra separately:

```bash
pip install "chimera-ml[studio]"
chimera-ml studio
```

Studio adds Gradio, Plotly, and Jinja2; core-only installs do not require the UI dependencies. Install system FFmpeg and ffprobe for waveform support. Example plugins declare additional, sometimes pinned model dependencies. For a first video inference with ready models, follow the [Studio Quick Start](../inference/studio.md#quick-start). It covers non-editable example installation, FFmpeg, plugin discovery, YAML discovery, and the interface.

Ready inference tasks need separately installed example plugins. Their YAML configurations are included in their wheels and discovered automatically from any working directory. `chimera-ml[studio]` alone opens an empty task list; VA Estimation has no ready inference task. See the Quick Start above for Git URL and local installation commands.
