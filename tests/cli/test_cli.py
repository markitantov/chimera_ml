from copy import deepcopy
from pathlib import Path

import pytest
import torch
import typer
import yaml

from chimera_ml import cli
from chimera_ml.callbacks.sweep_target_callback import SweepTargetCallback
from chimera_ml.training import sweep as sweep_utils


class _DMStub:
    def train_dataloader(self):
        return "train_loader"

    def val_dataloader(self):
        return {"val": "val_loader"}

    def test_dataloader(self):
        return "test_loader"


class _DMEvalStub:
    def train_dataloader(self):
        return {"train": "train_loader"}

    def val_dataloader(self):
        return {"val": "val_loader"}

    def test_dataloader(self):
        return {"test": "test_loader"}


class _DMNestedStub:
    def train_dataloader(self):
        return {"main": "train_loader_main"}

    def val_dataloader(self):
        return ["val_loader_0", "val_loader_1"]

    def test_dataloader(self):
        return {"test_a": "test_loader_a"}


class _DMContextStub(_DMStub):
    def describe_context(self, context):
        context.set("data.inferred_dim", 11)
        context.set("data.monitor_name", f"{context.stage}/score")


class _TrainCfg:
    def __init__(self):
        self.epochs = 5


class _ModelStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(1.0))
        self.loaded = None

    def load_state_dict(self, state_dict, strict=True):
        self.loaded = (state_dict, strict)
        return super().load_state_dict({}, strict=False)


class _ModelContextStub(_ModelStub):
    def describe_context(self, context):
        context.set("model.hidden_dim", 23)


class _TrainerStub:
    last_init = None
    last_fit = None
    last_eval = None

    def __init__(self, **kwargs):
        _TrainerStub.last_init = kwargs
        self.callbacks = kwargs.get("callbacks", ())
        self.model = kwargs["model"]

    def fit(self, train_loader, val_loaders=None):
        _TrainerStub.last_fit = (train_loader, val_loaders)

    def evaluate(self, loaders, with_features=False, feature_extractor=None):
        _TrainerStub.last_eval = (loaders, with_features, feature_extractor)
        return {"ok": 1.0}


class _CallbackTrainerStub(_TrainerStub):
    def fit(self, train_loader, val_loaders=None):
        super().fit(train_loader, val_loaders=val_loaders)
        for callback in self.callbacks:
            callback.on_fit_start(self)
            callback.on_epoch_end(self, 1, {"val/score": 0.3})
            callback.on_epoch_end(self, 2, {"val/score": 0.8})
            callback.on_fit_end(self)


class _FakeOptunaTrial:
    def __init__(self, number: int):
        self.number = number
        self.params = {}
        self.user_attrs = {}
        self.value = None

    def suggest_float(self, name, low, high, step=None, log=False):
        value = low if self.number == 0 else high
        self.params[name] = value
        return value

    def suggest_int(self, name, low, high, step=1, log=False):
        value = min(high, low + self.number * step)
        self.params[name] = value
        return value

    def suggest_categorical(self, name, choices):
        value = choices[self.number % len(choices)]
        self.params[name] = value
        return value

    def set_user_attr(self, name, value):
        self.user_attrs[name] = value


class _FakeOptunaStudy:
    def __init__(self, direction: str):
        self.direction = direction
        self.trials = []

    def optimize(self, objective_fn, n_trials):
        for number in range(n_trials):
            trial = _FakeOptunaTrial(number)
            trial.value = objective_fn(trial)
            self.trials.append(trial)

    @property
    def best_trial(self):
        reverse = self.direction == "maximize"
        return sorted(self.trials, key=lambda trial: trial.value, reverse=reverse)[0]


class _FakeOptuna:
    def __init__(self):
        self.created = None

    def create_study(self, **kwargs):
        self.created = kwargs
        return _FakeOptunaStudy(direction=kwargs["direction"])


def _config_for_train():
    return {
        "seed": 123,
        "experiment_info": {
            "params": {
                "experiment_name": "exp",
                "include_time": False,
                "datetime_format": "%Y-%m-%d",
                "timezone": "UTC",
            }
        },
        "data": {"name": "dm", "params": {}},
        "model": {"name": "m", "params": {}},
        "train": {"name": "train_cfg", "params": {}},
        "loss": {"name": "loss", "params": {}},
        "optimizer": {"name": "opt", "params": {}},
        "scheduler": {"name": "sch", "params": {}},
        "metrics": [{"name": "metric", "params": {}}],
        "callbacks": [
            {"name": "checkpoint_callback", "params": {}},
            {"name": "snapshot_callback", "params": {"save_config": True}},
        ],
        "logging": [
            {"name": "mlflow_logger", "params": {}},
            {"name": "console_file_logger", "params": {}},
        ],
    }


def _config_for_train_without_snapshot():
    cfg = _config_for_train()
    cfg["callbacks"] = [
        {"name": "checkpoint_callback", "params": {}},
    ]
    return cfg


def _config_for_eval():
    return {
        "seed": 321,
        "data": {"name": "dm", "params": {}},
        "model": {"name": "m", "params": {}},
        "train": {"name": "train_cfg", "params": {}},
        "loss": {"name": "loss", "params": {}},
        "optimizer": {"name": "opt", "params": {}},
        "metrics": [{"name": "metric", "params": {}}],
        "callbacks": [{"name": "checkpoint_callback", "params": {}}],
    }


def _patch_config(monkeypatch, cfg):
    monkeypatch.setattr(cli.ExperimentConfig, "from_yaml", classmethod(lambda cls, _: cls(deepcopy(cfg))))


def _patch_configs(monkeypatch, configs):
    monkeypatch.setattr(
        cli.ExperimentConfig,
        "from_yaml",
        classmethod(lambda cls, path: cls(deepcopy(configs[path]))),
    )


def test_cli_train_wires_builders_and_trainer(monkeypatch):
    model = _ModelStub()

    _patch_config(monkeypatch, _config_for_train())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", lambda **_: "run_name")
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(
        cli,
        "build_logger",
        lambda cfg, inject=None, context=None: {"cfg": cfg, "inject": inject, "context": context},
    )
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)

    cli.train(config_path="cfg.yaml")

    assert _TrainerStub.last_init is not None
    assert _TrainerStub.last_init["scheduler"] == "sch"
    assert _TrainerStub.last_fit == ("train_loader", {"val": "val_loader"})


@pytest.mark.parametrize("stage", ["train", "eval"])
def test_cli_builds_top_level_collate_for_train_and_eval(stage):
    config = _config_for_train() if stage == "train" else _config_for_eval()
    config["collate"] = {"name": "multimodal_sequence_collate", "params": {}}
    experiment = cli.ExperimentConfig(config)
    context = cli.BuildContext(config=experiment, stage=stage)
    marker = object()
    seen = {}

    def _build_collate(config_section, *, context):
        seen["collate_config"] = config_section
        seen["collate_context"] = context
        return marker

    def _build_datamodule(config_section, *, context, collate_fn=None):
        seen["data_config"] = config_section
        seen["data_context"] = context
        seen["collate_fn"] = collate_fn
        return _DMStub()

    original_build_collate = cli.build_collate
    original_build_datamodule = cli.build_datamodule
    try:
        cli.build_collate = _build_collate
        cli.build_datamodule = _build_datamodule
        datamodule = cli._build_datamodule(experiment, context)
    finally:
        cli.build_collate = original_build_collate
        cli.build_datamodule = original_build_datamodule

    assert datamodule.__class__ is _DMStub
    assert seen["collate_config"] == config["collate"]
    assert seen["data_config"] == config["data"]
    assert seen["collate_context"] is context
    assert seen["data_context"] is context
    assert seen["collate_fn"] is marker


def test_cli_train_uses_config_run_name_as_generated_base_name(monkeypatch):
    model = _ModelStub()
    cfg = _config_for_train()
    cfg["experiment_info"]["params"]["run_name"] = "astats_mlp_ce"
    captured = {}

    def _generate_run_name(**kwargs):
        captured.update(kwargs)
        return "run_name"

    _patch_config(monkeypatch, cfg)
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", _generate_run_name)
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(cli, "build_logger", lambda cfg, inject=None, context=None: None)
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)

    cli.train(config_path="sweep-4713-001.yaml")

    assert captured["config_path"] == "sweep-4713-001.yaml"
    assert captured["base_name"] == "astats_mlp_ce"
    assert captured["model_name"] == "m"


def test_cli_train_works_without_snapshot_callback(monkeypatch):
    model = _ModelStub()

    _patch_config(monkeypatch, _config_for_train_without_snapshot())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", lambda **_: "run_name")
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(
        cli,
        "build_logger",
        lambda cfg, inject=None, context=None: {"cfg": cfg, "inject": inject, "context": context},
    )
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)

    cli.train(config_path="cfg.yaml")

    assert _TrainerStub.last_init is not None
    assert _TrainerStub.last_fit == ("train_loader", {"val": "val_loader"})


def test_cli_train_initializes_console_logger_before_mlflow(monkeypatch):
    model = _ModelStub()
    logger_call_order: list[str] = []

    def _build_logger(cfg, inject=None, context=None):
        logger_call_order.append(cfg["name"])
        return {"name": cfg["name"], "inject": inject, "context": context}

    _patch_config(monkeypatch, _config_for_train())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", lambda **_: "run_name")
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(cli, "build_logger", _build_logger)
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)

    cli.train(config_path="cfg.yaml")

    assert logger_call_order == ["console_file_logger", "mlflow_logger"]
    assert _TrainerStub.last_init is not None
    assert _TrainerStub.last_init["logger"]["name"] == "console_file_logger"
    assert _TrainerStub.last_init["mlflow_logger"]["name"] == "mlflow_logger"


def test_cli_train_creates_logs_dir_before_mlflow_init(monkeypatch, tmp_path):
    model = _ModelStub()
    cfg = _config_for_train()
    cfg["logging"] = [
        {"name": "mlflow_logger", "params": {"tracking_uri": "sqlite:///logs/mlflow.db"}},
        {
            "name": "console_file_logger",
            "params": {
                "log_path": "logs",
                "log_file": "train.log",
                "console_level": "INFO",
                "file_level": "INFO",
            },
        },
    ]

    original_build_logger = cli.build_logger

    def _build_logger_wrapper(logger_cfg, inject=None, context=None):
        if logger_cfg["name"] == "mlflow_logger":
            expected_logs_dir = tmp_path / "logs" / "exp" / "run_name"
            assert expected_logs_dir.exists()
            return {"name": "mlflow_logger", "inject": inject, "context": context}

        return original_build_logger(logger_cfg, inject=inject, context=context)

    monkeypatch.chdir(tmp_path)
    _patch_config(monkeypatch, cfg)
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", lambda **_: "run_name")
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(cli, "build_logger", _build_logger_wrapper)
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)

    cli.train(config_path="cfg.yaml")

    assert (tmp_path / "logs" / "exp" / "run_name").exists()


def test_cli_train_build_context_flows_across_build_chain(monkeypatch):
    model = _ModelContextStub()
    dm = _DMContextStub()
    seen: dict[str, object] = {}

    def _build_model(cfg, *, context=None):
        seen["model_build"] = (
            context.get("data.inferred_dim"),
            context.get("model.hidden_dim"),
            context.stage,
        )
        return model

    def _build_loss(cfg, *, context=None):
        seen["loss_build"] = (
            context.get("data.inferred_dim"),
            context.get("model.hidden_dim"),
            context.stage,
        )
        return "loss"

    def _build_callbacks(cfg, *, context=None):
        seen["callback_build"] = (
            context.get("data.monitor_name"),
            context.get("model.hidden_dim"),
        )
        return ["cb"]

    _patch_config(monkeypatch, _config_for_train())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", lambda **_: "run_name")
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: dm)
    monkeypatch.setattr(cli, "build_model", _build_model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", _build_loss)
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", _build_callbacks)
    monkeypatch.setattr(
        cli,
        "build_logger",
        lambda cfg, inject=None, context=None: {"cfg": cfg, "inject": inject, "context": context},
    )
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)

    cli.train(config_path="cfg.yaml")

    assert seen["model_build"] == (11, None, "train")
    assert seen["loss_build"] == (11, 23, "train")
    assert seen["callback_build"] == ("train/score", 23)


def test_run_train_from_config_returns_sweep_target_result(monkeypatch):
    model = _ModelStub()
    callback = SweepTargetCallback(monitor="val/score", mode="max")
    cfg = _config_for_train()
    cfg["callbacks"] = [{"name": "sweep_target_callback", "params": {"monitor": "val/score", "mode": "max"}}]

    _patch_config(monkeypatch, cfg)
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "generate_run_name", lambda **_: "run_name")
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_scheduler", lambda *args, **kwargs: "sch")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: [callback])
    monkeypatch.setattr(cli, "build_logger", lambda cfg, inject=None, context=None: None)
    monkeypatch.setattr(cli, "Trainer", _CallbackTrainerStub)

    result = cli._run_train_from_config("cfg.yaml")

    assert isinstance(result, cli.TrainRunResult)
    assert result.run_name == "run_name"
    assert result.target_value == 0.8
    assert result.target_epoch == 2


def test_cli_sweep_runs_train_for_parameter_grid(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {
        "parameters": {
            "optimizer.params.lr": [0.001, 0.0001],
            "train.params.epochs": [1, 2],
        }
    }
    calls = []

    def _run_train(config_path, *, config=None, run_name_suffix=None):
        calls.append((config_path, config, run_name_suffix))
        return cli.TrainRunResult(run_name=f"run-{run_name_suffix}")

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(cli, "_run_train_from_config", _run_train)

    cli.sweep(
        base_config="base.yaml",
        sweep_config="sweep.yaml",
        sweep_name="lr-search",
        max_trials=None,
        dry_run=False,
    )

    assert len(calls) == 4
    assert calls[0][2].startswith("lr-search-")
    assert calls[0][2].endswith("-001")
    assert calls[0][1].raw["optimizer"]["params"]["lr"] == 0.001
    assert calls[0][1].raw["train"]["params"]["epochs"] == 1
    assert calls[-1][1].raw["optimizer"]["params"]["lr"] == 0.0001
    assert calls[-1][1].raw["train"]["params"]["epochs"] == 2
    assert not (tmp_path / "sweep_runs").exists()

    sweep_dirs = list((tmp_path / "logs" / "exp" / "_sweeps").glob("lr-search-*"))
    assert len(sweep_dirs) == 1
    sweep_dir = sweep_dirs[0]
    assert (sweep_dir / "base_config.yaml").exists()
    assert (sweep_dir / "sweep_config.yaml").exists()
    assert (sweep_dir / "trial_configs" / f"{calls[0][2]}.yaml").exists()
    assert Path(calls[0][0]).resolve() == (sweep_dir / "trial_configs" / f"{calls[0][2]}.yaml").resolve()

    manifest = yaml.safe_load((sweep_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["sweep_id"] == sweep_dir.name
    assert manifest["sweep_name"] == "lr-search"
    assert manifest["status"] == "completed"
    assert manifest["base_config"] == "base_config.yaml"
    assert manifest["sweep_config"] == "sweep_config.yaml"
    assert "experiment_name" not in manifest
    assert len(manifest["runs"]) == 4
    assert manifest["runs"][0] == {"trial_id": calls[0][2], "run_name": f"run-{calls[0][2]}"}
    assert "trial" not in manifest["runs"][0]
    assert "overrides" not in manifest["runs"][0]


def test_cli_sweep_runs_optuna_trials(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {
        "method": "optuna",
        "n_trials": 3,
        "objective": {"monitor": "val/score", "mode": "max"},
        "parameters": {
            "optimizer.params.lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
            "train.params.epochs": {"type": "int", "low": 1, "high": 3},
            "model.params.activation": {"type": "categorical", "choices": ["relu", "gelu"]},
        },
    }
    fake_optuna = _FakeOptuna()
    calls = []

    def _run_train(config_path, *, config=None, run_name_suffix=None):
        calls.append((config_path, config, run_name_suffix))
        value = float(len(calls))
        return cli.TrainRunResult(
            run_name=f"run-{run_name_suffix}",
            target_value=value,
            target_epoch=len(calls),
        )

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(sweep_utils.OptunaSweep, "_import_optuna", lambda self: fake_optuna)
    monkeypatch.setattr(cli, "_run_train_from_config", _run_train)

    cli.sweep(
        base_config="base.yaml",
        sweep_config="sweep.yaml",
        sweep_name="opt",
        max_trials=2,
        dry_run=False,
    )

    assert fake_optuna.created["direction"] == "maximize"
    assert fake_optuna.created["study_name"].startswith("opt-")
    assert len(calls) == 2
    assert calls[0][1].raw["optimizer"]["params"]["lr"] == 1e-5
    assert calls[0][1].raw["callbacks"][-1]["name"] == "sweep_target_callback"
    assert calls[1][1].raw["optimizer"]["params"]["lr"] == 1e-2
    assert calls[1][1].raw["train"]["params"]["epochs"] == 2
    assert calls[1][1].raw["model"]["params"]["activation"] == "gelu"

    [sweep_dir] = list((tmp_path / "logs" / "exp" / "_sweeps").glob("opt-*"))
    manifest = yaml.safe_load((sweep_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["method"] == "optuna"
    assert manifest["objective"] == {"monitor": "val/score", "mode": "max"}
    assert manifest["n_trials"] == 2
    assert manifest["status"] == "completed"
    assert len(manifest["runs"]) == 2
    assert manifest["runs"][0]["value"] == 1.0
    assert manifest["runs"][0]["overrides"]["optimizer.params.lr"] == 1e-5
    assert manifest["best_trial"]["trial_number"] == 1
    assert manifest["best_trial"]["value"] == 2.0
    assert manifest["best_trial"]["run_name"] == f"run-{calls[1][2]}"


def test_cli_sweep_optuna_dry_run_does_not_import_or_create_artifacts(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {
        "method": "optuna",
        "parameters": {
            "optimizer.params.lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        },
    }

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(
        sweep_utils.OptunaSweep,
        "_import_optuna",
        lambda self: pytest.fail("dry-run should not import optuna"),
    )

    cli.sweep(base_config="base.yaml", sweep_config="sweep.yaml", sweep_name="dry-opt", max_trials=2, dry_run=True)

    assert not (tmp_path / "logs" / "exp" / "_sweeps").exists()


def test_cli_sweep_patches_named_list_sections(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {"trials": [{"callbacks.checkpoint_callback.params.monitor": "val/ccc"}]}
    calls = []

    def _run_train(config_path, *, config=None, run_name_suffix=None):
        calls.append((config_path, config, run_name_suffix))
        return cli.TrainRunResult(run_name=f"run-{run_name_suffix}")

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(cli, "_run_train_from_config", _run_train)

    cli.sweep(
        base_config="base.yaml",
        sweep_config="sweep.yaml",
        sweep_name=None,
        max_trials=None,
        dry_run=False,
    )

    callbacks = calls[0][1].raw["callbacks"]
    checkpoint_cfg = next(item for item in callbacks if item["name"] == "checkpoint_callback")
    assert checkpoint_cfg["params"]["monitor"] == "val/ccc"


def test_cli_sweep_resolves_log_root_after_first_trial_overrides(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    base_cfg["logging"] = [
        {"name": "console_file_logger", "params": {"log_path": "logs"}},
        {"name": "mlflow_logger", "params": {}},
    ]
    sweep_cfg = {"trials": [{"logging.console_file_logger.params.log_path": "lo"}]}

    def _run_train(config_path, *, config=None, run_name_suffix=None):
        return cli.TrainRunResult(run_name=f"run-{run_name_suffix}")

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(cli, "_run_train_from_config", _run_train)

    cli.sweep(
        base_config="base.yaml",
        sweep_config="sweep.yaml",
        sweep_name="root-check",
        max_trials=None,
        dry_run=False,
    )

    assert not (tmp_path / "logs" / "exp" / "_sweeps").exists()
    [sweep_dir] = list((tmp_path / "lo" / "exp" / "_sweeps").glob("root-check-*"))
    trial_cfg = yaml.safe_load(next((sweep_dir / "trial_configs").glob("*.yaml")).read_text(encoding="utf-8"))
    console_logger = next(item for item in trial_cfg["logging"] if item["name"] == "console_file_logger")
    assert console_logger["params"]["log_path"] == "lo"


def test_cli_sweep_creates_distinct_sweep_dirs_for_repeated_runs(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {"trials": [{"train.params.epochs": 1}]}

    def _run_train(config_path, *, config=None, run_name_suffix=None):
        return cli.TrainRunResult(run_name=f"run-{run_name_suffix}")

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(cli, "_run_train_from_config", _run_train)

    cli.sweep(base_config="base.yaml", sweep_config="sweep.yaml", sweep_name="same", max_trials=None, dry_run=False)
    cli.sweep(base_config="base.yaml", sweep_config="sweep.yaml", sweep_name="same", max_trials=None, dry_run=False)

    sweep_dirs = list((tmp_path / "logs" / "exp" / "_sweeps").glob("same-*"))
    assert len(sweep_dirs) == 2
    assert sweep_dirs[0].name != sweep_dirs[1].name


def test_cli_sweep_dry_run_does_not_create_artifacts(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {"trials": [{"train.params.epochs": 1}]}

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})

    cli.sweep(base_config="base.yaml", sweep_config="sweep.yaml", sweep_name="dry", max_trials=None, dry_run=True)

    assert not (tmp_path / "logs" / "exp" / "_sweeps").exists()


def test_cli_sweep_marks_manifest_failed_when_trial_fails(monkeypatch, tmp_path):
    base_cfg = _config_for_train()
    sweep_cfg = {"trials": [{"train.params.epochs": 1}, {"train.params.epochs": 2}]}
    calls = []

    def _run_train(config_path, *, config=None, run_name_suffix=None):
        calls.append(run_name_suffix)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return cli.TrainRunResult(run_name=f"run-{run_name_suffix}")

    monkeypatch.chdir(tmp_path)
    _patch_configs(monkeypatch, {"base.yaml": base_cfg, "sweep.yaml": sweep_cfg})
    monkeypatch.setattr(cli, "_run_train_from_config", _run_train)

    with pytest.raises(RuntimeError, match="boom"):
        cli.sweep(base_config="base.yaml", sweep_config="sweep.yaml", sweep_name="fail", max_trials=None, dry_run=False)

    [sweep_dir] = list((tmp_path / "logs" / "exp" / "_sweeps").glob("fail-*"))
    manifest = yaml.safe_load((sweep_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["finished_at"]
    assert manifest["runs"] == [{"trial_id": calls[0], "run_name": f"run-{calls[0]}"}]


def test_cli_eval_loads_checkpoint_and_calls_evaluate(monkeypatch):
    model = _ModelStub()

    _patch_config(monkeypatch, _config_for_eval())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMEvalStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)
    monkeypatch.setattr(cli.torch, "load", lambda *args, **kwargs: {"model_state_dict": {}})

    cli.eval(
        config_path="cfg_eval.yaml",
        checkpoint_path="ckpt.pt",
        with_features=True,
    )

    assert _TrainerStub.last_init is not None
    assert _TrainerStub.last_init["mlflow_logger"] is None
    assert _TrainerStub.last_init["logger"] is None
    assert _TrainerStub.last_eval is not None
    loaders, with_features, feature_extractor = _TrainerStub.last_eval
    assert set(loaders.keys()) == {"train", "val", "test"}
    assert with_features is True
    assert feature_extractor is None
    assert model.loaded is not None
    _, strict_flag = model.loaded
    assert strict_flag is True


def test_cli_eval_flattens_nested_loader_containers(monkeypatch):
    model = _ModelStub()

    _patch_config(monkeypatch, _config_for_eval())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMNestedStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)
    monkeypatch.setattr(cli.torch, "load", lambda *args, **kwargs: {"model_state_dict": {}})

    cli.eval(
        config_path="cfg_eval.yaml",
        checkpoint_path="ckpt.pt",
        with_features=False,
    )

    assert _TrainerStub.last_eval is not None
    loaders, with_features, feature_extractor = _TrainerStub.last_eval
    assert set(loaders.keys()) == {"train_main", "val0", "val1", "test_a"}
    assert with_features is False
    assert feature_extractor is None


def test_cli_eval_uses_weights_only_when_loading_checkpoint(monkeypatch):
    model = _ModelStub()
    seen_kwargs: dict[str, object] = {}

    def _fake_torch_load(*args, **kwargs):
        seen_kwargs.update(kwargs)
        return {"model_state_dict": {}}

    _patch_config(monkeypatch, _config_for_eval())
    monkeypatch.setattr(cli, "define_seed", lambda _: None)
    monkeypatch.setattr(cli, "build_datamodule", lambda *args, **kwargs: _DMEvalStub())
    monkeypatch.setattr(cli, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(cli, "build_train_config", lambda _: _TrainCfg())
    monkeypatch.setattr(cli, "build_loss", lambda *args, **kwargs: "loss")
    monkeypatch.setattr(cli, "build_metrics", lambda *args, **kwargs: ["metric"])
    monkeypatch.setattr(cli, "build_optimizer", lambda *args, **kwargs: "opt")
    monkeypatch.setattr(cli, "build_callbacks", lambda *args, **kwargs: ["cb"])
    monkeypatch.setattr(cli, "Trainer", _TrainerStub)
    monkeypatch.setattr(cli.torch, "load", _fake_torch_load)

    cli.eval(
        config_path="cfg_eval.yaml",
        checkpoint_path="ckpt.pt",
        with_features=False,
    )

    assert seen_kwargs.get("weights_only") is True


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cli_inference_builds_pipeline_and_runs(monkeypatch, tmp_path, capsys, device):
    seen: dict[str, object] = {}
    input_path = tmp_path / "video.mp4"
    input_path.write_bytes(b"")

    class _PipelineStub:
        name = "demo_inference"

        def run(self, ctx):
            seen["ctx"] = ctx
            return ctx

    monkeypatch.setattr(
        cli.InferenceConfig,
        "from_yaml",
        classmethod(lambda cls, _: cls({"pipeline": {"name": "demo_inference"}, "steps": []})),
    )
    monkeypatch.setattr(cli, "build_inference_pipeline", lambda cfg: _PipelineStub())
    monkeypatch.setattr(cli.torch.backends.mps, "is_available", lambda: True)

    output_path = tmp_path / "out.json"
    work_dir = tmp_path / "work"
    cli.inference(
        input_path=str(input_path),
        output_path=str(output_path),
        config_path="inference.yaml",
        device=device,
        work_dir=str(work_dir),
    )

    ctx = seen["ctx"]
    assert ctx.input_path == input_path
    assert ctx.work_dir == work_dir
    assert ctx.device == device
    assert ctx.config["steps"][-1] == {
        "name": "write_json_predictions_step",
        "params": {"output_path": str(output_path)},
    }
    assert "Step 'write_json_predictions_step' not found; creating one" in capsys.readouterr().out


def test_cli_inference_reports_unavailable_mps(tmp_path, monkeypatch, capsys):
    input_path = tmp_path / "input.mp4"
    input_path.touch()
    config_path = tmp_path / "inference.yaml"
    config_path.write_text("steps: []\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    monkeypatch.setattr(cli.torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(typer.Exit) as error:
        cli.inference(
            input_path=str(input_path),
            output_path=None,
            config_path=str(config_path),
            device="mps",
            work_dir=str(work_dir),
        )

    assert error.value.exit_code == 1
    assert "MPS is not available" in capsys.readouterr().err
    assert not work_dir.exists()


def test_cli_inference_overrides_write_json_path(monkeypatch, tmp_path, capsys):
    seen: dict[str, object] = {}
    input_path = tmp_path / "video.mp4"
    input_path.write_bytes(b"")

    class _PipelineStub:
        name = "demo_inference"

        def run(self, ctx):
            seen["ctx"] = ctx
            return ctx

    monkeypatch.setattr(
        cli.InferenceConfig,
        "from_yaml",
        classmethod(
            lambda cls, _: cls(
                {
                    "pipeline": {"name": "demo_inference"},
                    "steps": [{"name": "write_json_predictions_step", "params": {"output_path": "old.json"}}],
                }
            )
        ),
    )
    monkeypatch.setattr(cli, "build_inference_pipeline", lambda cfg: _PipelineStub())
    monkeypatch.setattr(cli, "resolve_inference_device", lambda _: "cpu")

    output_path = tmp_path / "out.json"
    cli.inference(
        input_path=str(input_path),
        output_path=str(output_path),
        config_path="inference.yaml",
        device="auto",
        work_dir=str(tmp_path / "work"),
    )

    out = capsys.readouterr().out
    assert seen["ctx"].config["steps"] == [
        {"name": "write_json_predictions_step", "params": {"output_path": str(output_path)}}
    ]
    assert "overriding 'old.json'" in out


def test_cli_inference_leaves_config_unchanged_without_output_override(monkeypatch, tmp_path, capsys):
    seen: dict[str, object] = {}
    input_path = tmp_path / "video.mp4"
    input_path.write_bytes(b"")

    class _PipelineStub:
        name = "demo_inference"

        def run(self, ctx):
            seen["ctx"] = ctx
            return ctx

    monkeypatch.setattr(
        cli.InferenceConfig,
        "from_yaml",
        classmethod(
            lambda cls, _: cls(
                {
                    "pipeline": {"name": "demo_inference"},
                    "steps": [{"name": "print_json_predictions_step", "params": {}}],
                }
            )
        ),
    )
    monkeypatch.setattr(cli, "build_inference_pipeline", lambda cfg: _PipelineStub())
    monkeypatch.setattr(cli, "resolve_inference_device", lambda _: "cpu")

    cli.inference(
        input_path=str(input_path),
        output_path=None,
        config_path="inference.yaml",
        device="auto",
        work_dir=str(tmp_path / "work"),
    )

    ctx = seen["ctx"]
    assert ctx.config["steps"] == [{"name": "print_json_predictions_step", "params": {}}]
    assert "creating one" not in capsys.readouterr().out


def test_cli_inference_creates_steps_section_when_missing(monkeypatch, tmp_path, capsys):
    seen: dict[str, object] = {}
    input_path = tmp_path / "video.mp4"
    input_path.write_bytes(b"")

    class _PipelineStub:
        name = "demo_inference"

        def run(self, ctx):
            seen["ctx"] = ctx
            return ctx

    monkeypatch.setattr(
        cli.InferenceConfig,
        "from_yaml",
        classmethod(lambda cls, _: cls({"pipeline": {"name": "demo_inference"}})),
    )
    monkeypatch.setattr(cli, "build_inference_pipeline", lambda cfg: _PipelineStub())
    monkeypatch.setattr(cli, "resolve_inference_device", lambda _: "cpu")

    output_path = tmp_path / "out.json"
    cli.inference(
        input_path=str(input_path),
        output_path=str(output_path),
        config_path="inference.yaml",
        device="auto",
        work_dir=str(tmp_path / "work"),
    )

    assert seen["ctx"].config["steps"] == [
        {"name": "write_json_predictions_step", "params": {"output_path": str(output_path)}}
    ]
    assert "Step 'write_json_predictions_step' not found; creating one" in capsys.readouterr().out


def test_cli_inference_rejects_output_autocreate_in_parallel_mode(monkeypatch, tmp_path, capsys):
    input_path = tmp_path / "video.mp4"
    input_path.write_bytes(b"")
    build_called = False

    def _build_inference_pipeline(_cfg):
        nonlocal build_called
        build_called = True
        raise AssertionError("build_inference_pipeline should not be called")

    monkeypatch.setattr(
        cli.InferenceConfig,
        "from_yaml",
        classmethod(lambda cls, _: cls({"pipeline": {"name": "demo_inference", "parallel": True}, "steps": []})),
    )
    monkeypatch.setattr(cli, "build_inference_pipeline", _build_inference_pipeline)

    with pytest.raises(typer.Exit) as exc_info:
        cli.inference(
            input_path=str(input_path),
            output_path=str(tmp_path / "out.json"),
            config_path="inference.yaml",
            device="auto",
            work_dir=str(tmp_path / "work"),
        )

    assert exc_info.value.exit_code == 1
    assert build_called is False
    out = capsys.readouterr().out
    assert "--output/-o cannot auto-create 'write_json_predictions_step'" in out
    assert "'pipeline.parallel: true' is enabled" in out


def test_cli_inference_creates_temp_work_dir_when_missing(monkeypatch, tmp_path, capsys):
    seen: dict[str, object] = {}
    input_path = tmp_path / "video.mp4"
    input_path.write_bytes(b"")

    class _PipelineStub:
        name = "demo_inference"

        def run(self, ctx):
            seen["ctx"] = ctx
            return ctx

    generated_work_dir = tmp_path / "generated-work-dir"
    monkeypatch.setattr(
        cli.InferenceConfig,
        "from_yaml",
        classmethod(lambda cls, _: cls({"pipeline": {"name": "demo_inference"}, "steps": []})),
    )
    monkeypatch.setattr(cli, "build_inference_pipeline", lambda cfg: _PipelineStub())
    monkeypatch.setattr(cli, "resolve_inference_device", lambda _: "cpu")
    monkeypatch.setattr(cli.tempfile, "mkdtemp", lambda prefix: str(generated_work_dir))

    cli.inference(
        input_path=str(input_path),
        output_path=None,
        config_path="inference.yaml",
        device="auto",
        work_dir=None,
    )

    ctx = seen["ctx"]
    assert ctx.work_dir == generated_work_dir
    assert generated_work_dir.exists()
    assert "[inference] Done." in capsys.readouterr().out


class _RegistryStub:
    def __init__(self, items):
        self._items = list(items)

    def keys(self):
        return sorted(self._items)


class _EntryPointStub:
    def __init__(self, name: str, value: str):
        self.name = name
        self.value = value


def _valid_cli_cfg():
    return {
        "seed": 0,
        "experiment_info": {"params": {"experiment_name": "exp"}},
        "data": {"name": "dm", "params": {}},
        "model": {"name": "m", "params": {}},
        "train": {"params": {"epochs": 1}},
        "loss": {"name": "loss", "params": {}},
        "optimizer": {"name": "opt", "params": {}},
        "metrics": [{"name": "metric", "params": {}}],
        "callbacks": [{"name": "cb", "params": {}}],
        "logging": [{"name": "logger", "params": {}}],
    }


def test_validate_config_success(monkeypatch, capsys):
    _patch_config(monkeypatch, _valid_cli_cfg())

    cli.validate_config(config_path="ok.yaml", require_experiment_name=True)
    out = capsys.readouterr().out
    assert "is valid" in out


def test_validate_config_fails_on_missing_experiment_name(monkeypatch, capsys):
    bad = _valid_cli_cfg()
    bad["experiment_info"] = {"params": {}}
    _patch_config(monkeypatch, bad)

    with pytest.raises(typer.Exit) as exc:
        cli.validate_config(config_path="bad.yaml", require_experiment_name=True)

    assert exc.value.exit_code == 1
    out = capsys.readouterr().out
    assert "is invalid" in out
    assert "experiment_info.params.experiment_name" in out


def test_registry_list_filters_by_type(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_available_registries",
        lambda: {
            "models": _RegistryStub(["b_model", "a_model"]),
            "losses": _RegistryStub(["mse_loss"]),
        },
    )

    cli.registry_list(kind="models")
    out = capsys.readouterr().out
    assert "models (2):" in out
    assert "- a_model" in out
    assert "- b_model" in out


def test_registry_list_unknown_type_exits(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_available_registries", lambda: {"models": _RegistryStub(["x"])})

    with pytest.raises(typer.Exit) as exc:
        cli.registry_list(kind="unknown")

    assert exc.value.exit_code == 1
    out = capsys.readouterr().out
    assert "Unknown registry type" in out


def test_plugins_list_prints_discovered_plugins(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_resolve_entrypoint_plugins",
        lambda group: [
            _EntryPointStub("plugin_b", "pkg.b:register"),
            _EntryPointStub("plugin_a", "pkg.a:register"),
        ],
    )

    cli.plugins_list(group="chimera_ml.plugins")
    out = capsys.readouterr().out
    assert "Discovered 2 plugin(s)" in out
    assert "- plugin_a: pkg.a:register" in out
    assert "- plugin_b: pkg.b:register" in out


def test_plugins_list_handles_empty_group(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_resolve_entrypoint_plugins", lambda group: [])

    cli.plugins_list(group="chimera_ml.plugins")
    out = capsys.readouterr().out
    assert "No plugins discovered" in out


def test_doctor_prints_registry_and_plugin_counts(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_available_registries",
        lambda: {"models": _RegistryStub(["m1"]), "losses": _RegistryStub([])},
    )
    monkeypatch.setattr(
        cli,
        "_resolve_entrypoint_plugins",
        lambda group: [_EntryPointStub("p", "pkg:register")],
    )
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)

    cli.doctor(plugin_group="chimera_ml.plugins")
    out = capsys.readouterr().out
    assert "chimera-ml doctor" in out
    assert "registries:" in out
    assert "- models: 1" in out
    assert "plugins/chimera_ml.plugins: 1 discovered" in out


@pytest.mark.parametrize(
    "arguments, expected_paths, expected_options",
    [
        ([], None, {"search_root": "examples", "host": None, "port": None, "share": False}),
        (
            [
                "-c",
                "first.yaml",
                "--config-path",
                "second.yaml",
                "--search-root",
                "local",
                "--host",
                "127.0.0.1",
                "--port",
                "7861",
                "--share",
            ],
            ["first.yaml", "second.yaml"],
            {"search_root": "local", "host": "127.0.0.1", "port": 7861, "share": True},
        ),
    ],
)
def test_studio_cli_preserves_discovery_defaults_and_explicit_options(
    monkeypatch, arguments, expected_paths, expected_options
):
    from typer.testing import CliRunner

    from chimera_ml.studio import app as studio_app

    calls = []
    monkeypatch.setattr(studio_app, "launch_studio", lambda paths, **options: calls.append((paths, options)))
    result = CliRunner().invoke(cli.app, ["studio", *arguments])
    assert result.exit_code == 0, result.output
    assert calls == [(expected_paths, expected_options)]


def test_cli_registry_list_without_filter_reports_names_and_counts(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_available_registries",
        lambda: {"models": _RegistryStub(["tiny_model"]), "inference_steps": _RegistryStub(["tiny_step"])},
    )
    cli.registry_list(kind=None)
    out = capsys.readouterr().out
    assert "inference_steps (1):\n- tiny_step" in out
    assert "models (1):\n- tiny_model" in out


def test_cli_inference_reports_missing_media_before_building_pipeline(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "inference.yaml"
    cfg.write_text("steps: [{name: print_json_predictions_step}]")
    monkeypatch.setattr(cli, "build_inference_pipeline", lambda *_: pytest.fail("No input file to run"))
    source = tmp_path / "missing.mp4"
    with pytest.raises(typer.Exit) as exc:
        cli.inference(input_path=str(source), config_path=str(cfg), output_path=None, device="cpu", work_dir=None)

    assert exc.value.exit_code == 1
    assert f"File not found: {source}" in capsys.readouterr().out


def test_cli_doctor_reports_cuda_device_count_when_available(monkeypatch, capsys):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(cli.torch.backends.mps, "is_available", lambda: True)
    cli.doctor(plugin_group="chimera_ml.plugins")
    output = capsys.readouterr().out
    assert "cuda_available: True" in output
    assert "cuda_device_count: 2" in output
    assert "mps_available: True" in output
