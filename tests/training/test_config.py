from pathlib import Path

import pytest

from chimera_ml.core.config import ExperimentConfig, load_yaml
from chimera_ml.training import ExperimentConfig as TrainingExperimentConfig


def test_load_yaml_reads_file(tmp_path: Path):
    p = tmp_path / "cfg.yaml"
    p.write_text("seed: 42\nmodel:\n  name: demo\n", encoding="utf-8")
    data = load_yaml(str(p))
    assert data["seed"] == 42
    assert data["model"]["name"] == "demo"


def test_experiment_config_from_yaml_reads_mapping(tmp_path: Path):
    p = tmp_path / "cfg.yaml"
    p.write_text("seed: 42\nmodel:\n  name: demo\n", encoding="utf-8")
    cfg = ExperimentConfig.from_yaml(str(p))

    assert cfg.get("seed") == 42
    assert cfg.section("model")["name"] == "demo"


def test_experiment_config_from_yaml_rejects_non_mapping(tmp_path: Path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(TypeError, match="YAML mapping"):
        ExperimentConfig.from_yaml(str(path))


def test_experiment_config_serializes_yaml(tmp_path: Path):
    cfg = ExperimentConfig({"seed": 42, "experiment_info": {"params": {"experiment_name": "тест"}}})

    text = cfg.to_yaml_text()
    out = tmp_path / "out.yaml"
    cfg.to_yaml(out)
    loaded = ExperimentConfig.from_yaml(str(out))

    assert text.startswith("seed: 42")
    assert "experiment_name: тест" in text
    assert loaded.get("seed") == 42
    assert loaded.section("experiment_info")["params"]["experiment_name"] == "тест"


def test_experiment_config_section_for_dict_and_list():
    cfg = ExperimentConfig(
        {
            "model": {"name": "m"},
            "logging": [
                {"name": "mlflow_logger", "params": {"tracking_uri": "x"}},
                {"name": "console_file_logger", "params": {"log_path": "logs"}},
            ],
        }
    )

    assert cfg.section("model") == {"name": "m"}
    assert cfg.section("logging", name="mlflow_logger")["name"] == "mlflow_logger"
    assert cfg.section("logging", name="missing") == {}


def test_experiment_config_section_list_without_name_raises():
    cfg = ExperimentConfig({"logging": [{"name": "mlflow_logger"}]})
    with pytest.raises(TypeError):
        cfg.section("logging")


@pytest.mark.parametrize("value", ["invalid", 1, True])
def test_experiment_config_section_rejects_invalid_values(value):
    with pytest.raises(TypeError, match="must be a dict or a list"):
        ExperimentConfig({"section": value}).section("section")


def test_experiment_config_section_handles_none_and_non_mapping_list_items():
    cfg = ExperimentConfig({"empty": None, "items": [None, "invalid", {"name": "ok", "value": 1}]})

    assert cfg.section("empty") == {}
    assert cfg.section("items", name="ok") == {"name": "ok", "value": 1}
    assert cfg.section("items", name="missing") == {}


def test_experiment_config_validate_success():
    cfg = ExperimentConfig(
        {
            "experiment_info": {"params": {"experiment_name": "exp"}},
            "data": {"name": "dm", "params": {}},
            "model": {"name": "m", "params": {}},
            "train": {"params": {"epochs": 1}},
            "loss": {"name": "loss", "params": {}},
            "optimizer": {"name": "opt", "params": {}},
            "metrics": [{"name": "metric", "params": {}}],
        }
    )

    assert cfg.validate(require_experiment_name=True) == []


def test_experiment_config_validate_reports_missing_experiment_name():
    cfg = ExperimentConfig(
        {
            "experiment_info": {"params": {}},
            "data": {"name": "dm", "params": {}},
            "model": {"name": "m", "params": {}},
            "train": {"params": {}},
            "loss": {"name": "loss", "params": {}},
            "optimizer": {"name": "opt", "params": {}},
        }
    )

    assert "`experiment_info.params.experiment_name` is required." in cfg.validate(require_experiment_name=True)


def test_experiment_config_validate_reports_invalid_sections_and_items():
    cfg = ExperimentConfig(
        {
            "data": {"name": "data", "params": []},
            "model": {"params": "invalid"},
            "train": "invalid",
            "loss": {"name": "loss"},
            "optimizer": {"name": "optimizer", "params": None},
            "scheduler": "invalid",
            "metrics": [{"name": "metric"}, None],
            "callbacks": {"name": "callback"},
            "logging": [{"name": ""}, "invalid"],
            "experiment_info": {"params": []},
        }
    )

    errors = cfg.validate()

    assert "Section 'model' must contain non-empty 'name'." in errors
    assert "Section 'model.params' must be a mapping." in errors
    assert "Section 'train' must be a mapping." in errors
    assert "Section 'scheduler' must be a mapping when provided." in errors
    assert "Section 'metrics[1]' must be a mapping." in errors
    assert "Section 'callbacks' must be a list." in errors
    assert "Section 'logging[0]' must contain non-empty 'name'." in errors
    assert "Section 'logging[1]' must be a mapping." in errors
    assert "Section 'experiment_info.params' must be a mapping." in errors


def test_experiment_config_validate_can_skip_experiment_name():
    cfg = ExperimentConfig({"data": {}, "model": {}, "train": {}, "loss": {}, "optimizer": {}})

    assert cfg.validate(require_experiment_name=False) == [
        "Section 'data' must contain non-empty 'name'.",
        "Section 'model' must contain non-empty 'name'.",
        "Section 'loss' must contain non-empty 'name'.",
        "Section 'optimizer' must contain non-empty 'name'.",
    ]


def test_set_at_path_updates_nested_mapping_values():
    raw = {"optimizer": {"params": {"lr": 0.001}}}
    cfg = ExperimentConfig(raw)

    cfg.set_at_path("optimizer.params.lr", 0.0001)

    assert raw["optimizer"]["params"]["lr"] == 0.0001


def test_set_at_path_updates_named_list_entries():
    raw = {
        "callbacks": [
            {"name": "checkpoint_callback", "params": {"monitor": "val/loss"}},
            {"name": "early_stopping_callback", "params": {"patience": 2}},
        ]
    }
    cfg = ExperimentConfig(raw)

    cfg.set_at_path("callbacks.checkpoint_callback.params.run_name", "r1")

    assert raw["callbacks"][0]["params"]["run_name"] == "r1"
    assert "run_name" not in raw["callbacks"][1]["params"]


def test_apply_overrides_updates_named_list_entries():
    raw = {
        "callbacks": [
            {"name": "checkpoint_callback", "params": {"monitor": "val/loss"}},
            {"name": "early_stopping_callback", "params": {"patience": 2}},
        ]
    }
    cfg = ExperimentConfig(raw)

    cfg.apply_overrides({"callbacks.checkpoint_callback.params.monitor": "val/ccc"})

    assert raw["callbacks"][0]["params"]["monitor"] == "val/ccc"
    assert raw["callbacks"][1]["params"]["patience"] == 2


def test_set_at_path_creates_nested_and_named_entries_and_supports_indexes():
    raw = {"callbacks": [{"name": "first", "params": {}}], "values": [1, 2]}
    cfg = ExperimentConfig(raw)

    cfg.set_at_path("new.branch.value", 3)
    cfg.set_at_path("callbacks.second.params.enabled", True)
    cfg.set_at_path("values.1", 4)
    cfg.set_at_path("callbacks.0.params", {"replaced": True})

    assert raw["callbacks"][1]["params"]["enabled"] is True
    assert raw["values"] == [1, 4]
    assert raw["new"] == {"branch": {"value": 3}}


@pytest.mark.parametrize("path", ["", "values.9", "values.0.child"])
def test_set_at_path_rejects_invalid_paths(path):
    cfg = ExperimentConfig({"values": [1]})

    with pytest.raises(ValueError):
        cfg.set_at_path(path, 1)


def test_experiment_config_copy_is_deep_and_list_leaf_override_is_supported():
    cfg = ExperimentConfig({"callbacks": [{"name": "first", "params": {"x": 1}}]})
    copied = cfg.copy()
    copied.set_at_path("callbacks.first", {"name": "replaced"})

    assert cfg.raw["callbacks"][0]["params"]["x"] == 1
    assert copied.raw["callbacks"][0] == {"name": "replaced"}


def test_training_import_experiment_config_is_backward_compatible():
    assert TrainingExperimentConfig is ExperimentConfig


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"scheduler": {}}, "Section 'scheduler' must contain non-empty 'name' when provided."),
        ({"experiment_info": None}, "Section 'experiment_info' must be a mapping."),
    ],
)
def test_experiment_config_validates_scheduler_and_experiment_shapes(overrides, message):
    raw = {
        "data": {"name": "data"},
        "model": {"name": "model"},
        "train": {},
        "loss": {"name": "loss"},
        "optimizer": {"name": "optimizer"},
        "scheduler": {"name": "scheduler"},
        "experiment_info": {"params": {"experiment_name": "demo"}},
    }
    assert ExperimentConfig(raw).validate() == []
    assert ExperimentConfig(raw | overrides).validate() == [message]


def test_named_list_overrides_replace_existing_and_append_new_entries():
    config = ExperimentConfig({"callbacks": [{"name": "first"}, {"name": "second", "params": {"a": 1}}]})
    config.apply_overrides({"callbacks.second": {"name": "second", "params": {"a": 2}}, "callbacks.third": {"a": 3}})
    assert config.section("callbacks", name="first") == {"name": "first"}
    assert config.section("callbacks", name="second")["params"] == {"a": 2}
    assert config.section("callbacks", name="third")["params"] == {"a": 3}
