"""Installed task discovery never invokes inference factories."""

from types import SimpleNamespace

import pytest

from chimera_ml.studio import StudioConfig, TaskSpec, TaskType, discovery


@pytest.fixture
def isolated(monkeypatch):
    monkeypatch.setattr(discovery, "register_all", lambda: None)
    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: [])
    keys = {"prediction", "xai_step"}
    resolved = []

    def get(key):
        if key not in keys:
            raise KeyError(f"Missing registry key: {key}")

        resolved.append(key)
        return lambda: pytest.fail("Discovery must not instantiate steps")

    monkeypatch.setattr(discovery.INFERENCE_STEPS, "get", get)
    return resolved


def test_installed_tasks_and_local_copy_deduplicate(tmp_path, monkeypatch, isolated):
    installed = tmp_path / "packaged.yaml"
    installed.write_text("steps: [{name: xai_step, params: {step: {name: prediction}}}]")
    local = tmp_path / "inference.yaml"
    local.write_text(installed.read_text())
    entry = SimpleNamespace(name="task", load=lambda: ("Readable task", installed))
    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: [entry])
    choices, errors = discovery.discover_tasks(search_root=tmp_path)
    assert choices == [("Readable task", str(installed))]
    assert errors == []
    assert isolated == ["xai_step", "prediction"] * 2


def test_explicit_paths_replace_discovery_preserve_order(tmp_path, monkeypatch, isolated):
    paths = []
    for name in ("second", "first"):
        path = tmp_path / f"{name}.yaml"
        path.write_text(f"pipeline: {{name: {name}}}\nsteps: [{{name: prediction}}]")
        paths.append(str(path))

    monkeypatch.setattr(
        discovery, "entry_points", lambda **kwargs: pytest.fail("Explicit configs must take precedence")
    )
    choices, errors = discovery.discover_tasks(paths, search_root=tmp_path)
    assert [path for _, path in choices] == paths
    assert errors == []
    assert discovery.discover_tasks([], search_root=tmp_path) == ([], [])


def test_optional_metadata_survives_local_deduplication_and_explicit_paths(tmp_path, monkeypatch, isolated):
    installed = tmp_path / "packaged.yaml"
    installed.write_text("steps: [{name: prediction}]")
    local = tmp_path / "inference.yaml"
    local.write_text(installed.read_text())
    tasks = [TaskSpec("score", TaskType.REGRESSION)]
    translations = {"tasks.score": "Оценка", "units.sensor score (a.u.)": "Показание датчика (усл. ед.)"}
    spec = StudioConfig(installed, tasks, [], {"en": {"name": "First"}, "ru": {**translations, "broken": 42}})
    entry = SimpleNamespace(name="first", load=lambda: spec)
    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: [entry])
    for paths, expected in ((None, installed), ([str(local)], local)):
        metadata = {}
        choices, errors = discovery.discover_tasks(paths, search_root=tmp_path, metadata=metadata)
        assert choices == [("First", str(expected))]
        assert errors and "invalid optional Studio translations" in errors[0]
        assert metadata[str(expected)] == {
            "tasks": tasks,
            "modalities": (),
            "translations": {"en": {"name": "First"}, "ru": translations},
        }


@pytest.mark.parametrize(
    "content, message",
    [
        ("steps: [{name: absent}]", "absent"),
        ("steps: [{name: xai_step, params: {step: {name: absent}}}]", "absent"),
        ("steps: []", "No inference steps"),
        ("steps: [42]", "registry name"),
        ("steps: [{name: prediction, params: 42}]", "mapping"),
        ("steps: [{name: prediction}, {name: prediction}]", "duplicate"),
        ("pipeline: {parallel: true}\nsteps: [{name: prediction, after: missing}]", "Unknown step"),
        ("pipeline: {parallel: true}\nsteps: [{name: prediction, after: prediction}]", "cycle"),
        ("[invalid", "parser"),
    ],
)
def test_invalid_configs_are_unavailable_with_diagnostics(tmp_path, isolated, content, message):
    path = tmp_path / "inference.yaml"
    path.write_text(content)
    choices, errors = discovery.discover_tasks(search_root=tmp_path)
    assert choices == []
    assert errors and str(path) in errors[0]
    if message != "parser":
        assert message in errors[0]


def test_broken_entrypoint_does_not_hide_valid_local_task(tmp_path, monkeypatch, isolated):
    def broken():
        raise ImportError("Plugin missing")

    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: [SimpleNamespace(name="broken", load=broken)])
    (tmp_path / "inference.yaml").write_text("pipeline: {name: Local task}\nsteps: [{name: prediction}]")
    choices, errors = discovery.discover_tasks(search_root=tmp_path)
    assert choices[0][0] == "Local task"
    assert errors == ["broken: Plugin missing"]


def test_empty_ui_stays_disabled_after_upload(tmp_path, isolated):
    pytest.importorskip("gradio")
    from chimera_ml.studio.app import create_demo

    demo = create_demo(search_root=tmp_path)
    try:
        config = demo.get_config_file()
        dropdown = next(item["props"] for item in config["components"] if item["type"] == "dropdown")
        button = next(item["props"] for item in config["components"] if item["type"] == "button")
        assert dropdown["choices"] == [("\u2014", "")]
        assert not button["interactive"]
        reset = next(item.fn for item in demo.fns.values() if item.fn and item.fn.__name__ == "reset")
        session = next(block.value for block in demo.blocks.values() if block.__class__.__name__ == "State")
        for source in (None, "examples/oragen/samples/demo/m_21.mp4", None):
            output = reset(source, "", session)
            assert not output[-1]["interactive"]
            assert "No inference tasks installed" in output[-2]
    finally:
        demo.close()


def test_step_labels_use_exact_dag_ids_and_isolate_identical_plugin_configs(tmp_path, monkeypatch, isolated):
    content = """steps:
  - {name: prediction, id: calibrate}
  - {name: prediction, id: forecast}
  - {name: xai_step, params: {step: {name: prediction}}}
"""
    entries = []
    for name in ("first", "second"):
        path = tmp_path / f"{name}.yaml"
        path.write_text(content)
        spec = StudioConfig(
            path,
            tasks=[],
            modalities=[],
            translations={"en": {"name": name, "steps.calibrate": name, "steps.prediction": "Unused nested name"}},
        )
        entries.append(SimpleNamespace(name=name, load=lambda spec=spec: spec))

    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: entries)
    metadata = {}
    choices, errors = discovery.discover_tasks(search_root=tmp_path, metadata=metadata)
    assert len(choices) == 2
    assert len(errors) == 2
    for name, path in choices:
        assert metadata[path]["step_translations"] == {"en": {"steps.calibrate": name}}
        assert metadata[path]["step_names"] == {"calibrate": "prediction", "forecast": "prediction"}


def test_invalid_installed_declarations_are_isolated_from_valid_tasks(tmp_path, monkeypatch, isolated):
    config = tmp_path / "example.yaml"
    config.write_text("steps: [{name: prediction}]")
    specs = {
        "empty-name": (" ", config),
        "wrong-type": object(),
        "valid": StudioConfig(config, [], [], {"en": {"name": "Valid"}, "ru": None}),
    }
    entries = [SimpleNamespace(name=name, load=lambda spec=spec: spec) for name, spec in specs.items()]
    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: entries)

    metadata = {}
    choices, diagnostics = discovery.discover_tasks(search_root=tmp_path, metadata=metadata)
    assert choices == [("Valid", str(config))]
    assert diagnostics == [
        "empty-name: Task display name must be non-empty.",
        "valid: invalid optional Studio translations; using available labels.",
        "wrong-type: Expected StudioConfig or an (inference name, YAML path) pair.",
    ]
    assert metadata[str(config)]["translations"] == {"en": {"name": "Valid"}}


def test_repeated_discovery_of_same_resource_does_not_duplicate_choices(tmp_path, monkeypatch, isolated):
    path = tmp_path / "inference.yaml"
    path.write_text("steps: [{name: prediction}]")
    entries = [
        SimpleNamespace(name="first", load=lambda: ("First", path)),
        SimpleNamespace(name="second", load=lambda: ("Second", path)),
    ]
    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: entries)
    assert discovery.discover_tasks(search_root=tmp_path, metadata={}) == ([("First", str(path))], [])
