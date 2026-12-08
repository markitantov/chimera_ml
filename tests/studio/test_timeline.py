import html
import json
import re

import pytest

from chimera_ml.studio.app import create_demo
from chimera_ml.studio.timeline import load_studio_head, load_studio_locales, load_timeline_js
from chimera_ml.studio.workspace import prepare_workspace, render_workspace


def test_create_demo_registers_browser_sync() -> None:
    pytest.importorskip("gradio")
    demo = create_demo(config_paths=["example.yaml"])
    # State includes a server-side cleanup callback in the unfiltered config.
    serialized = json.dumps(demo.get_config_file(), default=str)
    assert "studio-timeline" in serialized
    assert "currentTime" in serialized
    assert "timeupdate" in load_timeline_js()
    assert "data-studio-workspace" in load_timeline_js()
    components = demo.get_config_file()["components"]
    assert not any(component["type"] in {"code", "json"} for component in components)
    assert "Raw inference artifacts" not in serialized
    assert "Technical data & full XAI artifact" not in serialized


def test_workspace_serialization_preserves_intervals_points_nulls_and_escaping():
    result = {
        "predictions": {
            "windows": [
                {"start": 0.0, "end": 1.0, "<score>": 0.2},
                {"start": 0.5, "end": 1.5, "<score>": 0.8},
                {"start": 2.0, "end": 2.0, "<score>": None},
            ]
        },
        "timeline_duration": 5.0,
    }
    prepared = prepare_workspace(result, {})
    markup = render_workspace(prepared, {})
    assert "<score>" not in markup
    data = json.loads(html.unescape(re.search(r"data-studio-workspace='(.*?)'", markup)[1]))
    assert data == {**prepared, "waveform": {}}
    assert data["duration"] == 5.0
    assert [record["values"]["<score>"] for record in data["predictions"][0]["raw"]] == [0.2, 0.8, None]


def test_plotly_is_loaded_from_optional_local_distribution() -> None:
    pytest.importorskip("plotly")
    head = load_studio_head()
    assert head.startswith("<script>")
    assert "plotly.js" in head
    assert "<script src=" not in head


def test_packaged_languages_share_stable_interface_keys():
    languages = load_studio_locales()
    assert set(languages["en"]) == set(languages["ru"])
    assert languages["en"]["filter.task"] == "Task"
    assert languages["ru"]["filter.task"] == "Задача"
    assert "__STUDIO_LOCALES__" not in load_timeline_js()
