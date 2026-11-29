import html
import json
import re

import pytest

from chimera_ml.studio.app import create_demo, timeline_sync_js
from chimera_ml.studio.timeline import build_timeline_html, build_xai_timeline_html, load_studio_head


def test_create_demo_registers_browser_sync() -> None:
    pytest.importorskip("gradio")
    demo = create_demo(config_paths=["example.yaml"])
    # State includes a server-side cleanup callback in the unfiltered config.
    serialized = json.dumps(demo.get_config_file(), default=str)
    assert "studio-timeline" in serialized
    assert "currentTime" in serialized
    assert "timeupdate" in timeline_sync_js()
    assert "data-studio-workspace" in timeline_sync_js()


def test_timeline_preserves_intervals_points_nulls_and_duration() -> None:
    timeline = {
        "fusion": {
            "probability": [
                {"start": 0.0, "end": 1.0, "value": 0.2},
                {"start": 0.5, "end": 1.5, "value": 0.8},
                {"start": 2.0, "end": 2.0, "value": None},
            ]
        },
    }
    markup = build_timeline_html(timeline, duration_sec=5.0)
    assert 'data-start="0.0"' in markup
    assert 'data-end="5.0"' in markup
    assert json.loads(html.unescape(re.search(r"data-series='(.*?)'", markup)[1])) == timeline
    assert "data-studio-cursor" in markup
    assert "Time (s)" in markup


def test_xai_timeline_keeps_signed_values_and_escapes_names() -> None:
    timeline = {"<audio>": {"score": [{"start": 0.0, "end": 1.0, "value": -0.2}]}}
    markup = build_xai_timeline_html(timeline)
    assert "<audio>" not in markup
    assert json.loads(html.unescape(re.search(r"data-series='(.*?)'", markup)[1])) == timeline
    assert "Original model output units" in markup
    assert "data-studio-xai-zero" in markup


def test_empty_series_do_not_fail() -> None:
    assert "No temporal predictions" in build_timeline_html({"fusion": {"score": []}})
    assert "No temporally linked" in build_xai_timeline_html({"audio": {"score": []}})


def test_plotly_is_loaded_from_optional_local_distribution() -> None:
    pytest.importorskip("plotly")
    head = load_studio_head()
    assert head.startswith("<script>")
    assert "plotly.js" in head
    assert "<script src=" not in head
