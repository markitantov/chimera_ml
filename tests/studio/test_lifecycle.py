"""Session isolation and stale inference completion at the Gradio callback boundary."""

import copy

import pytest

from chimera_ml.studio import app

pytest.importorskip("gradio")


@pytest.fixture
def callbacks(monkeypatch):
    waveforms = []

    def waveform(path):
        waveforms.append(path)
        return {"peaks": [], "duration": 4, "status": "Ready"}

    monkeypatch.setattr(app, "extract_waveform", waveform)
    monkeypatch.setattr(app, "discover_tasks", lambda *a, **k: ([("First", "first"), ("Second", "second")], []))
    demo = app.create_demo(["first", "second"])
    functions = {item.fn.__name__: item.fn for item in demo.fns.values() if item.fn}
    state = next(block.value for block in demo.blocks.values() if block.__class__.__name__ == "State")
    yield functions["reset"], functions["execute"], state, waveforms
    demo.close()


def test_reset_clears_all_results_and_reuses_only_current_waveform(callbacks, monkeypatch):
    reset, execute, session, waveforms = callbacks
    other_session = copy.deepcopy(session)
    monkeypatch.setattr(app, "run_inference", lambda *args, **kwargs: {"predictions": {"score": 42}, "artifacts": {}})
    reset("video-a", "first", session)
    assert list(execute("video-a", "first", "cpu", session))[-1][6] == "Inference complete"
    cleared = reset("video-a", "second", session)
    assert cleared[1] is None
    assert cleared[4:7] == ("", "", "Ready")
    assert cleared[0] == app.render_prediction_overview(None)
    assert cleared[3] == app.render_xai_overview(None)
    assert cleared[2] == app.render_workspace({}, session["waveform"])
    assert waveforms == ["video-a"]
    reset("video-b", "second", session)
    reset(None, "second", session)
    assert session["waveform"]["peaks"] == []
    assert waveforms == ["video-a", "video-b"]
    assert other_session["revision"] == 0
    assert other_session["waveform_path"] is None


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("replacement", [("video-b", "first"), ("video-a", "second")])
def test_inflight_results_and_errors_cannot_overwrite_changed_selection(callbacks, monkeypatch, fail, replacement):
    reset, execute, session, _ = callbacks
    reset("video-a", "first", session)

    def inference(*args, **kwargs):
        reset(*replacement, session)
        if fail:
            raise RuntimeError("Old request failed")

        return {"predictions": {"score": 42}, "artifacts": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    updates = list(execute("video-a", "first", "cpu", session))
    assert updates[0][6] == "Running inference…"
    assert all(item == {"__type__": "update"} for item in updates[-1])
    assert all(item == {"__type__": "update"} for item in next(execute("video-a", "first", "cpu", session)))
