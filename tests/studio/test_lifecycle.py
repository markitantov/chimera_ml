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
    monkeypatch.setattr(app, "run_inference", lambda *args, **kwargs: {"overview": "Score: 42", "workspace": {}})
    reset("video-a", "first", session)
    assert list(execute("video-a", "first", "cpu", session))[-1][2].count("Inference complete") == 2
    cleared = reset("video-a", "second", session)
    assert 'data-phase="ready"' in cleared[2]
    assert cleared[3]["interactive"] is True
    assert cleared[0] == app.render_prediction_overview(None)
    assert cleared[1] == app.render_workspace({}, session["waveform"])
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
    selection_updates = []

    def inference(*args, **kwargs):
        selection_updates.append(reset(*replacement, session))
        if fail:
            raise RuntimeError("Old request failed")

        return {"overview": "Score: 42", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    updates = list(execute("video-a", "first", "cpu", session))
    (changed,) = selection_updates
    assert 'data-phase="previous_run"' in changed[2]
    assert changed[3]["interactive"] is False
    assert 'data-phase="running"' in updates[0][2]
    assert updates[-1][:2] == ({"__type__": "update"},) * 2
    assert 'data-phase="ready"' in updates[-1][2]
    assert updates[-1][3]["interactive"] is True
    assert all(item == {"__type__": "update"} for item in next(execute("video-a", "first", "cpu", session)))


@pytest.mark.parametrize("input_path,config_path", [(None, "first"), ("video-a", None), ("video-a", "missing")])
def test_unavailable_selection_cannot_start_inference(callbacks, input_path, config_path):
    reset, execute, session, _ = callbacks
    status = reset(input_path, config_path, session)
    assert status[3]["interactive"] is False
    assert all(item == {"__type__": "update"} for item in next(execute(input_path, config_path, "cpu", session)))


def test_running_session_rejects_duplicate_clicks(callbacks, monkeypatch):
    reset, execute, session, _ = callbacks
    monkeypatch.setattr(app, "run_inference", lambda *args, **kwargs: {"overview": "Score: 42", "workspace": {}})
    reset("video-a", "first", session)
    running = execute("video-a", "first", "cpu", session)
    assert next(running)[3]["interactive"] is False
    assert all(item == {"__type__": "update"} for item in next(execute("video-a", "first", "cpu", session)))
    assert next(running)[3]["interactive"] is True


def test_current_failure_clears_previous_result_without_retaining_artifacts(callbacks, monkeypatch):
    reset, execute, session, _ = callbacks
    reset("video-a", "first", session)

    def fail(*args, **kwargs):
        raise ValueError("bad checkpoint")

    monkeypatch.setattr(app, "run_inference", fail)
    output = list(execute("video-a", "first", "cpu", session))[-1]
    assert "ValueError: bad checkpoint" in output[2]
    assert 'data-phase="error"' in output[2]
    assert output[3]["interactive"] is True
    assert output[0] == app.render_prediction_overview(None)
    assert set(session) == {"revision", "selection", "waveform", "waveform_path", "running"}


def test_late_waveform_cannot_replace_newer_input(callbacks, monkeypatch):
    reset, _, session, _ = callbacks

    def waveform(path):
        session["revision"] += 1
        return {"peaks": [[0, 1, -1, 1]], "duration": 1}

    monkeypatch.setattr(app, "extract_waveform", waveform)
    output = reset("old-video", "first", session)
    assert all(item == {"__type__": "update"} for item in output)
    assert session["waveform"]["peaks"] == []


def test_previous_run_completion_while_new_video_is_preparing(callbacks, monkeypatch):
    reset, execute, session, _ = callbacks
    monkeypatch.setattr(app, "run_inference", lambda *args, **kwargs: {"overview": "Score: 42", "workspace": {}})
    reset("video-a", "first", session)
    running = execute("video-a", "first", "cpu", session)
    next(running)

    def waveform(path):
        completed = next(running)
        assert completed[:2] == ({"__type__": "update"},) * 2
        assert 'data-phase="preparing"' in completed[2]
        assert completed[3]["interactive"] is False
        return {"peaks": [], "duration": 4, "status": "Ready"}

    monkeypatch.setattr(app, "extract_waveform", waveform)
    ready = reset("video-b", "first", session)
    assert 'data-phase="ready"' in ready[2]
    assert ready[3]["interactive"] is True


@pytest.mark.parametrize("host,port", [(None, None), ("127.0.0.1", 7872)])
def test_launch_forwards_explicit_bind_options_without_inventing_defaults(monkeypatch, host, port):
    from types import SimpleNamespace

    launches = []
    monkeypatch.setattr(app, "create_demo", lambda *a, **k: SimpleNamespace(launch=lambda **kw: launches.append(kw)))
    monkeypatch.setattr(app, "load_studio_css", lambda: "css")
    monkeypatch.setattr(app, "load_studio_head", lambda: "head")
    app.launch_studio(host=host, port=port)
    expected = {"share": False, "css": "css", "head": "head"}
    if host is not None:
        expected.update(server_name=host, server_port=port)
    assert launches == [expected]
