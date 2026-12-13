"""Session isolation and stale inference completion at the Gradio callback boundary."""

import copy
from threading import Event, Thread, current_thread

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
    assert 'data-phase="complete"' in list(execute("video-a", "first", "cpu", session))[-1][2]
    cleared = reset("video-a", "second", session)
    assert 'data-phase="ready"' in cleared[2]
    assert cleared[3]["interactive"] is True
    assert cleared[0] == app.render_prediction_overview(None)
    assert cleared[1] == app.render_workspace({}, session["waveform"], revision=session["revision"])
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
    release = Event()
    calls = []

    def inference(*args, **kwargs):
        calls.append(args[0])
        assert release.wait(timeout=5)
        return {"overview": "Score: 42", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    reset("video-a", "first", session)
    running = execute("video-a", "first", "cpu", session)
    assert next(running)[3]["interactive"] is False
    try:
        (rejected,) = execute("video-a", "first", "cpu", session)
        assert 'data-phase="previous_run"' in rejected[2]
        assert rejected[3]["interactive"] is False
    finally:
        release.set()

    assert next(running)[3]["interactive"] is True
    assert calls == ["video-a"]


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
    assert set(session) == {"revision", "selection", "waveform", "waveform_path", "waiting_for_run"}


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
    monkeypatch.setattr(
        app,
        "create_demo",
        lambda *args, **kwargs: SimpleNamespace(launch=lambda **kw: launches.append(kw), close=lambda **kw: None),
    )
    monkeypatch.setattr(app, "load_studio_css", lambda: "css")
    monkeypatch.setattr(app, "load_studio_head", lambda: "head")
    app.launch_studio(host=host, port=port)
    expected = {"share": False, "css": "css", "head": "head"}
    if host is not None:
        expected.update(server_name=host, server_port=port)
    assert launches == [expected]


def test_progress_streams_are_isolated_and_discard_pending_updates_on_reset(callbacks, monkeypatch):
    from chimera_ml.inference import InferenceProgress

    reset, execute, first, _ = callbacks
    second = copy.deepcopy(first)
    reset("first-video", "first", first)
    reset("second-video", "first", second)
    releases = {path: Event() for path in ("first-video", "second-video")}

    def replay(input_path, config_path, *, progress_callback, **kwargs):
        progress_callback(InferenceProgress(2, 0, (input_path,)))
        assert releases[input_path].wait(timeout=5)
        progress_callback(InferenceProgress(2, 1, ("late-step",)))
        return {"overview": input_path, "workspace": {}}

    monkeypatch.setattr(app, "run_inference", replay)
    first_run = execute("first-video", "first", "cpu", first)
    next(first_run)
    try:
        progress = next(first_run)
        assert progress[:2] == ({"__type__": "update"},) * 2
        assert "first-video" in progress[2]
        assert progress[3] == {"__type__": "update"}
        (blocked,) = execute("second-video", "first", "cpu", second)
        assert 'data-phase="previous_run"' in blocked[2]
        assert blocked[3]["interactive"] is False
        assert blocked[4]["active"] is True
        changed = reset(None, "first", first)
        assert 'data-phase="previous_run"' in changed[2]
    finally:
        for release in releases.values():
            release.set()

    skipped = ({"__type__": "update"},) * 5
    (stale,) = [update for update in first_run if update != skipped]
    assert 'data-phase="waiting"' in stale[2]
    assert stale[3]["interactive"] is False
    current = list(execute("second-video", "first", "cpu", second))
    assert len(current) == 4 and "second-video" in current[1][2] and "late-step" in current[2][2]
    assert current[3][0] == "second-video"
    assert current[3][3]["interactive"] is True


def test_disconnected_iterator_releases_slot_only_when_worker_exits(callbacks, monkeypatch):
    reset, execute, first, _ = callbacks
    second = copy.deepcopy(first)
    reset("first-video", "first", first)
    reset("second-video", "first", second)
    release = Event()
    workers = []

    def inference(*args, **kwargs):
        workers.append(current_thread())
        assert release.wait(timeout=5)
        return {"overview": "Score: 42", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    running = execute("first-video", "first", "cpu", first)
    next(running)
    closer = Thread(target=running.close)
    closer.start()
    try:
        closer.join(timeout=1)
        assert not closer.is_alive()
        (rejected,) = execute("second-video", "first", "cpu", second)
        assert 'data-phase="previous_run"' in rejected[2]
    finally:
        release.set()
        closer.join(timeout=5)

    (worker,) = workers
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert 'data-phase="complete"' in list(execute("second-video", "first", "cpu", second))[-1][2]


def test_closing_old_iterator_cannot_cancel_new_run_in_same_session(callbacks, monkeypatch):
    reset, execute, session, _ = callbacks
    reset("video", "first", session)
    started, release = Event(), Event()
    runs = []

    def inference(*args, cancel_event, **kwargs):
        runs.append((current_thread(), cancel_event))
        if len(runs) == 2:
            started.set()
            assert release.wait(5)

        return {"overview": "Score: 42", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    previous = execute("video", "first", "cpu", session)
    next(previous)
    runs[0][0].join(5)
    assert not runs[0][0].is_alive()
    current = execute("video", "first", "cpu", session)
    next(current)
    try:
        assert started.wait(5)
        previous.close()
        assert runs[0][1].is_set()
        assert not runs[1][1].is_set()
    finally:
        release.set()

    assert 'data-phase="complete"' in list(current)[-1][2]


def test_studio_defers_pipeline_cleanup_until_active_worker_exits(monkeypatch):
    started, release, closed = Event(), Event(), Event()
    monkeypatch.setattr(app, "discover_tasks", lambda *args, **kwargs: ([("First", "first")], []))
    monkeypatch.setattr(app, "extract_waveform", lambda path: {"peaks": [], "duration": 4, "status": "Ready"})
    monkeypatch.setattr(app.StudioPipeline, "close", lambda self: closed.set())

    def inference(*args, **kwargs):
        started.set()
        assert release.wait(5)
        assert not closed.is_set()
        return {"overview": "Score: 42", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    demo = app.create_demo(["first"])
    functions = {item.fn.__name__: item.fn for item in demo.fns.values() if item.fn}
    session = next(block.value for block in demo.blocks.values() if block.__class__.__name__ == "State")
    functions["reset"]("video", "first", session)
    running = functions["execute"]("video", "first", "cpu", session)
    next(running)
    try:
        assert started.wait(5)
        demo.close()
        assert not closed.is_set()
        running.close()
    finally:
        release.set()

    assert closed.wait(5)


def test_cancellation_keeps_studio_results_unpublished_and_allows_retry(callbacks, monkeypatch):
    reset, execute, session, _ = callbacks
    reset("video", "first", session)

    def cancelled_inference(*args, cancel_event, **kwargs):
        cancel_event.set()
        return {"overview": "Partial results", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", cancelled_inference)
    outcome = list(execute("video", "first", "cpu", session))[-1]
    assert outcome[:2] == ({"__type__": "update"},) * 2
    assert 'data-phase="ready"' in outcome[2]
    assert outcome[3]["interactive"] is True
    assert outcome[4]["active"] is False

    monkeypatch.setattr(app, "run_inference", lambda *args, **kwargs: {"overview": "Final results", "workspace": {}})
    outcome = list(execute("video", "first", "cpu", session))[-1]
    assert outcome[0] == "Final results"
    assert 'data-phase="complete"' in outcome[2]


def test_unavailable_mps_uses_localizable_studio_message(callbacks, monkeypatch):
    from chimera_ml.inference.utils import MPSUnavailableError

    reset, execute, session, _ = callbacks
    reset("video", "first", session)

    def inference(*args, **kwargs):
        raise MPSUnavailableError("MPS is not available on this device.")

    monkeypatch.setattr(app, "run_inference", inference)
    status = list(execute("video", "first", "mps", session))[-1][2]
    assert 'data-i18n="status.mps_unavailable"' in status
    assert "MPS is not available on this device." in status
    assert app.load_studio_locales()["ru"]["status.mps_unavailable"] == "MPS недоступен на этом устройстве."
