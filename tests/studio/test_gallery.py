"""Sample declarations and media selection use the existing Studio session."""

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from zipfile import Path as ZipPath
from zipfile import ZipFile

import pytest

from chimera_ml.studio import SampleSpec, StudioConfig, app, discovery


@pytest.mark.parametrize("sample_id", ["", " ", "../secret", "a/b", r"a\b", 42])
def test_sample_ids_reject_empty_and_path_like_values(tmp_path, sample_id):
    with pytest.raises(ValueError, match="Sample id"):
        SampleSpec(sample_id, tmp_path / "demo.mp4")


def test_sample_declarations_validate_resources_and_unique_ids(tmp_path):
    sample = SampleSpec("demo", tmp_path / "demo.mp4")
    assert StudioConfig(tmp_path / "inference.yaml", [], []).samples == []
    with pytest.raises(ValueError, match="Duplicate sample id"):
        StudioConfig(tmp_path / "inference.yaml", [], [], samples=[sample, sample])

    with pytest.raises(ValueError, match="local file resources"):
        SampleSpec("network", "https://example.test/clip.mp4")

    with pytest.raises(ValueError, match="SampleSpec"):
        StudioConfig(tmp_path / "inference.yaml", [], [], samples=["demo"])


def test_discovery_accepts_callable_and_keeps_missing_sample_metadata(tmp_path, monkeypatch):
    cfg = tmp_path / "inference.yaml"
    cfg.write_text("steps: [{name: print_json_predictions_step}]")
    sample = SampleSpec("demo", tmp_path / "missing.mp4", tmp_path / "missing.jpg")
    declaration = StudioConfig(cfg, [], [], samples=[sample])
    monkeypatch.setattr(discovery, "entry_points", lambda **kw: [SimpleNamespace(name="demo", load=lambda: factory)])
    called = []

    def factory():
        called.append(True)
        return declaration

    metadata = {}
    choices, diagnostics = discovery.discover_tasks(search_root=tmp_path, metadata=metadata)
    assert choices == [("inference pipeline", str(cfg))]
    assert not diagnostics
    assert called == [True]
    assert metadata[str(cfg)]["samples"] == (sample,)


@pytest.fixture
def gallery_callbacks(tmp_path, monkeypatch):
    gr = pytest.importorskip("gradio")
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    packaged = tmp_path / "samples.zip"
    with ZipFile(packaged, "w") as archive:
        archive.writestr("asset.mp4", b"packaged")

    gr_temp = tmp_path / "cache"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(gr_temp))
    with ZipFile(packaged) as archive:
        packaged_sample = SampleSpec("packaged", ZipPath(archive, "asset.mp4"))

        def discover(*args, metadata, **kwargs):
            metadata.update(
                first={"samples": (SampleSpec("demo", first), SampleSpec("other", second), packaged_sample)},
                second={"samples": (SampleSpec("demo", second), SampleSpec("missing", tmp_path / "missing.mp4"))},
            )
            return [("First", "first"), ("Second", "second")], []

        monkeypatch.setattr(app, "discover_tasks", discover)
        monkeypatch.setattr(app, "which", lambda _: None)
        monkeypatch.setattr(gr.Video, "postprocess", lambda self, path: SimpleNamespace(path=path) if path else None)
        monkeypatch.setattr(app, "extract_waveform", lambda _: {"peaks": [], "duration": 4})
        demo = app.create_demo()
        callbacks = {event.fn.__name__: event.fn for event in demo.fns.values() if event.fn}
        session = next(block.value for block in demo.blocks.values() if isinstance(block, gr.State))
        yield callbacks, session, first, gr
        demo.close()


@pytest.mark.parametrize("replacement", ["sample", "upload", "configuration", "clear"])
def test_sample_selection_drops_stale_copy_and_keeps_sessions_independent(gallery_callbacks, monkeypatch, replacement):
    callbacks, session, first, gr = gallery_callbacks
    select, reset = callbacks["select_sample"], callbacks["reset"]
    reset("uploaded", "first", session)
    other_session = copy.deepcopy(session)
    started, release = Event(), Event()
    copy_file = gr.Video.move_resource_to_block_cache

    def controlled_copy(component, path):
        if path == first:
            started.set()
            assert release.wait(5)

        return copy_file(component, path)

    monkeypatch.setattr(gr.Video, "move_resource_to_block_cache", controlled_copy)

    def invoke(state, order, sample, source="uploaded", config="first"):
        return select(source, config, state, gr.EventData(None, {"sample_id": sample, "order": order}))

    with ThreadPoolExecutor(1) as executor:
        previous = executor.submit(invoke, session, 1, "demo")
        try:
            assert started.wait(5)
            second, _ = invoke(other_session, 1, "other")
            assert Path(second).read_bytes() == b"second"
            if replacement == "sample":
                selected, _ = invoke(session, 2, "other")
                assert selected == second
            else:
                input_path, config = {
                    "upload": ("new-upload", "first"),
                    "configuration": ("uploaded", "second"),
                    "clear": (None, "first"),
                }[replacement]
                reset(input_path, config, session)
        finally:
            release.set()

        assert previous.result(timeout=5) == (gr.skip(), gr.skip())


def test_selection_rejects_unregistered_ids_and_releases_packaged_file(gallery_callbacks, monkeypatch):
    callbacks, session, _, gr = gallery_callbacks
    select, reset = callbacks["select_sample"], callbacks["reset"]
    copy_file = gr.Video.move_resource_to_block_cache
    materialized = []

    def record_copy(component, path):
        materialized.append(path)
        assert path.is_file()
        return copy_file(component, path)

    monkeypatch.setattr(gr.Video, "move_resource_to_block_cache", record_copy)
    event = gr.EventData(None, {"sample_id": "../asset.mp4", "order": 1})
    assert "gallery.load_failed" in select(None, "first", session, event)[1]
    assert not materialized
    chosen, error = select(None, "first", session, gr.EventData(None, {"sample_id": "packaged", "order": 2}))
    assert not error
    assert Path(chosen).read_bytes() == b"packaged"
    assert not materialized[0].exists()
    assert select(None, "first", session, gr.EventData(None, {"sample_id": "demo", "order": 1})) == (
        gr.skip(),
        gr.skip(),
    )
    reset(chosen, "second", session)
    unavailable, error = select(chosen, "second", session, gr.EventData(None, {"sample_id": "missing", "order": 3}))
    assert unavailable == gr.skip()
    assert "gallery.load_failed" in error
    assert session["selection"] == (chosen, "second")


def test_demo_selected_during_inference_uses_the_previous_run_status(gallery_callbacks, monkeypatch):
    callbacks, session, _, gr = gallery_callbacks
    reset = callbacks["reset"]
    reset("working.mp4", "first", session)
    release = Event()

    def inference(*args, **kwargs):
        assert release.wait(timeout=5)
        return {"overview": "", "workspace": {}}

    monkeypatch.setattr(app, "run_inference", inference)
    running = callbacks["execute"]("working.mp4", "first", "cpu", session)
    next(running)
    try:
        selection = gr.EventData(None, {"sample_id": "demo", "order": 1})
        selected, error = callbacks["select_sample"]("working.mp4", "first", session, selection)
        assert not error
        assert session["selection"] == ("working.mp4", "first")
        revision = session["revision"]
        outcomes = reset(selected, "first", session)
        assert session["revision"] == revision + 1
        assert session["selection"] == (selected, "first")
        assert 'data-phase="previous_run"' in outcomes[2]
        assert not outcomes[3]["interactive"]
    finally:
        release.set()
        list(running)


def test_configuration_publishes_gallery_with_the_committed_selection(gallery_callbacks):
    callbacks, session, _, gr = gallery_callbacks
    result = callbacks["reset_gallery"]("uploaded", "second", session)
    assert session["selection"] == ("uploaded", "second")
    assert 'data-studio-sample="missing"' in result[-2]
    assert 'data-studio-sample="other"' not in result[-2]
    assert ".mp4" not in result[-2]
    selection = gr.EventData(None, {"sample_id": "demo", "order": 1})
    source, error = callbacks["select_sample"]("uploaded", "second", session, selection)
    assert not error
    assert Path(source).read_bytes() == b"second"


def test_corrupt_demo_keeps_current_selection_when_validation_fails(gallery_callbacks, monkeypatch):
    from shutil import which

    callbacks, session, _, gr = gallery_callbacks
    if not which("ffprobe"):
        pytest.skip("FFprobe is required to validate a corrupt video.")

    monkeypatch.setattr(app, "which", which)
    callbacks["reset"]("original.mp4", "first", session)
    event = gr.EventData(None, {"sample_id": "demo", "order": 1})
    source, notice = callbacks["select_sample"]("original.mp4", "first", session, event)
    assert source == gr.skip()
    assert "gallery.load_failed" in notice
    assert session["selection"] == ("original.mp4", "first")
    assert "sample_request" not in session


@pytest.mark.parametrize(
    ("name", "content"),
    [("preview.jpg", b""), ("preview.jpg", b"a" * (256 * 1024 + 1)), ("preview.svg", b"<svg/>")],
    ids=["empty", "over-limit", "unsupported-format"],
)
def test_gallery_renders_selectable_button_without_unusable_preview(tmp_path, name, content):
    from chimera_ml.studio.gallery import render_gallery
    from chimera_ml.studio.timeline import load_studio_locales

    preview = tmp_path / name
    preview.write_bytes(content)
    sample = SampleSpec("example", tmp_path / "unused.mp4", preview)
    gallery = render_gallery({"example": sample}, load_studio_locales()["en"])
    assert 'data-studio-sample="example"' in gallery
    assert 'aria-label="Select demo video 1"' in gallery
    assert "<img" not in gallery
    assert "unused.mp4" not in gallery
