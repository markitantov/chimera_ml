"""Opt-in Playwright acceptance with real media and recorded model artifacts."""

import copy
import json
import math
import os
import re
import subprocess
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Event

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("STUDIO_BROWSER_TESTS") != "1", reason="Opt-in browser acceptance")
TASK_LABELS = {
    "oragen": "Gender recognition and age estimation",
    "affective_states": "Affective States Recognition",
    "ambivalence": "Ambivalence Recognition",
}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    import chimera_ml.studio.app as app
    from chimera_ml.studio.predictions import render_prediction_overview
    from chimera_ml.studio.timeline import load_studio_css, load_studio_head
    from chimera_ml.studio.workspace import prepare_workspace

    fixture_root = Path(__file__).parent / "fixtures" / "real"
    results = {name: json.loads((fixture_root / f"{name}_prediction.json").read_text()) for name in TASK_LABELS}
    # The control tests replay the recorded Ambivalence scores with a portable input clip.
    results["ambivalence"]["input"] = results["oragen"]["input"]
    results["custom_tasks"] = {
        "input": results["oragen"]["input"],
        "predictions": {
            "windows": [{"sample_id": "0", "start": 0, "end": 4, "first": 1.5, "second": -2, "third": 0.1}],
            "output_metadata": {
                "first": {"task": "Custom observation with a long descriptive name", "unit": "normalized"},
                "second": {"task": "Custom observation with a long descriptive name", "unit": "normalized"},
                "third": {"task": "Custom observation with a long descriptive name", "unit": "seconds"},
            },
        },
    }
    results["station"] = json.loads((fixture_root.parent / "station_prediction.json").read_text())
    results["station"]["input"] = results["oragen"]["input"]
    results["station_other"] = results["station"]
    results["station_mixed"] = copy.deepcopy(results["station"])
    station_mixed = results["station_mixed"]
    extra_observation = copy.deepcopy(station_mixed["xai"]["samples"][0])
    extra_observation["sample_id"] = "station-2"
    extra_observation["modalities"]["barometer"]["delta"]["weather.Ready"] = -0.3
    extra_observation["modalities"]["antenna"]["delta"]["weather.Ready"] = -0.4
    station_mixed["xai"]["samples"].append(extra_observation)
    station_mixed["xai_sample_ranges"] = {"station-1": [(0, 4)], "station-2": [(1, 3)]}
    results["station_global"] = copy.deepcopy(results["station"])
    global_station = results["station_global"]
    del global_station["predictions"]["windows"]
    global_station["xai_sample_ranges"] = {"station-1": [(0, 4)]}
    global_station["xai"]["samples"][0]["modalities"].update(
        {f"channel_{index}": {"status": "evaluated", "delta": {"weather.Ready": index / 20}} for index in range(10)}
    )
    results["missing_xai"] = copy.deepcopy(results["oragen"])
    results["missing_xai"]["xai"]["samples"] = results["missing_xai"]["xai"]["samples"][1:]
    results["edge_cases"] = copy.deepcopy(results["oragen"])
    edge = results["edge_cases"]
    edge["predictions"] = {
        "text": "A long transcript & <safe text> · original. " * 80,
        "windows": [
            {"sample_id": "0", "start": 0, "end": 1, "temperature": -4},
            {"sample_id": "1", "start": 2, "end": 3, "temperature": None},
            {"sample_id": "point", "start": 3.5, "end": 3.5, "temperature": 12},
            {"sample_id": "after_gap", "start": 3.75, "end": 4, "temperature": 8},
        ],
        "output_metadata": {
            "temperature": {"task": "Temperature", "label": "Temperature", "unit": "°C", "semantics": "regression"}
        },
    }
    edge["xai"]["samples"][0]["modalities"]["audio"] = {
        "status": "unsupported",
        "reason": "Input unavailable",
        "delta": None,
    }
    edge["xai"]["samples"][1]["modalities"]["audio"] = {
        "status": "already_missing",
        "reason": "No input",
        "delta": None,
    }
    edge["xai_sample_ranges"] = {"0": [[0, 1]], "1": [[2, 3]]}
    temp = tmp_path_factory.mktemp("studio-browser")
    camera_input = temp / "asymmetric-camera.y4m"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=320x240:r=30:d=3",
            "-vf",
            "drawbox=x=160:y=0:w=160:h=240:color=blue:t=fill",
            str(camera_input),
        ],
        check=True,
    )
    orientation_input = temp / "asymmetric-upload.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(camera_input), "-vf", "negate", str(orientation_input)], check=True
    )
    results["oragen"]["camera_input"] = str(camera_input)
    results["oragen"]["orientation_input"] = str(orientation_input)
    long_video = temp / "repeated-source-120s.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            results["oragen"]["input"],
            "-t",
            "120",
            "-vf",
            "scale=160:-2",
            "-r",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(long_video),
        ],
        check=True,
    )
    results["synthetic_stress"] = {
        "input": str(long_video),
        "predictions": {"windows": []},
        "xai": {
            "ablation_policy": "mask",
            "output_metadata": {"0": {"task": "score", "label": "Test score", "unit": "test units"}},
            "samples": [],
        },
    }
    for index in range(2000):
        start = index / 20
        results["synthetic_stress"]["predictions"]["windows"].append(
            {"sample_id": str(index), "start": start, "end": start + 2, "score": math.sin(index / 50) * 5}
        )
        results["synthetic_stress"]["xai"]["samples"].append(
            {
                "sample_id": str(index),
                "baseline": [index / 100],
                "modalities": {
                    "audio": {"status": "evaluated", "delta": [math.sin(index / 50)]},
                    "video": {
                        "status": "unsupported" if index % 13 == 0 else "evaluated",
                        "reason": "Test missing input" if index % 13 == 0 else None,
                        "delta": None if index % 13 == 0 else [-0.5],
                    },
                },
            }
        )

    silent = temp / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", results["oragen"]["input"], "-c:v", "copy", "-an", str(silent)], check=True
    )
    results["silent"] = {**copy.deepcopy(results["oragen"]), "input": str(silent)}
    calls = []
    delayed = {name: Event() for name in ("started", "pulse", "release", "finished")}
    writer = "write_results_after_joining_every_parallel_artifact_producer_and_validating_outputs_step"
    progress_gates = {name: Event() for name in ("checkpoint_primary", "extract_audio_step", writer)}
    from chimera_ml.studio import SampleSpec

    demo_videos = []
    for index, color in enumerate(("red", "blue", "green", "purple", "orange"), 1):
        sample = temp / f"demo-{index}.mp4"
        preview = sample.with_suffix(".jpg")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:s=192x128:r=24:d=4",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={index * 220}:duration=4",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                str(sample),
            ],
            check=True,
        )
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(sample), "-frames:v", "1", str(preview)], check=True)
        demo_videos.append(SampleSpec({1: "shared", 2: "other"}.get(index, f"clip_{index}"), sample, preview))

    results["gallery_one"] = results["oragen"]
    results["gallery_two"] = results["oragen"]
    results["progress"] = copy.deepcopy(results["oragen"])
    results["progress_other"] = results["progress"]
    results["delayed"] = copy.deepcopy(results["oragen"])
    results["delayed_error"] = results["delayed"]
    results["failure"] = results["oragen"]

    cancel_signals = []
    model_loads = []
    cache_gate = Event()
    cache_gate.set()
    cache_signals = []
    from chimera_ml.core.registry import INFERENCE_STEPS

    cache_config = temp / "cache.yaml"
    step_id = f"browser_cached_{temp.name}"
    cache_config.write_text(f"pipeline: {{reuse_pipeline: true}}\nsteps: [{{name: {step_id}}}]\n")
    results[str(cache_config)] = results["oragen"]

    class CachedStep:
        model = None

        def run(self, ctx):
            if self.model is None:
                self.model = object()
                model_loads.append(self.model)

            if not cache_gate.wait(timeout=15):
                raise RuntimeError("Cached test step was not released.")

            ctx.set_artifact("predictions", {"score": 42})
            return ctx

        def release_resources(self):
            self.model = None

    INFERENCE_STEPS.register(step_id)(CachedStep)

    def replay(
        input_path,
        config_path,
        *,
        device,
        tasks=(),
        modalities=(),
        progress_callback=None,
        cancel_event=None,
        pipeline_cache=None,
    ):
        calls.append(config_path)
        if config_path == str(cache_config):
            cache_signals.append(cancel_event)
            return previous(
                input_path,
                config_path,
                device=device,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                pipeline_cache=pipeline_cache,
            )

        if config_path == "failure" and calls.count("failure") == 1:
            raise ValueError("Checkpoint is unavailable. " + "Technical detail. " * 200)

        if config_path in {"delayed", "delayed_error"}:
            from chimera_ml.inference import InferenceCancelledError, InferenceProgress

            cancel_signals.append(cancel_event)
            delayed["started"].set()
            if delayed["pulse"].wait(timeout=3):
                progress_callback(InferenceProgress(2, 1, ("old_session_step",)))

            delayed["release"].wait(timeout=20)
            delayed["finished"].set()
            if config_path == "delayed_error":
                raise ValueError("Failure from the previous session.")

            if cancel_event.is_set():
                raise InferenceCancelledError("Previous run cancelled.")

        if config_path in {"progress", "progress_other"}:
            from chimera_ml.inference import InferenceContext, InferencePipeline
            from chimera_ml.inference.pipeline import InferenceGraphNode

            class ControlledStep:
                def __init__(self, event):
                    self.event = event

                def run(self, ctx):
                    if not self.event.wait(timeout=15):
                        raise RuntimeError("Test step was not released.")

                    return ctx

            pipeline = InferencePipeline(
                [
                    InferenceGraphNode(name, ControlledStep(event), tuple(progress_gates)[:2] if name == writer else ())
                    for name, event in progress_gates.items()
                ],
                parallel_mode=True,
            )
            ctx = InferenceContext(input_path=Path(input_path), work_dir=temp, device=device, config={})
            pipeline.run(ctx, progress_callback=progress_callback)

        result = copy.deepcopy(results[config_path])
        return {
            "overview": render_prediction_overview(result["predictions"]),
            "workspace": prepare_workspace(result, {}, tasks=tasks, modalities=modalities),
        }

    previous = app.run_inference
    app.run_inference = replay
    example_names = {
        "oragen": "oragen",
        "affective_states": "affective_states_recognition",
        "ambivalence": "ambivalence_recognition",
    }
    plugin_metadata = {}
    for key, name in example_names.items():
        module_spec = spec_from_file_location(f"{name}_studio_fixture", f"examples/{name}/src/{name}/plugin.py")
        module = module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        spec = module.get_studio_config()
        plugin_metadata[key] = {
            "tasks": spec.tasks,
            "translations": spec.translations,
            "modalities": tuple(item.id for item in spec.modalities),
        }

    for key in ("silent", "delayed", "delayed_error", "failure", "missing_xai"):
        plugin_metadata[key] = copy.deepcopy(plugin_metadata["oragen"])
        for labels in plugin_metadata[key]["translations"].values():
            labels.pop("name", None)

    plugin_metadata["progress"] = {
        "step_names": {
            "checkpoint_primary": "resolve_checkpoints_step",
            "extract_audio_step": "resolve_checkpoints_step",
        },
        "step_translations": {
            "en": {"steps.extract_audio_step": "Extracting audio"},
            "ru": {"steps.extract_audio_step": "Извлечение аудио"},
        },
    }
    plugin_metadata["progress_other"] = {
        "step_names": plugin_metadata["progress"]["step_names"],
        "step_translations": {
            "en": {
                "steps.checkpoint_primary": "Preparing partner checkpoints",
                "steps.extract_audio_step": "Other source",
            },
            "ru": {"steps.checkpoint_primary": "Подготовка моделей партнёра"},
        },
    }

    plugin_metadata["gallery_one"] = {
        "samples": (*demo_videos, SampleSpec("missing", temp / "missing.mp4", temp / "missing.jpg")),
    }
    corrupt_preview = temp / "corrupt-preview.jpg"
    corrupt_preview.write_bytes(b"not a JPEG")
    plugin_metadata["gallery_two"] = {
        "samples": (SampleSpec("shared", demo_videos[1].video, corrupt_preview),),
    }

    plugin_metadata["station"] = {
        "translations": {
            "ru": {
                "name": "Метеостанция",
                "tasks.weather": "Погода",
                "tasks.sensor": "Датчик",
                "tasks.weather.classes.Ready": "Ясно",
                "tasks.unused": "Лишний перевод",
                "modalities.barometer": "Барометр",
            }
        },
    }
    plugin_metadata["station_mixed"] = plugin_metadata["station"]
    plugin_metadata["station_global"] = plugin_metadata["station"]
    plugin_metadata["station_other"] = {
        "translations": {"ru": {"name": "Другая станция", "tasks.weather": "Прогноз погоды"}},
    }

    def discover(*, metadata):
        metadata.update(plugin_metadata)
        return [("Cached task" if key == str(cache_config) else TASK_LABELS.get(key, key), key) for key in results], []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app, "discover_tasks", discover)
        demo = app.create_demo()
    try:
        _, url, _ = demo.launch(
            server_name="127.0.0.1",
            prevent_thread_lock=True,
            quiet=True,
            css=load_studio_css(),
            head=load_studio_head(),
        )
        yield url, results, calls, delayed, progress_gates, cancel_signals, model_loads, cache_gate, cache_signals
    finally:
        demo.close()
        app.run_inference = previous


@pytest.fixture
def browser_page(workspace):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        # Use full Chromium in headless mode for getUserMedia support.
        browser = playwright.chromium.launch(
            channel="chromium",
            executable_path=os.environ.get("STUDIO_CHROME"),
            args=[
                "--no-sandbox",
                "--use-fake-device-for-media-stream",
                "--use-file-for-fake-video-capture=" + workspace[1]["oragen"]["camera_input"],
            ],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 1100}, reduced_motion="reduce")
        page = context.new_page()
        page.route(
            "**/*", lambda route: route.continue_() if route.request.url.startswith(workspace[0]) else route.abort()
        )
        failed_requests, errors = [], []
        page.on("requestfailed", lambda request: failed_requests.append(request.url))
        page.on("pageerror", lambda error: errors.append(error.stack or f"{error.name}: {error.message}"))
        page.goto(workspace[0])
        page.get_by_role("button", name="Run inference", exact=True).wait_for()
        yield page
        # Gradio 6.15 eagerly requests its optional trimmer from unpkg, even when
        # unused. No network is allowed; only that confirmed upstream error is exempt.
        trimmer_errors = [
            error
            for error in errors
            if error.startswith("TypeError: Failed to fetch\n")
            and f"{workspace[0]}assets/Video-" in error.splitlines()[1]
            and f"{workspace[0]}assets/VideoPreview-" in error
        ]
        assert len(trimmer_errors) <= failed_requests.count(
            "https://unpkg.com/@ffmpeg/core@0.12.4/dist/esm/ffmpeg-core.js"
        )
        assert [error for error in errors if error not in trimmer_errors] == []
        browser.close()


def capture(page, name):
    """Store actual browser images for visual review and CI artifacts."""
    folder = Path(os.environ.get("STUDIO_SCREENSHOTS", "artifacts/studio-screenshots")) / "unified"
    folder.mkdir(parents=True, exist_ok=True)
    page.wait_for_timeout(250)
    page.screenshot(path=str(folder / f"{name}.png"), full_page=True, animations="disabled")


def show_screen(page, screen):
    """Navigate the mounted workspace and wait for its track to settle."""
    stage = page.locator(".studio-viewport-stage[data-screen]")
    stage.wait_for()
    if stage.get_attribute("data-screen") != screen:
        page.locator(f'[data-studio-section="{screen}"]').click()

    page.wait_for_function(
        """screen => {
          const stage = document.querySelector('.studio-viewport-stage');
          const target = document.querySelector('#studio-screen-' + screen);
          return stage.dataset.screen === screen && !target.inert &&
            Math.abs(target.getBoundingClientRect().top - stage.getBoundingClientRect().top) < 1;
        }""",
        arg=screen,
    )


def replay_result(page, workspace, name):
    """Upload real media and invoke the existing Gradio event chain once."""
    show_screen(page, "overview")
    selector = page.get_by_label("Inference configuration", exact=True)
    selector.click()
    page.get_by_role("option", name=TASK_LABELS.get(name, name), exact=True).click()
    if page.locator("#studio-video video").count():
        page.locator("#studio-video").get_by_role("button", name="Clear", exact=True).click()
        page.wait_for_function(
            "JSON.parse(document.querySelector('[data-studio-workspace]').dataset.studioWorkspace)"
            ".waveform.peaks.length === 0"
        )

    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1][name]["input"])
    page.wait_for_function("document.querySelector('#studio-video video')?.readyState >= 2")
    page.wait_for_function(
        "JSON.parse(document.querySelector('[data-studio-workspace]').dataset.studioWorkspace).duration > 0"
    )
    page.get_by_role("button", name="Run inference", exact=True).click()
    page.locator("#studio-status").filter(has_text="Inference complete").wait_for(timeout=60000)
    page.wait_for_function(
        "document.querySelectorAll('.js-plotly-plot').length === 2 && "
        "JSON.parse(document.querySelector('[data-studio-workspace]').dataset.studioWorkspace).predictions.length > 0"
    )
    show_screen(page, "analysis")
    page.wait_for_timeout(300)


def assert_aligned(page):
    """Verify absolute cursor pixels and identical ranges across both timelines."""
    page.wait_for_function("""() => {
      const plots = [...document.querySelectorAll('[data-studio-plot]')];
      const positions = plots.map(p => p.parentElement.querySelector('.studio-playhead').getBoundingClientRect().left);
      const ranges = plots.map(p => p._fullLayout.xaxis.range.join(':'));
      return Math.max(...positions) - Math.min(...positions) < 1 && new Set(ranges).size === 1;
    }""")


@pytest.mark.parametrize("name", ["affective_states", "oragen"])
def test_real_media_modes_navigation_and_semantics(browser_page, workspace, name):
    page = browser_page
    capture(page, f"{name}-empty")
    replay_result(page, workspace, name)
    summary = page.locator(".studio-analysis-summary")
    expected = (
        ["Male 98.54%", "22.15 years"] if name == "oragen" else ["Emotion Neutral 94.06%", "Sentiment Neutral 90.95%"]
    )
    assert summary.locator("span").all_text_contents()[:2] == expected
    assert summary.locator("span").last.inner_text().endswith(" fps")
    assert ", " in summary.locator("span").last.inner_text()
    calls = len(workspace[2])
    assert page.locator("[data-studio-mode]").input_value() == "aggregated"
    assert page.locator("#studio-video video").evaluate(
        "v => Math.abs(v.duration-JSON.parse("
        "document.querySelector('[data-studio-workspace]').dataset.studioWorkspace).duration) < .1"
    )
    assert page.locator("[data-studio-waveform]").evaluate("c => c.width > 0 && c.height > 0")
    page.locator("#studio-video video").evaluate("v => {v.currentTime = 2.5}")
    page.wait_for_function("document.querySelector('[data-studio-current-time]').textContent === '2.50 s'")
    assert_aligned(page)
    if name == "oragen":
        assert "98.54%" in page.locator("[data-studio-current-predictions]").inner_text()
        assert "2 active" in page.locator("[data-studio-current-predictions]").inner_text()
        page.locator("[data-studio-output]").select_option("1")
        page.wait_for_function(
            "document.querySelector('[data-studio-current-predictions]').textContent.includes('22.15 years')"
        )
        assert "years" in page.locator("#studio-overview").inner_text()
        page.locator("[data-studio-output]").select_option(label="Gender")
        page.locator("[data-studio-xai-output]").select_option("1")
        page.wait_for_function("document.querySelector('[data-studio-current-xai]').textContent.includes('+1.36')")
        capture(page, "oragen-aggregated-overlap")
        page.locator("[data-studio-output]").select_option(label="Age")
        page.wait_for_function("document.querySelector('#studio-xai-timeline h3').title.includes('pre-sigmoid')")
        assert "years" not in page.locator("#studio-xai-timeline .ytitle").text_content()
    else:
        assert page.locator("[data-studio-output] option").all_text_contents() == ["Emotion", "Sentiment"]
        page.locator("[data-studio-output]").select_option(label="Sentiment")
        assert page.locator("[data-studio-xai-output] option").all_text_contents() == [
            "Negative",
            "Neutral",
            "Positive",
        ]
        page.wait_for_function("document.querySelector('#studio-timeline [data-studio-plot]').data.length === 3")

    if name == "oragen":
        page.locator("[data-studio-mode]").select_option("raw")
    else:
        assert not page.locator("[data-studio-mode]").is_visible()

    page.locator('[data-studio-tab="segments"]').click()
    page.wait_for_function(
        "!document.querySelector('[data-studio-current-predictions]').textContent.includes('No prediction observation')"
    )
    if name == "oragen":
        page.locator('[data-segment-id="id:1"]').click()
        assert page.locator('[data-segment-id="id:1"]').get_attribute("aria-current") == "true"
        assert "22.32 years" in page.locator("[data-studio-current-predictions]").inner_text()
        page.locator('[data-segment-id="id:0"]').click()
        assert page.locator('[data-segment-id="id:0"]').get_attribute("aria-current") == "true"

    capture(page, f"{name}-raw-windows")
    page.locator("#studio-video video").evaluate(
        "v => {v.currentTime = JSON.parse(document.querySelector('[data-studio-workspace]')"
        ".dataset.studioWorkspace).final_boundary - .001}"
    )
    page.wait_for_function(
        "!document.querySelector('[data-studio-current-xai]').textContent.includes('No XAI observation')"
    )
    if name == "oragen":
        page.locator("[data-studio-mode]").select_option("aggregated")

    page.locator('[data-studio-tab="timeline"]').click()
    for chart_id in ("studio-timeline", "studio-xai-timeline"):
        plot = page.locator(f"#{chart_id} [data-studio-plot]")
        plot.scroll_into_view_if_needed()
        point = plot.evaluate(
            "p => ({x:p._fullLayout.xaxis._offset+p._fullLayout.xaxis.d2p(1.25), y:p._fullLayout.yaxis._offset+20})"
        )
        plot.click(position=point)
        page.wait_for_function("Math.abs(document.querySelector('#studio-video video').currentTime - 1.25) < .05")
        assert_aligned(page)

    page.locator("[data-studio-follow]").uncheck()
    before = page.locator("#studio-video video").evaluate("v => v.currentTime")
    plot = page.locator("#studio-timeline [data-studio-plot]")
    plot.scroll_into_view_if_needed()
    bounds = plot.bounding_box()
    points = plot.evaluate("p => [.5,1.5].map(t => p._fullLayout.xaxis._offset+p._fullLayout.xaxis.d2p(t))")
    page.mouse.move(bounds["x"] + points[0], bounds["y"] + 120)
    page.mouse.down()
    page.mouse.move(bounds["x"] + points[1], bounds["y"] + 170, steps=8)
    page.mouse.up()
    page.wait_for_function(
        "document.querySelector('#studio-timeline [data-studio-plot]')._fullLayout.xaxis.range[0] > .4"
    )
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == before
    page.evaluate(
        "Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range':[1,3]})"
    )
    page.wait_for_function(
        "document.querySelector('#studio-xai-timeline [data-studio-plot]')._fullLayout.xaxis.range[0] === 1"
    )
    assert_aligned(page)
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == before
    capture(page, f"{name}-zoomed")
    page.locator('[data-studio-drag="pan"]').click()
    plot.scroll_into_view_if_needed()
    bounds = plot.bounding_box()
    page.mouse.move(bounds["x"] + 300, bounds["y"] + 120)
    page.mouse.down()
    page.mouse.move(bounds["x"] + 360, bounds["y"] + 120, steps=8)
    page.mouse.up()
    page.wait_for_function(
        "document.querySelector('#studio-timeline [data-studio-plot]')._fullLayout.xaxis.range[0] < 1"
    )
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == before
    page.locator('[data-studio-drag="zoom"]').click()
    page.locator("[data-studio-pan]").evaluate("e => {e.value=.5;e.dispatchEvent(new Event('input'))}")
    page.wait_for_timeout(150)
    assert_aligned(page)
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == before
    window = page.locator("[data-studio-range-window]")
    track = page.locator(".studio-range-track")
    duration = page.locator("[data-studio-workspace]").evaluate("e => JSON.parse(e.dataset.studioWorkspace).duration")
    assert window.bounding_box()["width"] / track.bounding_box()["width"] == pytest.approx(2 / duration, abs=0.002)
    bounds = window.bounding_box()
    page.mouse.move(bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2)
    page.mouse.down()
    page.mouse.move(bounds["x"] + bounds["width"] / 2 + 20, bounds["y"] + bounds["height"] / 2, steps=5)
    page.mouse.up()
    page.wait_for_timeout(150)
    assert window.bounding_box()["x"] > bounds["x"]
    assert window.bounding_box()["width"] == pytest.approx(bounds["width"], abs=1)
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == before
    page.locator("[data-studio-reset]").click()
    page.wait_for_timeout(150)
    assert window.bounding_box()["width"] == pytest.approx(track.bounding_box()["width"], abs=1)
    page.locator("[data-studio-waveform]").focus()
    page.keyboard.press("Home")
    page.keyboard.press("ArrowRight")
    page.wait_for_function("document.querySelector('[data-studio-current-time]').textContent === '1.00 s'")
    page.evaluate(
        "Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range':[0,1]})"
    )
    page.locator("#studio-video video").evaluate("v => {v.currentTime=3}")
    page.wait_for_timeout(200)
    assert page.locator("#studio-timeline [data-studio-plot]").evaluate("p => p._fullLayout.xaxis.range") == [0, 1]
    page.locator("[data-studio-follow]").check()
    page.locator("#studio-video video").evaluate("v => {v.currentTime=3.2}")
    page.wait_for_function(
        "document.querySelector('#studio-timeline [data-studio-plot]')._fullLayout.xaxis.range[0] > 2"
    )
    assert_aligned(page)
    page.locator("#studio-video video").evaluate("v => {v.currentTime=.5;v.muted=true;return v.play()}")
    page.wait_for_function("document.querySelector('#studio-video video').currentTime > .8")
    page.locator("#studio-video video").evaluate("v => v.pause()")
    assert_aligned(page)
    page.locator("[data-studio-reset]").click()
    legend = page.locator("#studio-xai-timeline .legendtoggle").first
    legend.click()
    page.wait_for_function(
        "document.querySelector('#studio-xai-timeline [data-studio-plot]').data[0].visible === 'legendonly'"
    )
    legend.click()
    for width, theme in [(1440, "light"), (390, "light"), (1440, "dark"), (390, "dark")]:
        page.set_viewport_size({"width": width, "height": 1100 if width > 400 else 844})
        button = page.locator("[data-studio-theme]")
        if button.get_attribute("title") == ("Dark theme" if theme == "dark" else "Light theme"):
            button.click()

        page.wait_for_timeout(250)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        assert_aligned(page)
        assert page.locator(".js-plotly-plot .legend").count() == 2
        for plot in page.locator("[data-studio-plot]").all():
            assert plot.evaluate("p => p._fullLayout.yaxis._length >= 175")
            assert plot.evaluate(
                "p => p.querySelector('.legend').getBoundingClientRect().bottom <= "
                "p.getBoundingClientRect().top + p._fullLayout.yaxis._offset + 1"
            )

        if name == "affective_states":
            assert page.locator("#studio-timeline [data-studio-plot]").evaluate("p => p._fullLayout.yaxis.range") == [
                0,
                1,
            ]

        capture(page, f"{name}-{width}-{theme}")

    assert len(workspace[2]) == calls


@pytest.mark.parametrize("name", ["oragen", "affective_states", "ambivalence"])
def test_analysis_fits_complete_plot_content_at_desktop_heights(browser_page, workspace, name):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, name)
    task = page.locator("[data-studio-output]")
    assert page.locator("[data-studio-xai-task]").count() == 0
    assert page.locator(".studio-filter-pill").count() == 3
    xai_output = page.locator("[data-studio-xai-output]")
    if name == "oragen":
        task.select_option(label="Age")
        expect(page.locator("[data-studio-xai-output] option")).to_have_text("Age")
        expect(page.locator("#studio-timeline .ytitle")).to_have_text("Age, years")
        expect(page.locator("#studio-xai-timeline h3")).to_have_attribute(
            "title", "Signed delta, pre-sigmoid age score"
        )

    if name == "affective_states":
        task.select_option(label="Sentiment")
        expect(xai_output.locator("option")).to_have_text(["Negative", "Neutral", "Positive"])

    if name == "ambivalence":
        xai_output.select_option(label="Absence")

    names = {
        "oragen": (["Gender", "Age"], ["Пол", "Возраст"]),
        "affective_states": (["Emotion", "Sentiment"], ["Эмоции", "Тональность"]),
        "ambivalence": (["Ambivalence"], ["Амбивалентность"]),
    }
    for width, height in ((1920, 1080), (1366, 768), (1440, 760), (1280, 700)):
        page.set_viewport_size({"width": width, "height": height})
        for language, theme in (("EN", "light"), ("EN", "dark"), ("RU", "dark"), ("RU", "light")):
            language_button = page.locator("[data-studio-language]")
            if language_button.inner_text() != language:
                language_button.click()

            if page.evaluate("document.documentElement.classList.contains('dark')") != (theme == "dark"):
                page.locator("[data-studio-theme]").click()

            page.wait_for_function(
                """() => {
              const stage = document.querySelector('#studio-screen-analysis');
              const header = document.querySelector('.studio-topbar').getBoundingClientRect();
              const footer = document.querySelector('.studio-navigation-footer').getBoundingClientRect();
              const outside = rect => rect.top < header.bottom - 1 || rect.bottom > footer.top + 1 ||
                rect.left < -1 || rect.right > innerWidth + 1;
              const sections = [...stage.querySelectorAll('.studio-chart-section')];
              return stage.scrollHeight <= stage.clientHeight + 1 &&
                document.documentElement.scrollWidth <= innerWidth + 1 &&
                sections.every(section => {
                  const plot = section.querySelector('[data-studio-plot]');
                  const contents = section.querySelectorAll('h3, .xtick text, .ytick text, .ytitle, .xtitle, .legend');
                  const plotRect = plot.getBoundingClientRect();
                  const legend = section.querySelector('.legend');
                  const ytitle = section.querySelector('.ytitle')?.getBoundingClientRect();
                  const clearOfTitle = element => {
                    const rect = element.getBoundingClientRect();
                    return rect.right <= ytitle.left + 1 || rect.left >= ytitle.right - 1 ||
                      rect.bottom <= ytitle.top + 1 || rect.top >= ytitle.bottom - 1;
                  };
                  return contents.length >= 7 && plot._fullLayout?.yaxis._length >= 110 &&
                    plotRect.height >= plot._fullLayout.height - 1 &&
                    !outside(section.getBoundingClientRect()) && !outside(plotRect) &&
                    [...contents].every(e => !outside(e.getBoundingClientRect())) &&
                    ytitle && [...section.querySelectorAll('.ytick text, h3, .legend')].every(clearOfTitle) &&
                    legend?.getBoundingClientRect().bottom <= plotRect.top + plot._fullLayout.yaxis._offset + 1;
                });
            }""",
                timeout=6000,
            )
            translated = language == "RU"
            expect(task.locator("option")).to_have_text(names[name][translated])
            expect(task).to_have_accessible_name("Задача" if translated else "Task")
            if name == "ambivalence":
                page.wait_for_function(
                    """() => {
                  const traces = document.querySelector('#studio-xai-timeline [data-studio-plot]').data;
                  return traces?.length === 4 && new Set(traces.map(trace => trace.line.color)).size === traces.length;
                }""",
                    timeout=6000,
                )

            geometry = page.evaluate("""() => {
              const toolbar = document.querySelector('.studio-workspace-toolbar');
              const pills = [...toolbar.querySelectorAll('.studio-filter-pill:not([hidden])')];
              const items = [toolbar.querySelector('.studio-back'), toolbar.querySelector('.studio-tabs'), ...pills];
              const rects = items.map(el => el.getBoundingClientRect());
              const divider = toolbar.querySelector('.studio-filter-group + .studio-filter-group');
              const dividerRect = divider.getBoundingClientRect();
              const centers = [...rects, dividerRect].map(rect => (rect.top + rect.bottom) / 2);
              const measure = document.createElement('canvas').getContext('2d');
              return {
                spread: Math.max(...centers) - Math.min(...centers),
                separator: parseFloat(getComputedStyle(divider).borderLeftWidth) > 0,
                regularText: [...toolbar.querySelectorAll('button, .studio-filter-pill span')].every(
                  element => getComputedStyle(element).fontWeight === '400'
                ),
                horizontal: pills.every(pill => {
                  const label = pill.querySelector('span').getBoundingClientRect();
                  const select = pill.querySelector('select');
                  const box = select.getBoundingClientRect(), style = getComputedStyle(select);
                  measure.font = style.font;
                  const available = select.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
                  return label.right <= box.left && Math.abs((label.top + label.bottom - box.top - box.bottom) / 2) <= 1
                    && [...select.options].every(option => measure.measureText(option.text).width <= available + 1);
                }),
                overlaps: rects.slice(1).some((rect, i) => rect.left < rects[i].right),
                gapAfterTabs: rects[2].left - rects[1].right
              };
            }""")
            assert geometry["horizontal"] and geometry["separator"], geometry
            assert geometry["regularText"], geometry
            assert not geometry["overlaps"], geometry
            assert geometry["spread"] <= 1, geometry
            assert 0 < geometry["gapAfterTabs"] <= 16, geometry
            if name != "oragen":
                title = "Вероятность, %" if translated else "Probability, %"
                expect(page.locator("#studio-timeline .ytitle")).to_have_text(title)
                assert page.locator("#studio-timeline .ytitle tspan.line").count() == 0
                if width >= 1366:
                    expect(page.locator("#studio-xai-timeline .ytitle")).to_have_text(
                        "Влияние" if translated else "Influence"
                    )

            x_title = "Time, s" if language == "EN" else "Время, \u0441"
            expect(page.locator("#studio-xai-timeline .xtitle")).to_have_text(x_title)
            if name == "oragen":
                unit = "pre-sigmoid age score" if language == "EN" else "оценка возраста до сигмоиды"
                assert unit in page.locator("#studio-xai-timeline h3").get_attribute("title")
                assert "·" not in page.locator("[data-studio-xai-output]").inner_text()

            assert page.locator(".studio-playhead").first.evaluate(
                "e => !e.hidden && getComputedStyle(e, '::before').content === 'none'"
            )

    initial_boxes = [control.bounding_box() for control in page.locator(".studio-filter-pill").all()]
    mode = page.locator("[data-studio-mode]")
    if name == "oragen":
        mode.select_option("raw")
    else:
        expect(mode).to_be_hidden()

    if name == "ambivalence":
        xai_output.select_option(label="Наличие")
        assert task.input_value() == "0"
    assert [control.bounding_box() for control in page.locator(".studio-filter-pill").all()] == initial_boxes
    if name != "ambivalence":
        task.select_option(index=0)
        expect(xai_output.locator("option").first).to_have_text("Женский" if name == "oragen" else "Нейтральная эмоция")
    page.locator('[data-studio-tab="segments"]').click()
    assert "·" not in page.locator("[data-studio-segments]").inner_text()


def test_custom_task_options_keep_long_names_and_disambiguate_duplicates(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "custom_tasks")
    options = page.locator("[data-studio-output] option")
    expect(options).to_have_text(
        [
            "Custom observation with a long descriptive name — First",
            "Custom observation with a long descriptive name — Second",
            "Custom observation with a long descriptive name — Third",
        ]
    )
    page.locator("[data-studio-output]").select_option("1")
    page.wait_for_function("document.querySelector('[data-studio-plot=prediction]').data[0].y.includes(-2)")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")


def test_external_plugin_labels_and_single_task_are_isolated(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "station")
    task = page.locator("[data-studio-output]")
    output = page.locator("[data-studio-xai-output]")
    prediction = page.locator('[data-studio-plot="prediction"]')
    xai = page.locator('[data-studio-plot="xai"]')
    expect(task.locator("option")).to_have_text(["Weather", "Sensor", "Auxiliary reading (XAI only)"])
    expect(output.locator("option")).to_have_count(2)
    original = prediction.evaluate("p => p.data.map(trace => trace.y)")
    output.select_option(index=1)
    page.wait_for_function(
        "document.querySelector('[data-studio-plot=xai]').data[0].y.some(value => Math.abs(value - .7) < 1e-8)"
    )
    assert prediction.evaluate("p => p.data.map(trace => trace.y)") == original
    expect(page.locator("[data-studio-mode]")).to_be_hidden()
    page.locator("[data-studio-follow]").uncheck()
    page.evaluate("Plotly.relayout(document.querySelector('[data-studio-plot=prediction]'), {'xaxis.range':[1,3]})")
    page.locator("video").evaluate("v => {v.currentTime = 2}")
    selected = output.input_value()
    calls = len(workspace[2])
    page.locator("[data-studio-language]").click()
    expect(task.locator("option").first).to_have_text("Погода")
    expect(page.locator("#studio-config input")).to_have_attribute("aria-valuetext", "Метеостанция")
    assert output.input_value() == selected
    assert page.locator("[data-studio-mode]").input_value() == "aggregated"
    assert page.locator("video").evaluate("v => v.currentTime") == pytest.approx(2, abs=0.1)
    assert prediction.evaluate("p => p._fullLayout.xaxis.range") == [1, 3]
    assert set(prediction.evaluate("p => p.data.map(trace => trace.name)")) == {"Ясно", "Audio", "Age"}
    assert "Лишний перевод" not in page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace")
    task.select_option(label="Датчик")
    expect(output).to_be_disabled()
    expect(page.locator("#studio-xai-timeline .studio-chart-empty")).to_be_visible()
    expect(page.locator(".studio-analysis-summary")).to_contain_text("sensor marks")
    task.select_option(label="Auxiliary reading (только XAI)")
    expect(output.locator("option").first).to_contain_text("Raw reading")
    assert prediction.evaluate("p => p.data.length") == 0
    assert xai.evaluate("p => p.data.flatMap(trace => trace.y).some(value => value < 0)")
    assert len(workspace[2]) == calls
    page.locator("[data-studio-language]").click()
    replay_result(page, workspace, "station_other")
    page.locator("[data-studio-language]").click()
    expect(task.locator("option").first).to_have_text("Прогноз погоды")
    assert set(prediction.evaluate("p => p.data.map(trace => trace.name)")) == {"Ready", "Audio", "Age"}
    expect(page.locator("#studio-overview .studio-result-label")).to_contain_text("Ready")
    expect(page.locator("#studio-overview .studio-result-value")).to_contain_text("sensor marks")


def test_single_prediction_interval_with_multiple_xai_intervals_exposes_modes(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "station_mixed")
    theme = page.locator("[data-studio-theme]")
    if page.evaluate("document.documentElement.classList.contains('dark')"):
        theme.click()

    mode = page.locator("[data-studio-mode]")
    expect(mode).to_be_visible()
    expect(mode).to_have_accessible_name("Segments")
    expect(mode).to_have_value("aggregated")
    page.wait_for_function(
        """() => {
            const prediction = document.querySelector('[data-studio-plot=prediction]').data[0];
            const xai = document.querySelector('[data-studio-plot=xai]').data[0];
            return prediction.mode === 'lines' && xai.mode === 'lines'
                && JSON.stringify(xai.x) === '[0,1,1,3,3,4]'
                && xai.y[0] === xai.y[1] && xai.y[2] === xai.y[3] && xai.y[4] === xai.y[5]
                && xai.y[1] !== xai.y[2];
        }"""
    )
    capture(page, "studio-aggregated-light")
    mode.select_option("raw")
    page.wait_for_function(
        """() => {
            const prediction = document.querySelector('[data-studio-plot=prediction]').data[0];
            const xai = document.querySelector('[data-studio-plot=xai]').data[0];
            return prediction.mode === 'lines+markers' && xai.mode === 'lines+markers'
                && JSON.stringify(prediction.x) === '[0,4,null]'
                && JSON.stringify(xai.x) === '[0,4,null,1,3,null]';
        }"""
    )
    capture(page, "studio-raw-light")
    page.locator("[data-studio-language]").focus()
    page.keyboard.press("Shift+Tab")
    expect(theme).to_be_focused()
    expect(theme).to_have_css("outline-color", "rgb(100, 100, 100)")
    expect(theme).to_have_css("outline-style", "solid")
    theme.click()
    page.wait_for_function("document.documentElement.classList.contains('dark')")
    assert theme.evaluate("e => getComputedStyle(e).outlineStyle") == "none"
    page.locator("[data-studio-language]").focus()
    page.keyboard.press("Shift+Tab")
    expect(theme).to_be_focused()
    expect(theme).to_have_css("outline-color", "rgb(186, 186, 186)")
    config = page.locator("#studio-config input")
    config.click()
    assert config.evaluate("e => getComputedStyle(e).outlineStyle") == "none"
    assert config.locator("..").evaluate("e => getComputedStyle(e).boxShadow") == "none"
    config.press("Escape")
    capture(page, "studio-raw-dark")
    mode.select_option("aggregated")
    page.wait_for_function(
        """() => document.querySelector('[data-studio-plot=xai]').data[0].x
            .filter(x => x !== null).join(',') === '0,1,1,3,3,4'"""
    )
    capture(page, "studio-aggregated-dark")


def test_global_plugin_predictions_do_not_create_temporal_segments(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "station_global")
    task = page.locator("[data-studio-output]")
    mode = page.locator("[data-studio-mode]")
    segments = page.locator('[data-studio-tab="segments"]')
    prediction = page.locator('[data-studio-plot="prediction"]')
    expect(task.locator("option")).to_have_text(["Weather", "Sensor", "Auxiliary reading (XAI only)"])
    expect(mode).to_be_hidden()
    assert prediction.evaluate("p => p.data.length") == 0
    page.wait_for_function(
        """() => {
            const traces = document.querySelector('[data-studio-plot=xai]').data;
            return traces?.length === 11 && new Set(traces.map(trace => trace.line.color)).size === traces.length;
        }"""
    )
    expect(segments).to_be_visible()
    segments.click()
    expect(page.locator("[data-segment-id]")).to_have_count(1)
    summary = page.locator("[data-segment-id] span")
    expect(summary).to_have_text(re.compile(r"-?\d+\.\d{2} logits"))
    task.select_option(label="Sensor")
    expect(segments).to_be_hidden()
    expect(page.locator('[data-studio-tab="timeline"]')).to_have_attribute("aria-selected", "true")
    expect(page.locator("[data-studio-xai-output]")).to_be_disabled()
    page.locator("[data-studio-language]").click()
    expect(task.locator("option").first).to_have_text("Погода")
    page.locator("[data-studio-theme]").click()
    task.select_option(label="Погода")
    expect(segments).to_have_text("Сегменты")
    expect(mode).to_be_hidden()


def test_hidden_segments_tab_is_skipped_by_keyboard(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "station_global")
    page.locator("[data-studio-output]").select_option(label="Sensor")
    timeline = page.get_by_role("tab", name="Timeline")
    segments = page.locator('[data-studio-tab="segments"]')
    expect(segments).to_be_hidden()
    segments.evaluate("el => el.addEventListener('click', () => el.dataset.triggered = 'true')")
    timeline.focus()
    for key in ("ArrowRight", "ArrowLeft", "Home", "End"):
        timeline.press(key)
        expect(timeline).to_be_focused()
        expect(timeline).to_have_attribute("aria-selected", "true")

    assert segments.get_attribute("data-triggered") is None


@pytest.mark.parametrize("width,height", [(1920, 1080), (1366, 768)])
def test_desktop_tabs_language_thumbnail_and_navigation_preserve_state(browser_page, workspace, width, height):
    page = browser_page
    page.set_viewport_size({"width": width, "height": height})
    replay_result(page, workspace, "oragen")
    calls = len(workspace[2])
    original = page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace")
    for selector in ("#studio-config", "#studio-device"):
        assert not page.locator(f'{selector} [data-testid="block-info"]').is_visible()

    header_centers = page.evaluate("""() => [
      '#studio-config .container > .wrap', '#studio-device .container > .wrap',
      '#studio-run', '#studio-status p', '[data-studio-theme]', '[data-studio-language]'
    ].map(selector => {
      const rect = document.querySelector(selector).getBoundingClientRect();
      return rect.y + rect.height / 2;
    })""")
    assert max(header_centers) - min(header_centers) <= 1
    assert page.locator("#studio-status p").evaluate(
        "e => {const s=getComputedStyle(e), dot=getComputedStyle(e,'::before'); "
        "return s.justifyContent === 'center' && parseFloat(dot.height) > 0}"
    )
    footer_centers = page.evaluate("""() => ['[data-studio-play]', '.studio-drag-controls',
      '[data-studio-follow]', '[data-studio-reset]'].map(selector => {
      const rect = document.querySelector(selector).getBoundingClientRect(); return rect.y + rect.height / 2;
    })""")
    assert max(footer_centers) - min(footer_centers) <= 1
    dock = page.locator(".studio-dock-inner").bounding_box()
    assert dock["width"] == pytest.approx(width - 40, abs=1)
    assert dock["x"] == pytest.approx(20, abs=1)
    frame = page.locator(".studio-frame").bounding_box()
    assert (frame["width"], frame["height"]) == (108, 64)
    assert page.locator(".studio-dock-controls").evaluate("e => getComputedStyle(e).gap") == "8px"
    assert page.locator("[data-studio-range-window]").bounding_box()["height"] == 4
    assert page.locator("[data-studio-reset] svg").is_visible()
    assert page.locator("#studio-run").inner_text() == "Run inference"
    assert page.locator("video").count() == 1
    show_screen(page, "overview")
    video_box = page.locator("#studio-video").bounding_box()
    overview_box = page.locator(".studio-overview-column").bounding_box()
    assert overview_box["y"] == pytest.approx(video_box["y"], abs=1)
    assert overview_box["height"] == pytest.approx(video_box["height"], abs=1)
    assert overview_box["x"] > video_box["x"] + video_box["width"]
    show_screen(page, "analysis")
    page.locator("[data-studio-mode]").select_option("raw")
    page.locator('[data-studio-tab="segments"]').click()
    page.locator('[data-segment-id="id:1"]').click()
    page.locator("#studio-video video").evaluate("v => {v.currentTime=2.5}")
    page.wait_for_function("document.querySelector('[data-studio-current-time]').textContent === '2.50 s'")
    assert page.locator('[data-segment-id="id:1"]').get_attribute("aria-current") == "true"
    page.locator("[data-studio-follow]").uncheck()
    page.locator('[data-studio-tab="timeline"]').click()
    page.evaluate("Plotly.relayout(document.querySelector('[data-studio-plot]'), {'xaxis.range':[1,3]})")
    assert_aligned(page)
    before = page.locator("#studio-run").bounding_box()
    page.locator("[data-studio-language]").click()
    page.get_by_role("tab", name="Сегменты", exact=True).click()
    page.locator("[data-studio-theme]").click()
    assert page.get_by_role("button", name="Запустить", exact=True).is_visible()
    assert page.locator("[data-studio-mode]").input_value() == "raw"
    assert page.locator('[data-segment-id="id:1"]').get_attribute("aria-current") == "true"
    assert "Сегмент 2" in page.locator("[data-studio-segment-heading]").inner_text()
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == 2.5
    assert not page.locator("[data-studio-follow]").is_checked()
    assert page.locator("#studio-run").bounding_box()["height"] == before["height"]
    assert page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace") == original
    page.wait_for_function(
        "document.querySelector('[data-studio-frame]').getContext('2d').getImageData(64,36,1,1).data[3] === 255"
    )
    capture(page, f"oragen-segments-ru-dark-{width}")
    page.get_by_role("tab", name="Графики", exact=True).click()
    assert page.locator("[data-studio-plot]").first.evaluate("p => p._fullLayout.xaxis.range") == [1, 3]
    capture(page, f"oragen-timeline-ru-dark-{width}")
    page.locator("[data-studio-language]").click()
    page.locator("[data-studio-theme]").click()
    waveform = page.locator("[data-studio-waveform]")
    box = waveform.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.2, box["y"] + 20)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.7, box["y"] + 20, steps=4)
    page.mouse.up()
    duration = page.locator("#studio-video video").evaluate("v => v.duration")
    assert page.locator("#studio-video video").evaluate("v => v.currentTime") == pytest.approx(duration * 0.7, abs=0.05)
    assert page.locator("[data-studio-plot]").first.evaluate("p => p._fullLayout.xaxis.range") == [1, 3]
    assert len(workspace[2]) == calls


def test_pipeline_progress_rotates_and_ignores_stale_revision(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    run = page.locator("#studio-run")
    bar = page.locator(".studio-inference-progress")
    step = page.locator("[data-current-step]")
    show_screen(page, "overview")
    expect(bar).to_be_hidden()
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="progress", exact=True).click()
    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["progress"]["input"])
    expect(run).to_be_enabled()
    preview = page.locator("[data-studio-expanded-frame]")
    page.locator("[data-studio-frame-toggle]").click()
    expect(preview).to_be_visible()
    page.locator("video").evaluate("v => {v.muted = true; v.playbackRate = .25;}")
    page.locator("[data-studio-play]").click()
    gates = workspace[4]
    for event in gates.values():
        event.clear()

    page.emulate_media(reduced_motion="no-preference")
    run.click()
    try:
        expect(bar).to_have_attribute("aria-valuemax", "3")
        expect(bar).to_have_attribute("aria-valuenow", "0")
        expect(step).to_have_text("Resolving checkpoints")
        expect(step).to_be_visible()
        assert step.evaluate("""async element => {
          const style = getComputedStyle(element);
          if (!style.backgroundImage.startsWith('linear-gradient')) return false;
          if (style.animationTimingFunction !== 'linear') return false;
          const before = style.backgroundPosition;
          const shimmer = element.getAnimations()[0];
          await shimmer.ready;
          shimmer.currentTime = 800;
          return getComputedStyle(element).backgroundPosition !== before;
        }""")
        assert bar.evaluate("""async element => {
          if (getComputedStyle(element, '::before').animationName !== 'studio-progress-sweep') return false;
          const before = getComputedStyle(element, '::before').transform;
          await new Promise(resolve => setTimeout(resolve, 120));
          return getComputedStyle(element, '::before').transform !== before
            && getComputedStyle(element, '::after').width === '0px';
        }""")
        header_height = page.locator(".studio-topbar").bounding_box()["height"]
        expect(step).to_have_text("Extracting audio", timeout=3500)
        assert page.locator(".studio-step-enter").evaluate("""element => {
          const animation = element.getAnimations()[0];
          const transform = getComputedStyle(element).transform;
          return animation.effect.getTiming().duration === 640 && transform !== 'none';
        }""")
        assert page.locator(".studio-topbar").bounding_box()["height"] == header_height
        expect(page.locator("#studio-overview-nav")).to_be_hidden()
        page.locator("[data-studio-theme]").click()
        page.locator("[data-studio-language]").click()
        expect(step).to_have_text("Извлечение аудио")
        page.emulate_media(reduced_motion="reduce")
        assert bar.evaluate("e => getComputedStyle(e, '::before').animationName") == "none"
        assert step.evaluate("e => getComputedStyle(e).animationName") == "none"
        assert step.evaluate("e => getComputedStyle(e).color") != "rgba(0, 0, 0, 0)"
        gates["extract_audio_step"].set()
        expect(bar).to_have_attribute("aria-valuenow", "1")
        assert bar.evaluate("e => parseFloat(getComputedStyle(e, '::after').width) / e.clientWidth") == pytest.approx(
            1 / 3, abs=0.005
        )
        expect(step).to_have_text("Загрузка контрольных точек")
        expect(page.locator(".studio-step-exit")).to_have_count(0)
        gates["checkpoint_primary"].set()
        expect(preview).to_be_visible()
        assert page.locator("video").evaluate("v => !v.paused && v.currentTime > .1")
        expect(bar).to_have_attribute("aria-valuenow", "2")
        page.set_viewport_size({"width": 390, "height": 844})
        expect(step).to_have_text("Write results after joining every parallel artifact producer and validating outputs")
        assert step.evaluate("""element => {
          const rect = element.getBoundingClientRect();
          return rect.height > 15 && rect.right <= innerWidth && document.documentElement.scrollWidth <= innerWidth;
        }""")
        page.set_viewport_size({"width": 1440, "height": 1100})
    finally:
        for event in gates.values():
            event.set()

    expect(page.locator("#studio-status")).to_have_attribute("data-phase", "complete")
    expect(bar).to_be_hidden()
    expect(page.locator("#studio-overview-nav")).to_be_visible()
    for event in gates.values():
        event.clear()

    run.click()
    try:
        expect(bar).to_have_attribute("aria-valuemax", "3")
        page.locator("#studio-video").get_by_role("button", name="Очистить", exact=True).click()
        expect(bar).to_be_hidden()
        expect(page.locator("#studio-status")).to_have_attribute("data-phase", "previous_run")
        gates["extract_audio_step"].set()
        expect(run).to_be_disabled()
    finally:
        for event in gates.values():
            event.set()

    expect(page.locator("#studio-status")).to_have_attribute("data-phase", "waiting")
    expect(bar).to_be_hidden()
    expect(page.locator("#studio-overview-nav")).to_be_hidden()


def test_step_localization_is_scoped_to_the_running_configuration(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    run = page.locator("#studio-run")
    step = page.locator("[data-current-step]")
    bar = page.locator(".studio-inference-progress")
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="progress_other", exact=True).click()
    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["progress_other"]["input"])
    expect(run).to_be_enabled()
    gates = workspace[4]
    for event in gates.values():
        event.clear()

    run.click()
    try:
        expect(step).to_have_text("Preparing partner checkpoints")
        expect(bar).to_have_attribute("aria-valuenow", "0")
        expect(page.locator("[data-studio-results-ready]")).to_have_count(0)
        page.locator("[data-studio-language]").click()
        expect(step).to_have_text("Подготовка моделей партнёра")
        expect(bar).to_have_attribute("aria-valuenow", "0")
        gates["checkpoint_primary"].set()
        expect(step).to_have_text("Загрузка контрольных точек")
        capture(page, "step-localization-ru")
        page.locator("#studio-config input").click()
        page.get_by_role("option", name="progress", exact=True).click()
        expect(bar).to_be_hidden()
        expect(run).to_be_disabled()
    finally:
        for event in gates.values():
            event.set()

    expect(run).to_be_enabled()
    expect(step).to_have_count(0)
    for event in gates.values():
        event.clear()

    run.click()
    try:
        expect(step).to_have_text("Загрузка контрольных точек")
        gates["checkpoint_primary"].set()
        expect(step).to_have_text("Извлечение аудио")
        page.locator("[data-studio-language]").click()
        expect(step).to_have_text("Extracting audio")
        capture(page, "step-localization-en")
    finally:
        for event in gates.values():
            event.set()

    expect(bar).to_be_hidden()


def test_gallery_uses_preview_images_and_selects_registered_video(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    media = []
    page.on("request", lambda request: media.append(request.url) if request.resource_type == "media" else None)
    gallery = page.locator(".studio-gallery")
    status = page.locator("#studio-status")
    run = page.locator("#studio-run")
    player = page.locator("#studio-video video[src]")
    calls = len(workspace[2])
    expect(gallery).to_have_count(0)
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="gallery_one", exact=True).click()
    expect(gallery.locator("img")).to_have_count(5)
    page.wait_for_function("[...document.querySelectorAll('.studio-gallery img')].every(i => i.naturalWidth > 0)")
    assert not media
    expect(player).to_have_count(0)
    for number in range(1, 7):
        expect(gallery.get_by_role("button", name=f"Select demo video {number}", exact=True)).to_have_count(1)

    assert all(not text.strip() for text in gallery.locator("button").all_text_contents())
    expect(gallery.locator('button[data-studio-sample="missing"]').locator("img")).to_have_count(0)
    gallery.locator("summary").press("Enter")
    expect(gallery.locator('[data-studio-sample="shared"]')).to_be_hidden()
    gallery.locator("summary").press("Enter")
    capture(page, "demo-gallery-en")
    page.locator("[data-studio-theme]").click()
    page.locator("[data-studio-language]").click()
    expect(gallery.locator("summary")).to_have_text("Демонстрационные видео")
    for number in range(1, 7):
        expect(
            gallery.get_by_role("button", name=f"Выбрать демонстрационное видео {number}", exact=True)
        ).to_have_count(1)

    page.set_viewport_size({"width": 390, "height": 844})
    assert gallery.locator(".studio-gallery-cards").evaluate("e => e.scrollWidth > e.clientWidth")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    page.set_viewport_size({"width": 844, "height": 390})
    gallery.scroll_into_view_if_needed()
    video_box = page.locator("#studio-video").bounding_box()
    gallery_box = page.locator("#studio-gallery").bounding_box()
    assert gallery_box["x"] == pytest.approx(video_box["x"], abs=1)
    assert gallery_box["y"] >= video_box["y"] + video_box["height"]
    page.set_viewport_size({"width": 1440, "height": 1100})
    capture(page, "demo-gallery-ru-dark")
    gallery.get_by_role("button", name="Выбрать демонстрационное видео 1", exact=True).press("Enter")
    expect(player).to_have_attribute("src", re.compile("demo-1.mp4"))
    expect(run).to_be_enabled()
    page.wait_for_function("""() => {
      const host = document.querySelector('[data-studio-workspace]');
      return JSON.parse(host.dataset.studioWorkspace).waveform.peaks.length > 0;
    }""")
    page.locator("[data-studio-play]").click()
    page.wait_for_function("document.querySelector('#studio-video video').currentTime > .15")
    toggle = page.locator("[data-studio-frame-toggle]")
    toggle.press("Enter")
    expect(page.locator("[data-studio-expanded-frame]")).to_be_visible()
    page.keyboard.press("Escape")
    assert len(workspace[2]) == calls
    assert all("demo-2.mp4" not in request for request in media)
    gallery.locator('[data-studio-sample="missing"]').click()
    expect(page.locator("#studio-gallery-notice")).to_contain_text("демонстрационное видео")
    expect(player).to_have_attribute("src", re.compile("demo-1.mp4"))
    expect(run).to_be_enabled()
    run.click()
    expect(status).to_have_attribute("data-phase", "complete")
    expect(page.locator("#studio-overview-nav")).to_be_visible()
    gallery.locator('[data-studio-sample="shared"]').click()
    expect(page.locator("#studio-overview-nav")).to_be_hidden()
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="gallery_two", exact=True).click()
    expect(gallery.locator("[data-studio-sample]")).to_have_count(1)
    page.wait_for_function(
        """() => {
          const image = document.querySelector('.studio-gallery img');
          return image?.complete && image.naturalWidth === 0;
        }"""
    )
    expect(player).to_have_attribute("src", re.compile("demo-1.mp4"))
    gallery.get_by_role("button", name="Выбрать демонстрационное видео 1", exact=True).press("Enter")
    expect(player).to_have_attribute("src", re.compile("demo-2.mp4"))
    expect(run).to_be_enabled()
    assert len(workspace[2]) == calls + 1
    page.get_by_role("button", name="Очистить", exact=True).click()
    expect(player).to_have_count(0)
    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["orientation_input"])
    expect(player).to_have_attribute("src", re.compile("asymmetric-upload.mp4"))
    expect(run).to_be_enabled()
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="gallery_one", exact=True).click()
    expect(gallery.locator("[data-studio-sample]")).to_have_count(6)
    gallery.evaluate("""element => {
      element.querySelector('[data-studio-sample="shared"]').click();
      element.querySelector('[data-studio-sample="other"]').click();
    }""")
    expect(player).to_have_attribute("src", re.compile("demo-2.mp4"))
    expect(run).to_be_enabled()
    for index in (3, 4, 5):
        gallery.locator(f'[data-studio-sample="clip_{index}"]').click()
        expect(player).to_have_attribute("src", re.compile(f"demo-{index}.mp4"))
        expect(run).to_be_enabled()

    page.locator("#studio-config input").click()
    page.get_by_role("option", name="Распознавание амбивалентности", exact=True).click()
    expect(gallery).to_have_count(0)


def test_overview_reveals_current_results_without_remounting_video(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    page.emulate_media(reduced_motion="no-preference")
    overview = page.locator("#studio-screen-overview")
    columns = overview.locator(".studio-main-area")
    video_column = overview.locator(".studio-video-column")
    results = overview.locator(".studio-overview-column")
    action = overview.locator('[data-studio-section="analysis"]')

    def assert_centered():
        expect(results).to_be_hidden()
        expect(action).to_be_hidden()
        video_box, row_box = video_column.bounding_box(), columns.bounding_box()
        assert video_box["x"] + video_box["width"] / 2 == pytest.approx(row_box["x"] + row_box["width"] / 2, abs=1)

    show_screen(page, "overview")
    assert_centered()
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="delayed", exact=True).click()
    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
    run = page.locator("#studio-run")
    expect(page.locator("#studio-status")).to_have_attribute("data-phase", "ready")
    expect(run).to_be_enabled()
    assert_centered()
    control = workspace[3]
    for event in control.values():
        event.clear()

    video = page.locator("#studio-video video")
    video.evaluate("""v => {
      window.stage3OriginalVideo = v;
      v.volume = .4;
      v.playbackRate = .25;
      v.currentTime = .3;
    }""")
    page.locator("[data-studio-play]").click()
    start = video_column.bounding_box()["x"]
    run.click()
    try:
        expect(page.locator("#studio-status")).to_have_attribute("data-phase", "running", timeout=10000)
        assert control["started"].wait(timeout=5)
        assert_centered()
        page.evaluate("""() => {
          const overview = document.querySelector('#studio-screen-overview');
          const video = overview.querySelector('.studio-video-column');
          window.stage3Transitions = [];
          new MutationObserver(() => {
            if (overview.dataset.results === 'true') {
              requestAnimationFrame(() => window.stage3Transitions.push(video.getBoundingClientRect().x));
              setTimeout(() => window.stage3Transitions.push(video.getBoundingClientRect().x), 170);
            }
          }).observe(overview, {attributes:true, attributeFilter:['data-results']});
        }""")
    finally:
        control["release"].set()

    expect(action).to_be_visible()
    page.wait_for_function("stage3Transitions.length === 2")
    video_column.evaluate("el => Promise.all(el.getAnimations().map(anim => anim.finished))")
    finish = video_column.bounding_box()["x"]
    assert finish < page.evaluate("stage3Transitions[1]") < start
    assert finish + video_column.bounding_box()["width"] <= results.bounding_box()["x"]
    assert video.evaluate("v => v === stage3OriginalVideo && !v.paused && v.currentTime > .3 && v.volume === .4")
    assert video.evaluate("v => v.playbackRate === .25")
    control["release"].clear()
    run.click()
    try:
        expect(action).to_be_visible()
        expect(page.locator("#studio-status")).to_contain_text("Preparing inference")
    finally:
        control["release"].set()

    expect(page.locator("#studio-status")).to_contain_text("Inference complete")
    assert page.evaluate("stage3Transitions.length") == 2
    show_screen(page, "analysis")
    page.locator("#studio-config input").click()
    page.get_by_role("option", name=TASK_LABELS["affective_states"], exact=True).click()
    expect(page.locator(".studio-viewport-stage")).to_have_attribute("data-screen", "overview")
    video_column.evaluate("el => Promise.all(el.getAnimations().map(anim => anim.finished))")
    assert_centered()
    assert video.evaluate("v => v === stage3OriginalVideo && !v.paused")


def test_expanded_preview_preserves_pixels_state_and_footer_controls(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "oragen")
    toggle = page.locator("[data-studio-frame-toggle]")
    dialog = page.locator("[data-studio-expanded-frame]")
    canvas = dialog.locator("canvas")
    player = page.locator("#studio-video video")
    page.evaluate("""() => {
      const draw = CanvasRenderingContext2D.prototype.drawImage;
      window.stage3Draws = 0;
      CanvasRenderingContext2D.prototype.drawImage = function(source, ...args) {
        if (this.canvas.matches('[data-studio-expanded-canvas]') && source instanceof HTMLVideoElement) {
          window.stage3Draws++;
        }
        return draw.call(this, source, ...args);
      };
    }""")
    assert page.evaluate("stage3Draws") == 0
    toggle.press("Enter")
    expect(dialog).to_be_visible()
    expect(toggle).to_have_attribute("aria-expanded", "true")
    expect(dialog.get_by_role("button", name="Close frame preview")).to_be_focused()
    assert canvas.evaluate("c => c.width > document.querySelector('[data-studio-frame]').width")
    assert canvas.evaluate("c => c.width <= document.querySelector('video').videoWidth")
    assert canvas.evaluate("c => c.height <= document.querySelector('video').videoHeight")
    stage = page.locator(".studio-viewport-stage").bounding_box()
    box = dialog.bounding_box()
    assert stage["y"] <= box["y"] and box["y"] + box["height"] <= stage["y"] + stage["height"]
    canvas.click()
    expect(dialog).to_be_visible()
    page.locator("[data-studio-language]").click()
    expect(dialog.get_by_role("button", name="Закрыть просмотр кадра")).to_be_visible()
    page.locator("[data-studio-theme]").click()
    expect(dialog).to_be_visible()
    page.locator("[data-studio-play]").click()
    page.wait_for_function("document.querySelector('video').currentTime > .25")
    page.locator("[data-studio-play]").click()
    expect(dialog).to_be_visible()
    before = canvas.evaluate("c => c.toDataURL()")
    rendered_time = page.locator("[data-studio-expanded-time]").inner_text()
    player.evaluate("v => Object.defineProperty(v, 'readyState', {configurable:true,value:1})")
    wave = page.locator("[data-studio-waveform]")
    bounds = wave.bounding_box()
    for fraction in (0.8, 0.15, 0.55):
        wave.click(position={"x": round(bounds["width"] * fraction), "y": round(bounds["height"] / 2)})

    page.set_viewport_size({"width": 390, "height": 844})
    assert canvas.evaluate("c => c.toDataURL()") == before
    assert page.locator("[data-studio-expanded-time]").inner_text() == rendered_time
    player.evaluate("v => {delete v.readyState; v.dispatchEvent(new Event('seeked'))}")
    page.wait_for_function("""() => {
      const v = document.querySelector('video'), c = document.querySelector('[data-studio-expanded-canvas]');
      const expected = document.createElement('canvas');
      expected.width = c.width;
      expected.height = c.height;
      expected.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
      const pixels = expected.getContext('2d').getImageData(0,0,c.width,c.height).data;
      return !v.seeking && c.getContext('2d').getImageData(0,0,c.width,c.height).data.every(
        (pixel, index) => pixel === pixels[index]
      );
    }""")
    assert page.locator("video").count() == 1
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(toggle).to_be_focused()
    before_draws = page.evaluate("stage3Draws")
    wave.click()
    assert page.evaluate("stage3Draws") == before_draws
    toggle.click()
    dialog.get_by_role("button", name="Закрыть просмотр кадра").click()
    expect(dialog).to_be_hidden()
    toggle.click()
    toggle.click()
    expect(dialog).to_be_hidden()
    toggle.click()
    page.mouse.click(4, page.locator(".studio-viewport-stage").bounding_box()["y"] + 4)
    expect(dialog).to_be_hidden()
    toggle.click()
    player.evaluate("v => {v.src = 'data:video/mp4,invalid'; v.dispatchEvent(new Event('emptied'));}")
    expect(dialog).to_be_hidden()
    expect(toggle).to_be_disabled()
    assert canvas.evaluate("c => c.getContext('2d').getImageData(0,0,1,1).data[3]") == 0


def test_frame_preview_transitions_reverse_and_clear_replaced_source(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "oragen")
    page.emulate_media(reduced_motion="no-preference")
    toggle = page.locator("[data-studio-frame-toggle]")
    dialog = page.locator("[data-studio-expanded-frame]")
    panel = page.locator("#studio-frame-preview")
    toggle.press("Enter")
    opening = page.wait_for_function("""() => {
      const panel = document.querySelector('#studio-frame-preview');
      const opacity = Number(getComputedStyle(panel).opacity);
      const scale = new DOMMatrix(getComputedStyle(panel.querySelector('[data-studio-expanded-frame]')).transform).a;
      return opacity > 0 && opacity < 1 && scale > .94 && scale < 1 && {opacity, scale};
    }""").json_value()
    assert opening["opacity"] < 1
    assert panel.evaluate("e => getComputedStyle(e).transitionDuration") == "0.64s"
    page.wait_for_function("getComputedStyle(document.querySelector('#studio-frame-preview')).opacity === '1'")
    close = dialog.get_by_role("button", name="Close frame preview")
    close.press("Escape")
    expect(toggle).to_be_focused()
    expect(toggle).to_have_attribute("aria-expanded", "false")
    page.wait_for_function("""() => {
      const e = document.querySelector('#studio-frame-preview'), style = getComputedStyle(e);
      const dialog = e.querySelector('[data-studio-expanded-frame]');
      return getComputedStyle(dialog).visibility === 'visible' &&
        Number(style.opacity) > 0 && Number(style.opacity) < 1;
    }""")
    toggle.press("Enter")
    expect(close).to_be_focused()
    page.wait_for_function("getComputedStyle(document.querySelector('#studio-frame-preview')).opacity === '1'")
    expect(dialog).to_be_visible()
    page.locator("video").evaluate("v => {v.src = 'data:video/mp4,invalid'; v.dispatchEvent(new Event('emptied'));}")
    assert dialog.evaluate("element => getComputedStyle(element).visibility") == "hidden"
    assert dialog.locator("canvas").evaluate("c => c.getContext('2d').getImageData(0,0,1,1).data[3]") == 0


def test_chart_hover_labels_use_locale_and_preserve_series(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "oragen")
    task = page.locator("[data-studio-output]")
    mode = page.locator("[data-studio-mode]")
    payload = page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace")
    for language in ("en", "ru"):
        if language == "ru":
            page.locator("[data-studio-language]").click()

        for window in ("aggregated", "raw"):
            mode.select_option(window)
            for output, regression in (
                (("Age" if language == "en" else "Возраст"), True),
                (("Gender" if language == "en" else "Пол"), False),
            ):
                task.select_option(label=output)
                for kind in ("prediction", "xai"):
                    plot = page.locator(f'[data-studio-plot="{kind}"]')
                    details = plot.evaluate(
                        """async (plot, mode) => {
                      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                      const trace = plot.data[0], index = trace.y.findIndex(Number.isFinite);
                      const [start, end] = trace.customdata[index];
                      const host = document.querySelector('[data-studio-workspace]');
                      const workspace = JSON.parse(host.dataset.studioWorkspace);
                      const matches = (record, key) =>
                        record.start === start && record.end === end && record.values[key] === trace.y[index];
                      const prediction = workspace.predictions.some(group => Object.keys(group.labels).some(key =>
                        group[mode].some(record => matches(record, key))));
                      const xai = workspace.xai.some(group => Object.values(group.modalities).some(modality =>
                        modality[mode].some(record => matches(record, group.output))));
                      Plotly.Fx.hover(plot, [{curveNumber: 0, pointNumber: index}]);
                      return {original: plot.dataset.studioPlot === 'prediction' ? prediction : xai,
                              x: trace.x[index], start, name: trace.name,
                              background: plot._fullLayout.hoverlabel.bgcolor,
                              surface: getComputedStyle(plot).getPropertyValue('--studio-surface').trim()};
                    }""",
                        window,
                    )
                    assert details["original"] and details["x"] == details["start"]
                    label = plot.locator(".hoverlayer .hovertext")
                    expect(label.locator(".name")).to_have_count(0)
                    expect(label).to_contain_text(details["name"])
                    expect(label).to_contain_text("Segment" if language == "en" else "Сегмент")
                    decimal = r"\d+\.\d{2}" if language == "en" else r"\d+,\d{2}"
                    expected = (
                        ("Influence" if language == "en" else "Влияние") + r": [\u2212-]?" + decimal
                        if kind == "xai"
                        else decimal + (r" years" if language == "en" else r" лет")
                        if regression
                        else ("Probability" if language == "en" else "Вероятность") + ": " + decimal + "%"
                    )
                    expect(label).to_contain_text(re.compile(expected))
                    assert details["background"] == details["surface"]
                    assert "Signed delta" not in (label.text_content() or "")
                    plot.evaluate("p => Plotly.Fx.unhover(p)")

    assert page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace") == payload
    page.locator('[data-studio-tab="segments"]').click()
    page.locator("[data-segment-id]").first.click()
    expect(page.locator("[data-studio-current-xai]")).to_contain_text(re.compile(r"Исходное.*\d+,\d{2}"))
    expect(page.locator("[data-studio-current-xai]")).to_contain_text(re.compile(r"После вмешательства.*\d+,\d{2}"))


def test_gallery_motion_reverses_and_resizes_without_remounting_video(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    page.emulate_media(reduced_motion="no-preference")
    page.set_viewport_size({"width": 1366, "height": 768})
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="gallery_one", exact=True).click()
    gallery = page.locator(".studio-gallery")
    summary = gallery.locator("summary")
    content = gallery.locator(".studio-gallery-motion")
    gallery.locator('[data-studio-sample="shared"]').click()
    video = page.locator("#studio-video video[src]")
    expect(video).to_be_visible()
    video.evaluate("element => { window.galleryVideo = element; }")
    initial_height = content.bounding_box()["height"]
    closing = summary.evaluate(
        """element => {
            element.click();
            const [animation] = element.nextElementSibling.getAnimations();
            const frames = animation.effect.getKeyframes();
            const {duration, easing} = animation.effect.getTiming();
            return [frames.map(frame => Number(frame.opacity)), animation.playbackRate, duration, easing,
                element.parentElement.open, getComputedStyle(element, '::before').transform];
        }"""
    )
    assert closing == [[1, 0], 1, 640, "cubic-bezier(0.22, 1, 0.36, 1)", True, "none"]
    page.wait_for_function(
        """height => {
            const reveal = document.querySelector('.studio-gallery-motion');
            const heightNow = reveal.getBoundingClientRect().height;
            return heightNow > 4 && heightNow < height - 4;
        }""",
        arg=initial_height,
    )
    summary.press("Enter")
    assert summary.evaluate("e => getComputedStyle(e, '::before').transform") != "none"
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function("document.querySelector('.studio-gallery-motion').getAnimations().length === 0")
    expect(gallery).to_have_js_property("open", True)
    assert content.evaluate(
        "e => Math.abs(e.clientHeight - e.querySelector('.studio-gallery-cards').offsetHeight) <= 1"
    )
    assert video.evaluate("element => window.galleryVideo === element")
    summary.press("Enter")
    page.wait_for_function("document.querySelector('.studio-gallery-motion').getAnimations().length === 1")
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="gallery_two", exact=True).click()
    expect(gallery).to_have_js_property("open", True)
    expect(gallery.locator(".studio-gallery-card")).to_have_count(1)
    page.emulate_media(reduced_motion="reduce")
    summary.press("Enter")
    expect(gallery).to_have_js_property("open", False)
    page.wait_for_function(
        """() => document.querySelector('.studio-gallery-motion').getAnimations().every(
            animation => !animation.effect.getKeyframes().some(frame => 'gridTemplateRows' in frame)
        )"""
    )
    summary.press("Enter")
    expect(gallery).to_have_js_property("open", True)


def test_screen_switch_buttons_keep_white_text_on_hover(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "oragen")
    for theme in ("light", "dark"):
        if page.evaluate("document.documentElement.classList.contains('dark')") != (theme == "dark"):
            page.locator("[data-studio-theme]").click()

        for screen, target in (("overview", "analysis"), ("analysis", "overview")):
            show_screen(page, screen)
            button = page.locator(f'[data-studio-section="{target}"]')
            before = button.bounding_box()
            computed = """element => {
                const style = getComputedStyle(element);
                const icon = element.firstElementChild.getBoundingClientRect();
                return [style.padding, style.borderWidth, style.borderRadius, style.fontSize, style.fontWeight,
                        style.boxShadow, style.transform, icon.width, icon.height];
            }"""
            metrics = button.evaluate(computed)
            button.hover()
            assert button.locator(".studio-nav-circle").evaluate("e => getComputedStyle(e).transform") == "none"
            assert button.bounding_box() == before
            assert button.evaluate(computed) == metrics
            colors = button.locator("span").evaluate_all("spans => spans.map(span => getComputedStyle(span).color)")
            assert colors == ["rgb(255, 255, 255)"] * 2, (theme, target, colors)
            page.mouse.move(0, 0)
            page.emulate_media(reduced_motion="no-preference")
            button.hover()
            direction = 2 if target == "analysis" else -2
            page.wait_for_function(
                """([target, direction]) => {
                    const icon = document.querySelector('[data-studio-section="' + target + '"] .studio-nav-circle');
                    return Math.abs(new DOMMatrix(getComputedStyle(icon).transform).m42 - direction) < 0.02;
                }""",
                arg=[target, direction],
            )
            assert button.bounding_box() == before
            page.emulate_media(reduced_motion="reduce")
            button.hover()
            page.mouse.down()
            try:
                assert button.bounding_box() == before
                assert button.evaluate(computed) == metrics
                assert (
                    button.locator("span").evaluate_all("spans => spans.map(span => getComputedStyle(span).color)")
                    == colors
                )
            finally:
                page.mouse.up()


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_track_motion_and_round_trip_preserve_live_media(browser_page, workspace, motion):
    page = browser_page
    page.emulate_media(reduced_motion=motion)
    replay_result(page, workspace, "oragen")
    page.locator("[data-studio-mode]").select_option("raw")
    page.locator("[data-studio-follow]").uncheck()
    page.evaluate("""() => {
      window.studioElements = [document.querySelector('video'), ...document.querySelectorAll('[data-studio-plot]')];
      const video = studioElements[0];
      video.muted = true;
      video.playbackRate = 0.5;
      return Plotly.relayout(studioElements[1], {'xaxis.range': [1, 4]});
    }""")
    page.locator('[data-studio-tab="segments"]').click()
    page.locator('[data-segment-id="id:1"]').click()
    page.locator("video").evaluate("v => {v.currentTime = 2.2}")
    assert page.locator('[data-segment-id="id:1"]').get_attribute("aria-current") == "true"
    page.locator("[data-studio-play]").click()
    page.wait_for_function("document.querySelector('video').currentTime > 2.2")
    footer = page.locator(".studio-navigation-footer").bounding_box()
    header = page.locator(".studio-topbar").bounding_box()
    for screen in ("overview", "analysis"):
        transition = page.evaluate(
            """async screen => {
              const stage = document.querySelector('.studio-viewport-stage');
              const track = stage.firstElementChild;
              document.querySelector('[data-studio-section="' + screen + '"]').click();
              await new Promise(resolve => setTimeout(resolve, 110));
              const style = getComputedStyle(track);
              const offset = track.getBoundingClientRect().top - stage.getBoundingClientRect().top;
              return {duration: style.transitionDuration, easing: style.transitionTimingFunction,
                      inFlight: offset < -1 && offset > -stage.clientHeight + 1};
            }""",
            screen,
        )
        if motion == "reduce":
            assert transition["duration"] == "0s"
            assert not transition["inFlight"]
        else:
            assert transition["duration"] == "0.64s"
            assert transition["easing"] == "cubic-bezier(0.22, 1, 0.36, 1)"
            assert transition["inFlight"]

        show_screen(page, screen)
        assert page.locator(".studio-navigation-footer").bounding_box() == footer
        assert page.locator(".studio-topbar").bounding_box() == header
        assert page.locator("video").evaluate("v => !v.paused")

    page.locator("[data-studio-play]").click()
    assert page.locator("[data-studio-mode]").input_value() == "raw"
    assert page.locator('[data-studio-tab="segments"]').get_attribute("aria-selected") == "true"
    assert page.locator('[data-segment-id="id:1"]').get_attribute("aria-current") == "true"
    assert page.evaluate("""() => studioElements.every((element, index) =>
      element === [document.querySelector('video'), ...document.querySelectorAll('[data-studio-plot]')][index])""")
    page.locator('[data-studio-tab="timeline"]').click()
    assert page.locator("[data-studio-plot]").first.evaluate("p => p._fullLayout.xaxis.range") == [1, 4]
    page.wait_for_function("""() => {
      const video = document.querySelector('video');
      return document.querySelector('[data-studio-current-time]').textContent === video.currentTime.toFixed(2) + ' s';
    }""")
    assert_aligned(page)


def test_footer_stays_fixed_and_controls_do_not_shift(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "affective_states")
    calls = len(workspace[2])
    page.locator("video").evaluate("v => {v.currentTime = 1}")
    page.wait_for_function("!document.querySelector('video').seeking")
    assert page.locator(".studio-topbar").bounding_box()["y"] == pytest.approx(0, abs=1)
    assert page.locator("video").evaluate("v => v.currentTime") == pytest.approx(1, abs=0.1)
    show_screen(page, "overview")
    assert len(workspace[2]) == calls
    assert page.locator("video").count() == 1
    show_screen(page, "analysis")
    for width, height in [(1366, 768), (1920, 1080), (2560, 1440)]:
        page.set_viewport_size({"width": width, "height": height})
        for tab in ("timeline", "segments"):
            page.locator(f'[data-studio-tab="{tab}"]').click()
            for fraction in (0, 0.5, 1):
                page.locator("#studio-screen-analysis").evaluate(
                    "(screen, fraction) => {screen.scrollTop = (screen.scrollHeight - screen.clientHeight) * fraction}",
                    fraction,
                )
                footer = page.locator(".studio-navigation-footer").bounding_box()
                assert footer["y"] + footer["height"] == pytest.approx(height, abs=1)
                assert footer["width"] == pytest.approx(width, abs=1)

            selectors = ["[data-studio-play]", "[data-studio-waveform]", "[data-studio-follow]", "[data-studio-reset]"]
            before = [page.locator(selector).bounding_box() for selector in selectors]
            zoom = page.locator('[data-studio-drag="zoom"]').bounding_box()
            pan = page.locator('[data-studio-drag="pan"]').bounding_box()
            page.locator('[data-studio-drag="pan"]').click()
            assert [page.locator(selector).bounding_box() for selector in selectors] == before
            assert page.locator('[data-studio-drag="zoom"]').bounding_box() == zoom
            assert page.locator('[data-studio-drag="pan"]').bounding_box() == pan
            page.locator('[data-studio-drag="zoom"]').click()

        cards = page.locator("#studio-overview .studio-overview-card")
        assert cards.nth(0).locator(".studio-probability-row").count() == 7
        assert cards.nth(1).locator(".studio-probability-row").count() == 3
        assert cards.evaluate_all(
            "es => es.every(e => e.getBoundingClientRect().bottom <= "
            "e.closest('#studio-overview').getBoundingClientRect().bottom + 1)"
        )
        page.locator('[data-studio-tab="timeline"]').click()
        assert page.locator("#studio-timeline .legend .traces").count() == 7
        assert page.locator("#studio-timeline .legend .traces").evaluate_all(
            "es => Math.max(...es.map(e => e.getBoundingClientRect().y)) - "
            "Math.min(...es.map(e => e.getBoundingClientRect().y)) < 1"
        )

        for language in ("en", "ru"):
            if page.locator("[data-studio-language]").inner_text().lower() != language:
                page.locator("[data-studio-language]").click()

            for dark in (False, True):
                if page.evaluate("document.documentElement.classList.contains('dark')") != dark:
                    page.locator("[data-studio-theme]").click()

                for selector in (
                    '[data-studio-drag="zoom"]',
                    '[data-studio-drag="pan"]',
                    '[data-studio-tab="timeline"]',
                    '[data-studio-tab="segments"]',
                ):
                    geometry = page.locator(selector).evaluate("""e => {
                      const r = document.createRange(); r.selectNodeContents(e);
                      const t = r.getBoundingClientRect(), b = e.getBoundingClientRect(), s = getComputedStyle(e);
                      return {left:t.left-b.left, right:b.right-t.right, overflow:e.scrollWidth-e.clientWidth,
                        paddingLeft:parseFloat(s.paddingLeft), paddingRight:parseFloat(s.paddingRight)};
                    }""")
                    assert geometry["overflow"] <= 1
                    assert geometry["left"] >= geometry["paddingLeft"] - 1
                    assert geometry["right"] >= geometry["paddingRight"] - 1
                    assert abs(geometry["left"] - geometry["right"]) <= 2

                controls = page.locator(".studio-workspace-controls").bounding_box()
                tabs = [page.locator(f'[data-studio-tab="{tab}"]').bounding_box() for tab in ("timeline", "segments")]
                page.locator('[data-studio-tab="segments"]').click()
                assert page.locator(".studio-workspace-controls").bounding_box() == controls
                assert [
                    page.locator(f'[data-studio-tab="{tab}"]').bounding_box() for tab in ("timeline", "segments")
                ] == tabs
                page.locator('[data-studio-tab="timeline"]').click()


def test_missing_xai_keeps_prediction_segment_numbers_and_native_legend(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "missing_xai")
    page.locator("[data-studio-mode]").select_option("raw")
    page.wait_for_function(
        "document.querySelector('#studio-xai-timeline [data-studio-plot]').data[0].customdata"
        ".filter(Boolean).every(d => d[2] === 'Segment 2')"
    )
    assert page.locator("#studio-timeline [data-studio-plot]").evaluate(
        "p => p.data[0].customdata.filter(Boolean).map(d => d[2])"
    ) == ["Segment 1", "Segment 1", "Segment 2", "Segment 2"]
    page.locator('[data-studio-tab="segments"]').click()
    page.locator('[data-segment-id="id:1"]').click()
    assert "Segment 2" in page.locator("[data-studio-segment-heading]").inner_text()
    assert "Baseline" in page.locator("[data-studio-current-xai]").inner_text()
    page.locator('[data-studio-tab="timeline"]').click()
    page.locator("#studio-xai-timeline .legendtoggle").first.click()
    page.wait_for_function(
        "document.querySelector('#studio-xai-timeline [data-studio-plot]').data[0].visible === 'legendonly'"
    )
    page.locator("[data-studio-follow]").uncheck()
    page.evaluate(
        "Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range':[1,3]})"
    )
    page.locator("[data-studio-theme]").click()
    page.locator("[data-studio-language]").click()
    page.wait_for_function("document.querySelector('#studio-xai-timeline [data-studio-plot]').data[0].name === 'Аудио'")
    assert page.locator("#studio-xai-timeline [data-studio-plot]").evaluate("p => p.data[0].visible") == "legendonly"
    assert page.locator("#studio-xai-timeline [data-studio-plot]").evaluate("p => p._fullLayout.xaxis.range") == [1, 3]
    page.locator("#studio-xai-timeline .legendtoggle").first.click()
    page.wait_for_function("document.querySelector('#studio-xai-timeline [data-studio-plot]').data[0].visible === true")


def test_seeked_frame_and_all_cursors_follow_video_without_extra_player(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "oragen")
    original = page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace")
    for position in [3.8, 0.2, 2.5, 1.1, 4.2, 0.4]:
        page.locator("video").evaluate("(v, t) => {v.currentTime=t}", position)
        page.wait_for_function(
            "!document.querySelector('video').seeking && "
            "document.querySelector('[data-studio-current-time]').textContent === "
            "document.querySelector('video').currentTime.toFixed(2) + ' s'"
        )
        page.wait_for_function("""() => {
          const v = document.querySelector('video'), frame = document.querySelector('[data-studio-frame]');
          const expected = document.createElement('canvas'); expected.width=frame.width; expected.height=frame.height;
          const ctx = expected.getContext('2d'), scale=Math.min(frame.width/v.videoWidth,frame.height/v.videoHeight);
          ctx.drawImage(v,(frame.width-v.videoWidth*scale)/2,(frame.height-v.videoHeight*scale)/2,v.videoWidth*scale,v.videoHeight*scale);
          const actual=frame.getContext('2d').getImageData(0,0,frame.width,frame.height).data;
          return ctx.getImageData(0,0,frame.width,frame.height).data.every((value,index)=>value===actual[index]);
        }""")
        assert_aligned(page)
        assert float(page.locator("[data-studio-waveform]").get_attribute("aria-valuenow")) == pytest.approx(
            page.locator("video").evaluate("v => v.currentTime")
        )
        assert page.locator("[data-studio-plot]").first.evaluate(
            "p => {const a=p._fullLayout.xaxis, c=p.parentElement.querySelector('.studio-playhead'); "
            "return Math.abs(parseFloat(c.style.left)-"
            "(a._offset+a.d2p(document.querySelector('video').currentTime))) < .01}"
        )

    # Rapid seeks while a Plotly range update is pending must follow the final video time.
    page.evaluate("""() => {
      const v=document.querySelector('video');
      Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range':[0,1]});
      for (const t of [3,.2,4,1,4.2]) v.currentTime=t;
    }""")
    page.wait_for_function("""() => {
      const v=document.querySelector('video'), p=document.querySelector('#studio-timeline [data-studio-plot]');
      const range=p._fullLayout.xaxis.range;
      return !v.seeking && range[0] <= v.currentTime && range[1] >= v.currentTime;
    }""")
    page.locator("[data-studio-follow]").uncheck()
    page.evaluate(
        "Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range':[0,1]})"
    )
    page.locator("video").evaluate("v => {v.currentTime=3}")
    page.wait_for_function("!document.querySelector('video').seeking")
    assert page.locator("[data-studio-plot]").first.evaluate("p => p._fullLayout.xaxis.range") == [0, 1]
    page.locator("[data-studio-reset]").click()
    page.locator("video").evaluate("v => {v.currentTime=.5; return v.play()}")
    page.wait_for_function("document.querySelector('video').currentTime > .7")
    page.locator("[data-studio-waveform]").click(position={"x": 100, "y": 15})
    page.locator("video").evaluate("v => v.pause()")
    page.wait_for_function("!document.querySelector('video').seeking")
    assert_aligned(page)
    assert page.locator("video").count() == 1
    assert page.locator("[data-studio-workspace]").get_attribute("data-studio-workspace") == original
    assert page.locator("[data-studio-waveform]").evaluate(
        "c => c.width === Math.round(c.clientWidth * devicePixelRatio) && "
        "c.height === Math.round(c.clientHeight * devicePixelRatio)"
    )


def test_thumbnail_retains_pixels_during_seek_and_clears_on_same_element_source_change(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "oragen")
    frame = page.locator("[data-studio-frame]")
    video = page.locator("#studio-video video")
    original = frame.evaluate("c => c.toDataURL()")
    video.evaluate("""v => {
      Object.defineProperty(v, 'readyState', {configurable: true, value: 1});
      for (const time of [2.4, .4, 3.2]) {
        v.currentTime = time;
        v.dispatchEvent(new Event('seeking'));
      }
    }""")
    assert frame.evaluate("c => c.toDataURL()") == original
    page.set_viewport_size({"width": 390, "height": 844})
    assert frame.evaluate("c => c.toDataURL()") == original
    video.evaluate("v => {delete v.readyState; v.dispatchEvent(new Event('seeked'))}")
    page.wait_for_function(
        "original => document.querySelector('[data-studio-frame]').toDataURL() !== original", arg=original
    )
    video.evaluate("""v => {
      v.dataset.originalSrc = v.src;
      v.src = 'data:video/mp4,invalid';
      v.dispatchEvent(new Event('emptied'));
    }""")
    page.wait_for_function("""() => {
      const c = document.querySelector('[data-studio-frame]');
      return c.getContext('2d').getImageData(c.width / 2, c.height / 2, 1, 1).data[3] === 0;
    }""")
    video.evaluate("v => {v.src = v.dataset.originalSrc}")
    page.wait_for_function("""() => {
      const c = document.querySelector('[data-studio-frame]');
      return c.getContext('2d').getImageData(c.width / 2, c.height / 2, 1, 1).data[3] === 255;
    }""")
    assert video.count() == 1


def test_range_focus_and_navigation_do_not_seek_or_change_playback(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "oragen")
    pan = page.locator("[data-studio-pan]")
    plot = page.locator('[data-studio-plot="prediction"]')
    page.locator("[data-studio-follow]").uncheck()
    plot.evaluate("p => Plotly.relayout(p, {'xaxis.range': [0, 1]})")
    page.locator("video").evaluate("v => {v.currentTime = .5}")
    page.wait_for_function(
        "document.querySelector('video').currentTime === .5 && !document.querySelector('video').seeking"
    )
    box = pan.bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.65, box["y"] + box["height"] / 2)
    assert pan.evaluate("e => getComputedStyle(e.parentElement).outlineStyle") == "none"
    assert plot.evaluate("p => p._fullLayout.xaxis.range[0]") > 0
    assert page.locator("video").evaluate("v => v.paused && v.currentTime === .5")
    page.locator("[data-studio-waveform]").focus()
    page.keyboard.press("Tab")
    assert pan.evaluate("e => e === document.activeElement && e.matches(':focus-visible')")
    assert pan.evaluate("e => getComputedStyle(e.parentElement).outlineStyle") == "solid"
    before = plot.evaluate("p => p._fullLayout.xaxis.range[0]")
    pan.press("ArrowRight")
    assert plot.evaluate("p => p._fullLayout.xaxis.range[0]") > before
    assert page.locator("video").evaluate("v => v.paused && v.currentTime === .5")
    cdp = page.context.new_cdp_session(page)
    before = plot.evaluate("p => p._fullLayout.xaxis.range[0]")
    center = {"x": box["x"] + box["width"] * 0.15, "y": box["y"] + box["height"] / 2}
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [center]})
    cdp.send(
        "Input.dispatchTouchEvent",
        {
            "type": "touchMove",
            "touchPoints": [{**center, "x": center["x"] + box["width"] * 0.15}],
        },
    )
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    assert plot.evaluate("p => p._fullLayout.xaxis.range[0]") != before
    assert pan.evaluate("e => getComputedStyle(e.parentElement).outlineStyle") == "none"
    assert page.locator("video").evaluate("v => v.paused && v.currentTime === .5")
    page.locator("video").evaluate("""v => {
      v.dataset.panSeeks = 0;
      v.addEventListener('seeking', () => v.dataset.panSeeks++);
      return v.play();
    }""")
    page.mouse.click(box["x"] + box["width"] * 0.6, box["y"] + box["height"] / 2)
    assert page.locator("video").evaluate("v => !v.paused && Number(v.dataset.panSeeks) === 0")
    video = page.locator("video")
    timestamp = video.evaluate("v => {v.pause(); return v.currentTime;}")
    waveform = page.locator("[data-studio-waveform]")
    measure = """canvas => {
      const track = canvas.nextElementSibling;
      const selection = track.querySelector('[data-studio-range-window]');
      return {
        canvas: canvas.getBoundingClientRect().toJSON(),
        inset: canvas.clientLeft,
        drawableWidth: canvas.clientWidth,
        track: track.getBoundingClientRect().toJSON(),
        selection: selection.getBoundingClientRect().toJSON()
      };
    }"""
    duration = float(waveform.get_attribute("aria-valuemax"))
    for width, height in ((1440, 900), (800, 700), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        for language, theme in (("EN", "light"), ("EN", "dark"), ("RU", "dark"), ("RU", "light")):
            language_button = page.locator("[data-studio-language]")
            if language_button.inner_text() != language:
                language_button.click()

            if page.evaluate("document.documentElement.classList.contains('dark')") != (theme == "dark"):
                page.locator("[data-studio-theme]").click()

            for fraction in (0.25, 0.5):
                start = duration / 8
                span = duration * fraction
                plot.evaluate("(p, range) => Plotly.relayout(p, {'xaxis.range': range})", [start, start + span])
                page.wait_for_function(
                    """fraction => {
                      const {left, width} = document.querySelector('[data-studio-range-window]').style;
                      return Math.abs(parseFloat(left) - 12.5) < .001
                        && Math.abs(parseFloat(width) - fraction * 100) < .001;
                    }""",
                    arg=fraction,
                )
                geometry = waveform.evaluate(measure)
                outer, bounds, selection = (geometry[key] for key in ("canvas", "track", "selection"))
                drawable_width = geometry["drawableWidth"]
                inner_left = outer["left"] + geometry["inset"]
                assert bounds["left"] == pytest.approx(outer["left"], abs=1)
                assert bounds["right"] == pytest.approx(outer["right"], abs=1)
                assert bounds["left"] == pytest.approx(inner_left, abs=1)
                assert bounds["width"] == pytest.approx(drawable_width, abs=1)
                assert selection["x"] == pytest.approx(inner_left + drawable_width / 8, abs=1)
                assert selection["width"] == pytest.approx(drawable_width * fraction, abs=1)
                x = round(selection["x"] + selection["width"] / 2)
                y = selection["y"] + selection["height"] / 2
                delta = round(bounds["width"] / 8)
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(x + delta, y)
                page.mouse.up()
                page.wait_for_function(
                    """left =>
                        document.querySelector('[data-studio-range-window]').getBoundingClientRect().left > left""",
                    arg=selection["x"],
                )
                geometry = waveform.evaluate(measure)
                moved = geometry["selection"]
                inner_left = geometry["canvas"]["left"] + geometry["inset"]
                drawable_width = geometry["drawableWidth"]
                assert moved["x"] == pytest.approx(inner_left + drawable_width / 8 + delta, abs=1)
                assert moved["width"] == pytest.approx(drawable_width * fraction, abs=1)
                assert video.evaluate("v => v.currentTime") == timestamp

            page.locator("[data-studio-reset]").click()
            page.wait_for_function("document.querySelector('[data-studio-range-window]').style.width === '100%'")
            geometry = waveform.evaluate(measure)
            assert geometry["selection"]["width"] == pytest.approx(geometry["drawableWidth"], abs=1)
            assert video.evaluate("v => v.paused && !v.seeking")


def test_waveform_drag_clamps_to_bounds_and_stops_after_capture_loss(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "oragen")
    waveform = page.locator("[data-studio-waveform]")
    box = waveform.bounding_box()
    midpoint = box["y"] + box["height"] / 2
    from_x = box["x"] + box["width"] * 0.4
    page.mouse.move(from_x, midpoint)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] + 30, midpoint, steps=5)
    page.mouse.up()
    page.wait_for_function("""() => {
      const v = document.querySelector('video');
      return !v.seeking && Math.abs(v.currentTime - v.duration) < .05;
    }""")
    waveform.evaluate("""canvas => canvas.addEventListener('pointerdown', event => {
      canvas.dataset.activePointer = event.pointerId;
    }, {once: true})""")
    page.mouse.move(from_x, midpoint)
    page.mouse.down()
    selected = page.locator("video").evaluate("v => v.currentTime")
    waveform.evaluate("c => c.releasePointerCapture(Number(c.dataset.activePointer))")
    page.mouse.move(box["x"] + box["width"] * 0.7, midpoint)
    page.mouse.up()
    assert page.locator("video").evaluate("v => v.currentTime") == pytest.approx(selected, abs=0.05)
    cdp = page.context.new_cdp_session(page)
    cdp.send(
        "Input.dispatchTouchEvent",
        {
            "type": "touchStart",
            "touchPoints": [{"x": from_x, "y": midpoint}],
        },
    )
    selected = page.locator("video").evaluate("v => v.currentTime")
    cdp.send("Input.dispatchTouchEvent", {"type": "touchCancel", "touchPoints": []})
    assert page.locator("video").evaluate("v => v.currentTime") == pytest.approx(selected, abs=0.05)
    assert_aligned(page)


def assert_video_orientation(player, frame, *, recorded):
    """Compare rendered player pixels and footer pixels with known source sides."""
    from io import BytesIO

    from PIL import Image

    # Hover controls can darken the video. Sample above the central play icon.
    with Image.open(BytesIO(player.screenshot())) as rendered:
        left = rendered.getpixel((rendered.width // 3, rendered.height // 3))
        right = rendered.getpixel((rendered.width * 2 // 3, rendered.height // 3))

    pixels = frame.evaluate("""canvas => {
      const ctx = canvas.getContext('2d');
      return [1 / 3, 2 / 3].map(x =>
        [...ctx.getImageData(Math.floor(x * canvas.width), Math.floor(canvas.height / 3), 1, 1).data]
      );
    }""")
    # The fixture has red on the left and blue on the right. The upload is its
    # color negative, cyan on the left and yellow on the right.
    for actual_left, actual_right in ((left, right), pixels):
        if recorded:
            assert actual_left[0] > actual_left[2] + 70 and actual_right[2] > actual_right[0] + 70, (
                actual_left,
                actual_right,
            )
        else:
            assert actual_left[2] > actual_left[0] + 70 and actual_right[0] > actual_right[2] + 70, (
                actual_left,
                actual_right,
            )


def test_uploaded_asymmetric_video_matches_thumbnail(browser_page, workspace):
    page = browser_page
    show_screen(page, "overview")
    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["orientation_input"])
    page.wait_for_function("""() => {
      const canvas = document.querySelector('[data-studio-frame]');
      return canvas.getContext('2d').getImageData(canvas.width / 2, canvas.height / 2, 1, 1).data[3] === 255;
    }""")
    assert_video_orientation(page.locator("#studio-video video"), page.locator("[data-studio-frame]"), recorded=False)


def test_webcam_recordings_use_file_playback_and_release_devices(browser_page, workspace):
    page = browser_page
    page.context.grant_permissions(["camera", "microphone"])
    show_screen(page, "overview")
    page.get_by_label("Inference configuration", exact=True).click()
    page.get_by_role("option", name=TASK_LABELS["oragen"], exact=True).click()
    component = page.locator("#studio-video")
    camera = component.get_by_role("button", name="Capture from camera", exact=True)
    grant = component.get_by_title("grant webcam access").get_by_role("button")
    start = component.locator('button:has([title="start recording"])')
    stop = component.locator('button:has([title="stop recording"])')
    clear = component.get_by_role("button", name="Clear", exact=True)
    play = page.locator("[data-studio-play]")
    recordings = []
    page.evaluate("window.studioStreams = []")

    for attempt in range(2):
        camera.click()
        grant.click(timeout=5000)
        page.wait_for_function(
            """() => {
          const preview = document.querySelector('#studio-video video');
          return preview?.srcObject && preview.readyState >= 2 && !preview.paused;
        }""",
            timeout=8000,
        )
        component.locator("video").evaluate("preview => studioStreams.push(preview.srcObject)")
        assert page.evaluate("""() => studioStreams.at(-1).getTracks().map(track => track.kind).sort()""") == [
            "audio",
            "video",
        ]
        start.click()
        stop.wait_for(timeout=5000)
        page.wait_for_function(
            """() => {
          const preview = document.querySelector('#studio-video video');
          return preview?.currentTime > 2.3;
        }""",
            timeout=8000,
        )
        assert play.is_disabled()
        assert page.locator("#studio-run").is_disabled()
        assert page.locator("#studio-status").get_attribute("data-phase") == "waiting"
        assert page.evaluate("""() => {
          const state = document.querySelector('.gradio-container').__chimeraStudioSync;
          const frame = document.querySelector('[data-studio-frame]');
          return !state.video && state.time === 0 &&
            frame.getContext('2d').getImageData(frame.width / 2, frame.height / 2, 1, 1).data[3] === 0;
        }""")
        stop.click(timeout=5000)
        page.wait_for_function(
            """() => {
          const player = document.querySelector('#studio-video video[src]');
          const workspace = document.querySelector('[data-studio-workspace]');
          const data = JSON.parse(workspace.dataset.studioWorkspace);
          return player && !player.srcObject && player.readyState >= 2 && player.seekable.length > 0 &&
            Number.isFinite(player.duration) && player.duration > 1 &&
            Math.abs(data.duration - player.duration) < .15 &&
            data.waveform.peaks.some(([, , low, high]) => high - low > .0001) &&
            studioStreams.every(stream => stream.getTracks().every(track => track.readyState === 'ended'));
        }""",
            timeout=12000,
        )
        player = component.locator("video[src]")
        recordings.append(player.evaluate("video => video.currentSrc"))
        assert recordings[-1].endswith((".webm", ".mp4"))
        assert_video_orientation(player, page.locator("[data-studio-frame]"), recorded=True)

        if attempt == 0:
            play.click()
            page.wait_for_function("document.querySelector('#studio-video video').currentTime > .15", timeout=5000)
            play.click()
            assert player.evaluate("video => video.paused")
            page.get_by_role("button", name="Run inference", exact=True).click()
            page.locator("#studio-status").filter(has_text="Inference complete").wait_for(timeout=12000)
            show_screen(page, "analysis")
            waveform = page.locator("[data-studio-waveform]")
            box = waveform.bounding_box()
            waveform.click(position={"x": round(box["width"] * 0.35), "y": round(box["height"] / 2)})
            page.wait_for_function(
                """() => {
              const video = document.querySelector('#studio-video video');
              const frame = document.querySelector('[data-studio-frame]');
              const waveform = document.querySelector('[data-studio-waveform]');
              const expected = document.createElement('canvas');
              expected.width = frame.width;
              expected.height = frame.height;
              const center = [Math.floor(frame.width / 2), Math.floor(frame.height / 2), 1, 1];
              const pixel = frame.getContext('2d').getImageData(...center).data;
              const ctx = expected.getContext('2d');
              const scale = Math.min(frame.width / video.videoWidth, frame.height / video.videoHeight);
              const w = video.videoWidth * scale, h = video.videoHeight * scale;
              ctx.drawImage(video, (frame.width - w) / 2, (frame.height - h) / 2, w, h);
              return !video.seeking && video.currentTime > .4 &&
                Math.abs(Number(waveform.getAttribute('aria-valuenow')) - video.currentTime) < .01 &&
                pixel[3] === 255 && ctx.getImageData(...center).data.every((value, index) => value === pixel[index]);
            }""",
                timeout=8000,
            )
            assert_aligned(page)
            assert page.locator("[data-studio-plot]").first.evaluate("""plot => {
              const axis = plot._fullLayout.xaxis;
              const cursor = plot.parentElement.querySelector('.studio-playhead');
              const time = document.querySelector('#studio-video video').currentTime;
              return Math.abs(parseFloat(cursor.style.left) - (axis._offset + axis.d2p(time))) < .01;
            }""")
            show_screen(page, "overview")
            clear.click()
            camera.click()
            component.locator("video").evaluate("""preview => {
              const play = preview.play.bind(preview);
              preview.play = () => {
                const pending = play();
                studioStreams.push(preview.srcObject);
                document.querySelector('#studio-video button[aria-label="Upload file"]').click();
                return pending;
              };
            }""")
            grant.click(timeout=5000)
            page.wait_for_function(
                "studioStreams.length === 2 && "
                "studioStreams.at(-1).getTracks().every(track => track.readyState === 'ended')",
                timeout=5000,
            )
            component.locator('input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
            page.wait_for_function(
                """() => {
              const player = document.querySelector('#studio-video video[src]');
              return player?.readyState >= 2 && player.currentSrc.endsWith('.mp4');
            }""",
                timeout=8000,
            )
            clear.click()

    assert recordings[0] != recordings[1]


@pytest.mark.parametrize("permission", ["camera", "microphone"])
def test_webcam_permission_denial_leaves_upload_available(browser_page, workspace, permission):
    page = browser_page
    page.context.grant_permissions(["camera", "microphone"])
    cdp = page.context.new_cdp_session(page)
    cdp.send(
        "Browser.setPermission",
        {
            "permission": {"name": permission},
            "setting": "denied",
            "origin": workspace[0].rstrip("/"),
            "browserContextId": cdp.send("Target.getTargetInfo")["targetInfo"]["browserContextId"],
        },
    )
    show_screen(page, "overview")
    component = page.locator("#studio-video")
    component.get_by_role("button", name="Capture from camera", exact=True).click()
    grant = component.get_by_title("grant webcam access").get_by_role("button")
    grant.click(timeout=5000)
    error = component.get_by_role("alert")
    error.filter(has_text="Camera or microphone access was denied").wait_for(timeout=5000)
    assert grant.is_enabled()
    assert page.locator("[data-studio-play]").is_disabled()
    assert not component.locator("video").evaluate("video => video.srcObject")
    page.locator("[data-studio-language]").click()
    error.filter(has_text="Доступ к камере или микрофону запрещен").wait_for(timeout=5000)
    component.get_by_role("button", name="Upload file", exact=True).click()
    component.locator('input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
    page.wait_for_function("document.querySelector('#studio-video video[src]')?.readyState >= 2", timeout=8000)
    assert error.count() == 0


def test_inference_error_is_compact_and_details_open_on_request(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    replay_result(page, workspace, "oragen")
    page.get_by_label("Inference configuration", exact=True).click()
    page.get_by_role("option", name="failure", exact=True).click()
    status = page.locator("#studio-status")
    status.filter(has_text="Ready").wait_for()
    header = page.locator(".studio-topbar").bounding_box()
    button = page.get_by_role("button", name="Run inference", exact=True)
    button.click()
    status.locator(".studio-status-reason").filter(has_text="Checkpoint is unavailable").wait_for()
    assert status.get_attribute("data-phase") == "error"
    expect(page.locator(".studio-inference-progress")).to_be_hidden()
    details = status.locator(".studio-status-body")
    assert details.is_hidden()
    assert page.locator(".studio-topbar").bounding_box() == header
    page.get_by_label("Details", exact=True).click()
    assert "ValueError: Checkpoint is unavailable" in details.inner_text()
    assert details.evaluate("e => e.scrollHeight > e.clientHeight && e.clientHeight <= 180")
    assert page.locator(".studio-topbar").bounding_box() == header
    page.locator("[data-studio-language]").click()
    assert "Ошибка" in status.locator("p").inner_text()
    assert "ValueError: Checkpoint is unavailable" in details.inner_text()
    page.get_by_label("Подробности", exact=True).click()
    page.locator("#studio-run").click()
    status.filter(has_text="Распознавание завершено").wait_for()
    assert page.locator("#studio-run").is_enabled()
    assert details.is_hidden()


def test_missing_points_repeated_inference_and_replaced_media(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "edge_cases")
    page.set_viewport_size({"width": 390, "height": 844})
    assert "<safe text> · original." in page.locator("#studio-overview").inner_text()
    transcript = page.locator("#studio-overview .studio-result-text")
    assert transcript.evaluate("e => e.scrollHeight > e.clientHeight")
    transcript.evaluate("e => {e.scrollTop=e.scrollHeight}")
    assert transcript.evaluate("e => e.scrollTop > 0")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    task = page.locator("[data-studio-output]")
    assert page.locator("[data-studio-xai-output]").is_disabled()
    task.select_option(label="gender (XAI only)")
    assert page.locator("#studio-timeline [data-studio-plot]").evaluate("p => p.data.length") == 0
    page.locator("#studio-video video").evaluate("v => {v.currentTime=.5}")
    page.wait_for_function(
        "document.querySelector('[data-studio-current-xai]').textContent.includes('Input unavailable')"
    )
    page.locator("#studio-video video").evaluate("v => {v.currentTime=2.5}")
    assert "Already missing" in page.locator("[data-studio-current-xai]").inner_text()
    task.select_option(label="Temperature")
    page.wait_for_function(
        """() => {
            const trace = document.querySelector('[data-studio-plot=prediction]').data[0];
            return JSON.stringify(trace.x) === '[0,1,null,3.75,4,null,3.5]'
                && JSON.stringify(trace.marker.size) === '[0,0,0,0,0,0,6]' && !trace.connectgaps;
        }"""
    )
    page.wait_for_function(
        "document.querySelector('[data-studio-current-predictions]').textContent.includes('Unavailable')"
    )
    page.locator("#studio-video video").evaluate("v => {v.currentTime=3.5}")
    page.wait_for_function(
        "document.querySelector('[data-studio-current-predictions]').textContent.includes('12.00 °C')"
    )
    show_screen(page, "overview")
    capture(page, "long-text-points-missing-mobile")
    calls = len(workspace[2])
    page.get_by_role("button", name="Run inference", exact=True).click()
    page.wait_for_function("document.querySelector('#studio-status').textContent.includes('Inference complete')")
    page.wait_for_timeout(700)
    assert len(workspace[2]) == calls + 1
    assert page.locator(".js-plotly-plot").count() == 2
    replay_result(page, workspace, "silent")
    assert "no audio track" in page.locator("[data-studio-waveform]").get_attribute("title")
    assert (
        page.locator("[data-studio-workspace]").evaluate("p => JSON.parse(p.dataset.studioWorkspace).waveform.peaks")
        == []
    )
    capture(page, "no-audio-mobile")
    replay_result(page, workspace, "affective_states")
    assert page.locator("[data-studio-workspace]").evaluate(
        "p => JSON.parse(p.dataset.studioWorkspace).waveform.peaks.length > 0"
    )
    assert page.locator(".js-plotly-plot").count() == 2


def test_long_media_many_overlaps_performance(browser_page, workspace):
    page = browser_page
    started = time.perf_counter()
    replay_result(page, workspace, "synthetic_stress")
    render_seconds = time.perf_counter() - started
    calls = len(workspace[2])
    assert render_seconds < 30
    data = page.locator("[data-studio-workspace]").evaluate("e => JSON.parse(e.dataset.studioWorkspace)")
    assert len(data["waveform"]["peaks"]) <= 2048
    assert data["duration"] >= 119
    assert len(data["predictions"][0]["raw"]) == 2000
    page.locator("[data-studio-follow]").uncheck()
    started = time.perf_counter()
    page.evaluate(
        "Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range':[50,55]})"
    )
    page.wait_for_function(
        "document.querySelector('#studio-xai-timeline [data-studio-plot]')._fullLayout.xaxis.range[0] === 50"
    )
    pan_seconds = time.perf_counter() - started
    assert pan_seconds < 3
    page.locator("#studio-video video").evaluate("v => {v.currentTime=51}")
    page.wait_for_function("document.querySelector('[data-studio-current-time]').textContent === '51.00 s'")
    assert "40 active" in page.locator("[data-studio-current-predictions]").inner_text()
    assert_aligned(page)
    capture(page, "synthetic-stress-2000-windows-120s")
    folder = Path(os.environ.get("STUDIO_SCREENSHOTS", "artifacts/studio-screenshots"))
    (folder / "performance.json").write_text(
        json.dumps(
            {
                "windows": 2000,
                "media_seconds": 120,
                "upload_prepare_render_seconds": render_seconds,
                "synchronized_pan_seconds": pan_seconds,
                "waveform_peaks": len(data["waveform"]["peaks"]),
            },
            indent=2,
        )
    )
    assert len(workspace[2]) == calls


@pytest.mark.parametrize("change", ["video", "clear", "config"])
def test_inflight_completion_cannot_restore_stale_results(browser_page, workspace, change):
    page = browser_page
    replay_result(page, workspace, "oragen")
    selector = page.get_by_label("Inference configuration", exact=True)
    selector.click()
    page.get_by_role("option", name="delayed", exact=True).click()
    page.locator("#studio-status").filter(has_text="Ready").wait_for()
    assert "years" not in page.locator("#studio-overview").inner_text()
    assert page.locator(".studio-analysis-summary").is_hidden()
    control = workspace[3]
    for event in control.values():
        event.clear()

    if change == "config":
        page.locator("[data-studio-language]").click()

    page.locator("#studio-run").click()
    page.locator("#studio-status").filter(
        has_text="Подготовка распознавания" if change == "config" else "Preparing inference"
    ).wait_for()
    assert control["started"].wait(timeout=5)
    assert page.locator("#studio-run").is_disabled()
    try:
        if change in {"video", "clear"}:
            show_screen(page, "overview")
            page.locator("#studio-video").get_by_role("button", name="Clear", exact=True).click()
            page.locator("#studio-status").filter(has_text="Previous run active").wait_for()
            if change == "video":
                page.locator('#studio-video input[type="file"]').set_input_files(
                    workspace[1]["affective_states"]["input"]
                )
                page.wait_for_function(
                    "JSON.parse(document.querySelector('[data-studio-workspace]').dataset.studioWorkspace)"
                    ".waveform.peaks.length > 0"
                )

        else:
            page.locator("#studio-config input").click()
            page.get_by_role("option", name="Распознавание аффективных состояний", exact=True).click()

        page.locator("#studio-status").filter(
            has_text="Предыдущий запуск" if change == "config" else "Previous run active"
        ).wait_for()
        assert page.locator("#studio-run").is_disabled()
    finally:
        control["release"].set()

    assert control["finished"].wait(timeout=5)
    expected_status = {"video": "Ready", "clear": "Waiting for video", "config": "Готово к запуску"}
    page.locator("#studio-status").filter(has_text=expected_status[change]).wait_for()
    assert "years" not in page.locator("#studio-overview").inner_text()
    assert page.locator(".studio-analysis-summary").is_hidden()
    data = page.locator("[data-studio-workspace]").evaluate("e => JSON.parse(e.dataset.studioWorkspace)")
    assert data["predictions"] == []
    assert data["xai"] == []
    assert page.locator("#studio-run").is_enabled() == (change != "clear")
    if change == "config":
        page.locator("[data-studio-language]").click()

    replay_result(page, workspace, "affective_states")


@pytest.mark.parametrize(("config", "reloads"), [("delayed", 1), ("delayed_error", 1), ("delayed", 3)])
def test_reload_during_inference_releases_run_for_new_session(browser_page, workspace, config, reloads):
    from playwright.sync_api import expect

    page = browser_page
    control = workspace[3]
    for event in control.values():
        event.clear()

    history = len(workspace[2])
    status = page.locator("#studio-status")
    run = page.locator("#studio-run")
    upload = page.locator('#studio-video input[type="file"]')
    try:
        page.locator("#studio-config input").click()
        page.get_by_role("option", name=config, exact=True).click()
        upload.set_input_files(workspace[1][config]["input"])
        expect(run).to_be_enabled()
        run.click()
        expect(status).to_have_attribute("data-phase", "running")
        assert control["started"].wait(timeout=5)
        for _ in range(reloads):
            page.reload(wait_until="domcontentloaded", timeout=8000)
            control["pulse"].set()
            expect(status).to_have_attribute("data-phase", "previous_run", timeout=6000)
            expect(page.locator("#studio-video video[src]")).to_have_count(0)
            expect(page.locator("[data-current-step]")).to_have_count(0)

        expect(status).to_contain_text("Previous run active")
        page.locator("[data-studio-language]").click()
        expect(status).to_contain_text("Предыдущий запуск")
        upload.set_input_files(workspace[1]["oragen"]["input"])
        expect(run).to_be_disabled()
        expect(status).to_have_attribute("data-phase", "previous_run")
        assert workspace[2][history:] == [config]
        assert workspace[5][-1].wait(timeout=5)
        assert not control["finished"].is_set()
    finally:
        control["pulse"].set()
        control["release"].set()

    assert control["finished"].wait(timeout=5)
    expect(status).to_have_attribute("data-phase", "ready")
    expect(run).to_be_enabled()
    expect(page.locator("[data-studio-results-ready], [data-current-step]")).to_have_count(0)
    expect(status).not_to_contain_text("Failure from the previous session")
    run.click()
    expect(status).to_have_attribute("data-phase", "complete")
    assert workspace[2][history:] == [config, "oragen"]
    page.reload(wait_until="domcontentloaded", timeout=8000)
    expect(status).to_have_attribute("data-phase", "waiting")
    expect(run).to_be_disabled()
    expect(page.locator("[data-studio-results-ready], #studio-video video[src]")).to_have_count(0)
    upload.set_input_files(workspace[1]["oragen"]["input"])
    expect(run).to_be_enabled()


def test_studio_retains_pipeline_across_reload_after_completion(browser_page, workspace):
    from playwright.sync_api import expect

    page = browser_page
    status = page.locator("#studio-status")
    loads, gate, signals = workspace[6:]
    for iteration in range(2):
        if iteration:
            page.reload()
            expect(status).to_have_attribute("data-phase", "waiting")
            expect(page.locator("[data-studio-results-ready]")).to_have_count(0)

        page.locator("#studio-config input").click()
        page.get_by_role("option", name="Cached task", exact=True).click()
        page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
        page.locator("#studio-run").click()
        expect(status).to_have_attribute("data-phase", "complete")
        expect(page.locator("[data-studio-results-ready]")).to_have_count(1)
        assert len(loads) == 1

    gate.clear()
    try:
        page.locator("#studio-run").click()
        expect(status).to_have_attribute("data-phase", "running")
        signal = signals[-1]
        assert not signal.is_set()
        page.reload()
        expect(status).to_have_attribute("data-phase", "previous_run")
        assert signal.wait(timeout=5)
        assert len(loads) == 1
    finally:
        gate.set()

    expect(status).to_have_attribute("data-phase", "waiting")
    page.locator("#studio-config input").click()
    page.get_by_role("option", name="Cached task", exact=True).click()
    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
    page.locator("#studio-run").click()
    expect(status).to_have_attribute("data-phase", "complete")
    assert len(loads) == 2


def test_open_tabs_do_not_start_concurrent_inference(browser_page, workspace):
    from playwright.sync_api import expect

    first = browser_page
    other = first.context.new_page()
    other.route(
        "**/*", lambda route: route.continue_() if route.request.url.startswith(workspace[0]) else route.abort()
    )
    control = workspace[3]
    for event in control.values():
        event.clear()

    history = len(workspace[2])
    try:
        other.goto(workspace[0])
        first.locator("#studio-config input").click()
        first.get_by_role("option", name="delayed", exact=True).click()
        for page in (first, other):
            page.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
            expect(page.locator("#studio-run")).to_be_enabled()

        first.locator("#studio-run").click()
        expect(first.locator("#studio-status")).to_have_attribute("data-phase", "running")
        assert control["started"].wait(timeout=5)
        other.locator("#studio-run").click()
        expect(other.locator("#studio-status")).to_have_attribute("data-phase", "previous_run")
        expect(other.locator("#studio-run")).to_be_disabled()
        assert workspace[2][history:] == ["delayed"]
        control["pulse"].set()
        control["release"].set()
        expect(other.locator("#studio-run")).to_be_enabled()
        expect(other.locator("[data-studio-results-ready]")).to_have_count(0)
        other.locator("#studio-run").click()
        expect(other.locator("#studio-status")).to_have_attribute("data-phase", "complete")
        assert workspace[2][history:] == ["delayed", "oragen"]
    finally:
        control["pulse"].set()
        control["release"].set()
        other.close()


def test_closing_tab_only_cancels_the_run_it_owns(browser_page, workspace):
    from playwright.sync_api import expect

    observer = browser_page
    owner = observer.context.new_page()
    unrelated = observer.context.new_page()
    control = workspace[3]
    for event in control.values():
        event.clear()

    try:
        for page in (owner, unrelated):
            page.goto(workspace[0])
            page.get_by_role("button", name="Run inference", exact=True).wait_for()

        owner.locator("#studio-config input").click()
        owner.get_by_role("option", name="delayed", exact=True).click()
        owner.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
        owner.locator("#studio-run").click()
        assert control["started"].wait(timeout=5)
        cancel_event = workspace[5][-1]
        unrelated.close()
        assert not cancel_event.wait(timeout=1)
        owner.close()
        assert cancel_event.wait(timeout=5)
        assert not control["finished"].is_set()
        observer.locator('#studio-video input[type="file"]').set_input_files(workspace[1]["oragen"]["input"])
        expect(observer.locator("#studio-status")).to_have_attribute("data-phase", "previous_run")
    finally:
        control["pulse"].set()
        control["release"].set()
        owner.close()
        unrelated.close()

    expect(observer.locator("#studio-run")).to_be_enabled()
    observer.locator("#studio-run").click()
    expect(observer.locator("#studio-status")).to_have_attribute("data-phase", "complete")


@pytest.mark.parametrize("discovery_case", ["none", "installed", "broken", "partial"])
def test_discovered_task_labels_and_empty_state(tmp_path, monkeypatch, discovery_case):
    from types import SimpleNamespace

    from playwright.sync_api import expect, sync_playwright

    from chimera_ml.studio import StudioConfig, app, discovery
    from chimera_ml.studio.timeline import load_studio_css, load_studio_head

    resource = tmp_path / "task.yaml"
    resource.write_text("steps: [{name: print_json_predictions_step}]")
    installed = discovery_case in {"installed", "partial"}
    broken = discovery_case in {"broken", "partial"}
    entries = []
    if installed:
        spec = StudioConfig(resource, [], [], {"en": {"name": "Readable installed task"}})
        entries.append(SimpleNamespace(name="example", load=lambda: spec))

    if broken:
        entries.append(SimpleNamespace(name="broken", load=lambda: StudioConfig(tmp_path / "missing.yaml", [], [])))

    monkeypatch.setattr(discovery, "entry_points", lambda **kwargs: entries)
    demo = app.create_demo()
    try:
        _, url, _ = demo.launch(
            server_name="127.0.0.1",
            prevent_thread_lock=True,
            quiet=True,
            css=load_studio_css(),
            head=load_studio_head(),
        )
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("STUDIO_CHROME"), args=["--no-sandbox"])
            page = browser.new_page()
            page.goto(url)
            button = page.get_by_role("button", name="Run inference", exact=True)
            status = page.locator("#studio-status p")
            expected = "Waiting for video" if installed else "Error" if broken else "No inference tasks installed"
            expect(status).to_contain_text(expected)
            expect(button).to_be_disabled()
            if installed:
                expect(page.get_by_label("Inference configuration", exact=True)).to_have_value(
                    "Readable installed task"
                )

            if broken:
                details = page.locator(".studio-status-body")
                expect(details).to_be_hidden()
                page.get_by_label("Details", exact=True).click()
                expect(details).to_contain_text("missing.yaml")
                page.get_by_label("Details", exact=True).click()

            page.locator('#studio-video input[type="file"]').set_input_files("examples/oragen/samples/demo/m_21.mp4")
            page.wait_for_function("document.querySelector('#studio-video video')?.readyState >= 2")
            expect(status).to_contain_text("Ready" if installed else expected)
            if installed:
                expect(button).to_be_enabled()
            else:
                expect(button).to_be_disabled()

            page.locator("#studio-video").get_by_role("button", name="Clear", exact=True).click()
            expect(status).to_contain_text(expected)
            expect(button).to_be_disabled()
            page.locator("[data-studio-language]").click()
            localized = (
                "Ожидание видео" if installed else "Ошибка" if broken else "Нет установленных задач распознавания"
            )
            expect(status).to_contain_text(localized)
            if discovery_case == "none":
                expect(page.get_by_role("link", name="Быстрый старт Studio")).to_be_visible()

            browser.close()
    finally:
        demo.close()


def test_ambivalence_overlapping_segments_offer_raw_and_aggregated(browser_page, workspace, monkeypatch):
    from playwright.sync_api import expect

    result = copy.deepcopy(workspace[1]["ambivalence"])
    prediction = result["predictions"]
    prediction.pop("sample_id")
    prediction["segments"] = [
        {
            "sample_id": sample_id,
            "start_sec": start,
            "end_sec": end,
            "ambivalence": {
                "label": "Presence" if score > 0.5 else "Absence",
                "probabilities": {"Absence": 1 - score, "Presence": score},
            },
        }
        for sample_id, start, end, score in (("video-0", 0, 4, 0.25), ("video-1", 2, 5, 0.75))
    ]
    baseline = result["xai"]["samples"][0]
    result["xai"]["samples"] = [{**baseline, "sample_id": sample_id} for sample_id in ("video-0", "video-1")]
    result["xai_sample_ranges"] = {"video-0": [[0, 4]], "video-1": [[2, 5]]}
    result.pop("artifacts")
    monkeypatch.setitem(workspace[1], "ambivalence", result)

    page = browser_page
    replay_result(page, workspace, "ambivalence")
    mode = page.locator("[data-studio-mode]")
    expect(mode).to_be_visible()
    expect(mode).to_have_value("aggregated")
    task = page.locator("[data-studio-workspace]").evaluate("e => JSON.parse(e.dataset.studioWorkspace).predictions[0]")
    assert [(row["start"], row["end"]) for row in task["aggregated"]] == [(0, 2), (2, 4), (4, 5)]
    assert [row["values"]["ambivalence.Presence"] for row in task["aggregated"]] == [0.25, 0.5, 0.75]
    mode.select_option("raw")
    expect(mode).to_have_value("raw")
    assert [row["sample_id"] for row in task["raw"]] == ["video-0", "video-1"]
    page.locator('[data-studio-tab="segments"]').click()
    expect(page.locator("[data-studio-segments]")).to_contain_text("0.00")
