"""Opt-in Playwright acceptance using saved inference artifacts, never models."""

import copy
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("STUDIO_BROWSER_TESTS") != "1", reason="Opt-in browser acceptance")
BASELINE = os.environ.get("STUDIO_BASELINE") == "1"


@pytest.fixture(scope="module")
def workspace():
    import chimera_ml.studio.app as app
    from chimera_ml.studio.timeline import load_studio_css

    fixture_root = Path(__file__).parent / "fixtures" / "real"
    results = {
        name: json.loads((fixture_root / f"{name}_prediction.json").read_text())
        for name in ("affective_states", "oragen")
    }
    results["long_text"] = copy.deepcopy(results["affective_states"])
    results["long_text"]["predictions"]["text"] = "A long transcript with punctuation & <safe text>. " * 50
    results["intervals"] = copy.deepcopy(results["oragen"])
    results["intervals"]["timeline"] = {
        "fusion": {
            "temperature": [
                {"start": 0, "end": 1, "value": -4, "unit": "°C"},
                {"start": 2, "end": 3, "value": None, "unit": "°C"},
                {"start": 3.5, "end": 3.5, "value": 12, "unit": "°C"},
            ]
        }
    }
    results["intervals"]["timeline"]["audio"] = {"temperature": [{"start": 0, "end": 4, "value": 999}]}
    results["intervals"]["xai"]["output_metadata"] = {
        "0": {"task": "Classification", "label": "Class A", "unit": "logit"},
        "1": {"task": "Classification", "label": "Class B", "unit": "logit"},
        "2": {"task": "Regression", "label": "Normalized value", "unit": "normalized model units"},
    }
    results["intervals"]["xai"]["samples"][0]["modalities"]["audio"] = {
        "status": "unsupported",
        "reason": "Input unavailable",
        "delta": None,
    }
    for points in results["intervals"]["xai_timeline"]["audio"].values():
        for point in points:
            point["value"] = None

    calls = []

    def replay(input_path, config_path, *, device):
        calls.append(config_path)
        result = copy.deepcopy(results[config_path])
        result["artifacts"] = {"xai": result["xai"]}
        return result

    previous = app.run_inference
    app.run_inference = replay
    demo = app.create_demo(list(results))
    kwargs = {"css": load_studio_css()}
    if not BASELINE:
        from chimera_ml.studio.timeline import load_studio_head

        kwargs["head"] = load_studio_head()

    try:
        _, url, _ = demo.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True, **kwargs)
        yield url, results, calls
    finally:
        demo.close()
        app.run_inference = previous


@pytest.fixture
def browser_page(workspace):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        executable = os.environ.get("STUDIO_CHROME")
        browser = playwright.chromium.launch(executable_path=executable, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1100}, reduced_motion="reduce")
        page.route(
            "**/*", lambda route: route.continue_() if route.request.url.startswith(workspace[0]) else route.abort()
        )
        failed_requests = []
        page.on("requestfailed", lambda request: failed_requests.append(request.url))
        errors = []
        page.on("pageerror", lambda error: errors.append(error.stack))
        page.goto(workspace[0])
        page.get_by_role("button", name="Run inference", exact=True).wait_for()
        yield page
        # Gradio 6.15 eagerly loads its optional video trimmer from unpkg.
        # Keep it blocked: timeline rendering, playback, and seeking must work offline.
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
    """Save full-page browser images for local review and CI artifact upload."""
    folder = Path(os.environ.get("STUDIO_SCREENSHOTS", "artifacts/studio-screenshots"))
    folder = folder / ("before" if BASELINE else "after")
    folder.mkdir(parents=True, exist_ok=True)
    page.wait_for_timeout(350)
    page.screenshot(path=str(folder / f"{name}.png"), full_page=True, animations="disabled")


def replay_result(page, workspace, name):
    """Exercise the real Gradio upload and event chain with recorded results."""
    selector = page.get_by_label("Inference configuration", exact=True)
    selector.fill(name)
    page.get_by_role("option", name=name, exact=True).click()
    if page.locator("#studio-video video").count():
        page.locator("#studio-video").get_by_role("button", name="Clear", exact=True).click()

    page.locator('#studio-video input[type="file"]').set_input_files(workspace[1][name]["input"])
    page.wait_for_function("document.querySelector('#studio-video video')?.readyState >= 2")
    page.get_by_role("button", name="Run inference", exact=True).click()
    page.locator("#studio-status").filter(has_text="Inference complete").wait_for(timeout=60000)
    if not BASELINE:
        page.wait_for_function("document.querySelectorAll('.js-plotly-plot').length === 2")
        page.wait_for_function("document.querySelector('[data-studio-sample]').options.length > 0")

    page.wait_for_timeout(400)


@pytest.mark.parametrize("name", ["affective_states", "oragen"])
def test_real_fixture_visuals_and_video_sync(browser_page, workspace, name):
    page = browser_page
    for width, theme in [(1440, "light"), (390, "light"), (1440, "dark"), (390, "dark")]:
        page.set_viewport_size({"width": width, "height": 1100 if width > 400 else 844})
        page.evaluate(
            "dark => {document.documentElement.classList.toggle('dark', dark);"
            "document.body.classList.toggle('dark', dark)}",
            theme == "dark",
        )
        capture(page, f"empty-{name}-{width}-{theme}")

    page.set_viewport_size({"width": 1440, "height": 1100})
    page.evaluate("document.documentElement.classList.remove('dark');document.body.classList.remove('dark')")
    replay_result(page, workspace, name)
    calls_before = len(workspace[2])
    if not BASELINE:
        page.wait_for_function("document.querySelector('[data-studio-sample]').value !== ''")
        page.locator("#studio-video video").evaluate("v => {v.currentTime = 2.5}")
        page.wait_for_function("document.querySelector('[data-studio-current-time]').textContent === '2.50 s'")
        for chart in page.locator("[data-studio-chart]").all():
            assert chart.evaluate(
                "e => Math.abs(parseFloat(e.querySelector('.studio-playhead').style.left) - "
                "(e.querySelector('[data-studio-plot]')._fullLayout.xaxis._offset + "
                "e.querySelector('[data-studio-plot]')._fullLayout.xaxis.d2p(2.5))) < 1"
            )

        assert "Baseline" in page.locator("[data-studio-current-xai]").inner_text()
        if name == "oragen":
            assert page.locator("[data-studio-sample] option").count() == 2
            page.locator("[data-studio-sample]").select_option("1")
            assert "Sample 1" in page.locator("[data-studio-sample] option:checked").inner_text()
            page.locator("[data-studio-output]").select_option("age_pred|value")
            page.wait_for_function("document.querySelector('#studio-timeline [data-studio-plot]').data.length === 1")
            assert "Probability" not in page.locator("#studio-timeline .ytitle").text_content()
            capture(page, "oragen-regression")
            page.locator("[data-studio-output]").select_option("gender_probs|probability")
        else:
            page.locator("[data-studio-output]").select_option("sentiment|probability")
            page.wait_for_function("document.querySelector('#studio-timeline [data-studio-plot]').data.length === 3")
            page.locator("[data-studio-output]").select_option("emotion|probability")

        for chart_id in ("studio-timeline", "studio-xai-timeline"):
            plot = page.locator(f"#{chart_id} [data-studio-plot]")
            plot.scroll_into_view_if_needed()
            point = plot.evaluate("e => ({x:e._fullLayout.xaxis._offset + e._fullLayout.xaxis.d2p(1.25), y:120})")
            plot.click(position=point)
            page.wait_for_function("Math.abs(document.querySelector('#studio-video video').currentTime - 1.25) < .1")
            assert not page.locator(f"#{chart_id} .studio-playhead").is_hidden()

        page.evaluate(
            "Plotly.relayout(document.querySelector('#studio-timeline [data-studio-plot]'), {'xaxis.range': [1, 3]})"
        )
        page.wait_for_function(
            "document.querySelector('#studio-xai-timeline [data-studio-plot]').layout.xaxis.range[0] === 1"
        )
        page.evaluate(
            "Plotly.relayout(document.querySelector('#studio-xai-timeline [data-studio-plot]'), "
            "{'xaxis.autorange': true})"
        )
        page.wait_for_function(
            "document.querySelector('#studio-timeline [data-studio-plot]').layout.xaxis.range[0] === 0"
        )
        legend = page.locator("#studio-timeline .legendtoggle").first
        legend.click()
        page.wait_for_function(
            "document.querySelector('#studio-timeline [data-studio-plot]').data[0].visible === 'legendonly'"
        )
        legend.click()
        page.locator("[data-studio-xai-output]").select_option("1")
        page.wait_for_function(
            "document.querySelector('#studio-xai-timeline [data-studio-plot]').data[0].y[0] !== null"
        )
        plot = page.locator("#studio-xai-timeline [data-studio-plot]")
        point = plot.evaluate(
            "e=>({x:e._fullLayout.xaxis._offset+e._fullLayout.xaxis.d2p(e.data[0].x[0]),y:e._fullLayout.yaxis._offset+e._fullLayout.yaxis.d2p(e.data[0].y[0])})"
        )
        plot.hover(position=point)
        page.locator("#studio-xai-timeline .hovertext").first.wait_for()
        capture(page, f"{name}-tooltip")
        page.mouse.move(0, 0)

    for width, theme in [(1440, "light"), (390, "light"), (1440, "dark"), (390, "dark")]:
        page.set_viewport_size({"width": width, "height": 1100 if width > 400 else 844})
        if not BASELINE:
            button = page.locator("[data-studio-theme]")
            if button.inner_text() == ("Dark theme" if theme == "dark" else "Light theme"):
                button.click()

            page.wait_for_timeout(250)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            for plot in page.locator("[data-studio-plot]").all():
                assert plot.evaluate(
                    "e => e.querySelector('.legend').getBoundingClientRect().bottom <= "
                    "e.getBoundingClientRect().top + e._fullLayout.yaxis._offset + 1"
                )
        else:
            page.evaluate(
                "dark => {document.documentElement.classList.toggle('dark', dark);"
                "document.body.classList.toggle('dark', dark)}",
                theme == "dark",
            )

        capture(page, f"{name}-{width}-{theme}")

    assert len(workspace[2]) == calls_before


@pytest.mark.skipif(BASELINE, reason="Redesign edge-case acceptance")
def test_long_text_missing_values_points_and_repeated_results(browser_page, workspace):
    page = browser_page
    replay_result(page, workspace, "long_text")
    assert "<safe text>" in page.locator(".studio-result-text").inner_text()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    capture(page, "long-text-mobile")
    replay_result(page, workspace, "intervals")
    plot = page.locator("#studio-timeline [data-studio-plot]")
    assert plot.evaluate("e => e.data[0].x") == [0, 1, None, 3.5, 3.5, None]
    assert plot.evaluate("e => e.data[0].y") == [-4, -4, None, 12, 12, None]
    assert "°C" in plot.locator(".ytitle").text_content()
    page.locator("#studio-video video").evaluate("v => {v.currentTime=2;v.dispatchEvent(new Event('timeupdate'))}")
    assert "Unavailable" in page.locator("[data-studio-current-predictions]").inner_text()
    page.locator("[data-studio-xai-task]").select_option("Regression")
    assert page.locator("[data-studio-xai-output]").input_value() == "2"
    assert "normalized model units" in page.locator("#studio-xai-timeline .ytitle").text_content()
    assert "Baseline" in page.locator("[data-studio-current-xai]").inner_text()
    assert "Input unavailable" in page.locator("[data-studio-current-xai]").inner_text()
    capture(page, "intervals-mobile")
