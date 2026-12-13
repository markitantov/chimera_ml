"""Gradio application for Chimera ML Studio."""

import json
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import as_file
from pathlib import Path
from queue import Empty, SimpleQueue
from shutil import which
from subprocess import SubprocessError
from threading import Event, Lock
from typing import Any

from chimera_ml.inference import InferenceCancelledError, InferenceProgress
from chimera_ml.inference.utils import MPSUnavailableError

from .discovery import discover_tasks
from .gallery import render_gallery
from .inference import StudioPipeline, run_inference
from .predictions import render_prediction_overview
from .timeline import (
    load_studio_css,
    load_studio_head,
    load_studio_locales,
    load_timeline_js,
    render_template,
)
from .waveform import extract_waveform
from .workspace import render_workspace


def create_demo(config_paths: list[str] | None = None, *, search_root: str | Path = "examples") -> Any:
    """Build the Studio Gradio app; Gradio is imported only when called."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Studio requires Gradio. Install it with: pip install 'chimera-ml[studio]'") from exc

    metadata: dict[str, Any] = {}
    choices, diagnostics = discover_tasks(config_paths, search_root=search_root, metadata=metadata)
    initial_config = choices[0][1] if choices else None

    empty_waveform = {"peaks": [], "status": "Upload a video to inspect its audio track."}

    available = {path for _, path in choices}
    config_indexes = {path: index for index, (_, path) in enumerate(choices)}
    english = load_studio_locales()["en"]
    samples = {
        path: {sample.id: sample for sample in entry["samples"]}
        for path, entry in metadata.items()
        if entry.get("samples")
    }
    galleries = {path: render_gallery(registered, english) for path, registered in samples.items()}
    sample_error = f'<p role="status" data-i18n="gallery.load_failed">{english["gallery.load_failed"]}</p>'

    def render_status(
        phase: str,
        error: str = "",
        reason: str = "",
        *,
        reason_key: str = "",
        progress: InferenceProgress | None = None,
        revision: int = 0,
        config_index: int = -1,
    ) -> str:
        key = "status." + {
            "waiting": "waiting_for_video",
            "select": "select_an_inference_task",
            "unavailable": "no_inference_tasks_installed",
            "preparing": "preparing_video",
            "running": "preparing_inference",
            "previous_run": "previous_run_active",
            "complete": "inference_complete",
        }.get(phase, phase)
        reason = reason or (diagnostics[0] if phase == "error" and diagnostics else "")
        line = reason.split("\n", 1)[0].strip()
        if len(line) > 160:
            line = line[:159].rstrip() + "…"

        return render_template(
            "status.html",
            {
                "phase": phase,
                "key": key,
                "label": english[key],
                "reason": line,
                "reason_key": reason_key,
                "error": error,
                "diagnostics": diagnostics,
                "progress": progress,
                "revision": revision,
                "config_index": config_index,
            },
        )

    initial_phase = "waiting" if choices else "error" if diagnostics else "unavailable"
    inference_slot = Lock()
    pipeline_cache = StudioPipeline()
    closing = Event()

    def release_closed_pipeline() -> None:
        if closing.is_set() and inference_slot.acquire(blocking=False):
            try:
                pipeline_cache.close()
            except Exception as exc:
                print(f"[inference] Failed to release Studio inference resources: {exc!r}", file=sys.stderr)
            finally:
                inference_slot.release()

    class StudioBlocks(gr.Blocks):
        def close(self, verbose: bool = True) -> None:
            closing.set()
            release_closed_pipeline()
            super().close(verbose=verbose)

    def selection_phase(session: dict[str, Any], busy: bool) -> str:
        if busy:
            return "previous_run"

        input_path, config_path = session["selection"]
        if input_path and available:
            if input_path != session["waveform_path"]:
                return "preparing"

            return "ready" if config_path in available else "select"

        return initial_phase

    def can_run(session: dict[str, Any]) -> bool:
        input_path, config_path = session["selection"]
        return bool(
            input_path
            and config_path in available
            and input_path == session["waveform_path"]
            and not session.get("sample_request")
        )

    def run_controls(session: dict[str, Any]) -> tuple[Any, Any, Any]:
        busy = inference_slot.locked()
        session["waiting_for_run"] = busy
        return (
            render_status(selection_phase(session, busy)),
            gr.update(interactive=not busy and can_run(session)),
            gr.update(active=busy),
        )

    def refresh_run_controls(session: dict[str, Any]) -> tuple[Any, Any, Any]:
        if not session["waiting_for_run"] or inference_slot.locked():
            return gr.skip(), gr.skip(), gr.skip()

        return run_controls(session)

    def reset(input_path: str | None, config_path: str | None, session: dict[str, Any]) -> tuple[Any, ...]:
        session.pop("sample_request", None)
        session["revision"] += 1
        revision = session["revision"]
        session["selection"] = (input_path, config_path)
        if input_path != session["waveform_path"]:
            session["waveform"] = empty_waveform
            session["waveform_path"] = None
            waveform = extract_waveform(input_path) if input_path else empty_waveform
            if revision != session["revision"]:
                return (gr.skip(),) * 5

            session["waveform"] = waveform
            session["waveform_path"] = input_path

        return (
            render_prediction_overview(None),
            render_workspace({}, session["waveform"], revision=revision),
            *run_controls(session),
        )

    def execute(
        input_path: str | None,
        config_path: str | None,
        device: str,
        session: dict[str, Any],
    ) -> Iterator[tuple[Any, ...]]:
        revision = session["revision"]
        if closing.is_set() or (input_path, config_path) != session["selection"] or not can_run(session):
            yield (gr.skip(),) * 5
            return

        if not inference_slot.acquire(blocking=False):
            yield gr.skip(), gr.skip(), *run_controls(session)
            return

        if closing.is_set():
            inference_slot.release()
            release_closed_pipeline()
            yield (gr.skip(),) * 5
            return

        cancel_event = Event()
        session["waiting_for_run"] = False
        task = None
        try:
            config_index = config_indexes[config_path]
            events: SimpleQueue[InferenceProgress | None] = SimpleQueue()
            display_metadata = metadata.get(config_path, {})

            def inference_finished(_: Any) -> None:
                inference_slot.release()
                release_closed_pipeline()
                events.put(None)

            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-inference")
            try:
                task = executor.submit(
                    run_inference,
                    input_path,
                    config_path,
                    device=device,
                    tasks=display_metadata.get("tasks", ()),
                    modalities=display_metadata.get("modalities", ()),
                    progress_callback=events.put,
                    cancel_event=cancel_event,
                    pipeline_cache=pipeline_cache,
                )
                task.add_done_callback(inference_finished)
            finally:
                # Gradio may close this iterator on its event loop after a disconnect.
                # The worker owns the slot until it finishes, independently of the iterator.
                executor.shutdown(wait=False)

            yield (
                gr.skip(),
                gr.skip(),
                render_status("running", revision=revision, config_index=config_index),
                gr.update(interactive=False),
                gr.update(active=False),
            )
            while True:
                try:
                    progress = events.get(timeout=1)
                except Empty:
                    # Let Gradio observe disconnects and close this run's iterator
                    # even when a long step sends no progress.
                    yield (gr.skip(),) * 5
                    continue

                if progress is None:
                    break

                if revision != session["revision"]:
                    yield (gr.skip(),) * 5
                    continue

                yield (
                    gr.skip(),
                    gr.skip(),
                    render_status("running", progress=progress, revision=revision, config_index=config_index),
                    gr.skip(),
                    gr.skip(),
                )

            result = task.result()
            if cancel_event.is_set():
                raise InferenceCancelledError("Inference was cancelled.")

            outputs = (
                result["overview"],
                render_workspace(
                    result["workspace"],
                    session["waveform"],
                    display_metadata.get("translations"),
                    overview=result["overview"],
                    complete=True,
                    revision=revision,
                ),
                render_status("complete"),
            )
        except GeneratorExit:
            cancel_event.set()
            raise
        except InferenceCancelledError:
            cancel_event.set()
        except Exception as exc:
            outputs = (
                render_prediction_overview(None),
                render_workspace({}, session["waveform"], revision=revision),
                render_status(
                    "error",
                    f"{type(exc).__name__}: {exc}",
                    str(exc).split("\n", 1)[0] or type(exc).__name__,
                    reason_key="status.mps_unavailable" if isinstance(exc, MPSUnavailableError) else "",
                ),
            )
        finally:
            if task is None:
                inference_slot.release()
                release_closed_pipeline()

        # A reset can replace the selection while inference runs.
        status, button, timer = run_controls(session)
        if cancel_event.is_set() or revision != session["revision"]:
            yield gr.skip(), gr.skip(), status, button, timer
            return

        yield *outputs[:2], status if session["waiting_for_run"] else outputs[2], button, timer

    def select_sample(
        input_path: str | None, config_path: str | None, session: dict[str, Any], event: gr.EventData
    ) -> tuple[Any, Any]:
        data = event._data if isinstance(event._data, dict) else {}
        sample_id, order = data.get("sample_id"), data.get("order")
        if (input_path, config_path) != session["selection"]:
            return gr.skip(), gr.skip()

        if not isinstance(sample_id, str) or type(order) is not int:
            return gr.skip(), sample_error

        if order <= session.get("sample_order", 0):
            return gr.skip(), gr.skip()

        session["sample_order"] = order
        sample = samples.get(config_path, {}).get(sample_id)
        if sample is None:
            session.pop("sample_request", None)
            return gr.skip(), sample_error

        session["sample_request"] = order
        try:
            with as_file(sample.video) as path:
                if not path.is_file():
                    raise FileNotFoundError(path)

                # Materialize packaged resources until Gradio has its own copy.
                cached = video.move_resource_to_block_cache(path)
                if cached and which("ffprobe") and not video.get_video_duration_ffprobe(cached):
                    raise ValueError("Invalid demonstration video.")

                prepared = video.postprocess(cached)
                selected = prepared.path if prepared else None
        except (OSError, ValueError, RuntimeError, SubprocessError):
            selected = None

        if session.get("sample_request") != order:
            return gr.skip(), gr.skip()

        if selected:
            # Keep Run gated until the new Video value has passed through reset.
            return selected, ""

        session.pop("sample_request")
        return gr.skip(), sample_error

    def reset_gallery(input_path: str | None, config_path: str | None, session: dict[str, Any]) -> tuple[Any, ...]:
        updates = reset(input_path, config_path, session)
        if updates[0] == gr.skip():
            return (*updates, gr.skip(), gr.skip())

        return (*updates, galleries.get(config_path, ""), "")

    with StudioBlocks(title="Chimera ML Studio", fill_width=True) as demo:
        session = gr.State(
            {
                "revision": 0,
                "selection": (None, initial_config),
                "waveform": empty_waveform,
                "waveform_path": None,
                "waiting_for_run": False,
            }
        )
        with gr.Row(elem_classes="studio-topbar"):
            gr.HTML(
                render_template(
                    "header.html",
                    {
                        "config_names": json.dumps(
                            [
                                [
                                    label,
                                    {
                                        lang: labels["name"]
                                        for lang, labels in metadata.get(path, {}).get("translations", {}).items()
                                        if "name" in labels
                                    },
                                ]
                                for label, path in choices
                            ]
                        ),
                        "config_steps": json.dumps(
                            [
                                [metadata.get(path, {}).get(key, {}) for key in ("step_translations", "step_names")]
                                for _, path in choices
                            ]
                        ),
                    },
                ),
                elem_id="studio-brand",
            )
            config = gr.Dropdown(
                choices=choices or [("—", "")],
                value=initial_config if choices else "",
                interactive=bool(choices),
                label="Inference configuration",
                scale=0,
                min_width=240,
                elem_id="studio-config",
            )
            device = gr.Dropdown(
                choices=[
                    ("Auto", "auto"),
                    ("CPU", "cpu"),
                    ("CUDA", "cuda"),
                    ("MPS", "mps"),
                ],
                value="auto",
                label="Device",
                scale=0,
                min_width=85,
                elem_id="studio-device",
            )
            run_button = gr.Button(
                "Run inference",
                variant="primary",
                scale=0,
                min_width=130,
                elem_id="studio-run",
                interactive=False,
            )
            status = gr.HTML(render_status(initial_phase), elem_id="studio-status-area")

            gr.HTML(
                '<div class="studio-preferences">'
                '<button type="button" data-studio-theme aria-label="Switch color theme" title="Switch color theme">'
                '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">'
                '<path d="M20 15.5A8.5 8.5 0 0 1 8.5 4 8.5 8.5 0 1 0 20 15.5Z" '
                'fill="none" stroke="currentColor" stroke-width="1.7"/></svg></button>'
                '<button type="button" data-studio-language aria-label="Switch language" '
                'data-i18n-aria-label="settings.switch_language" title="Switch language" '
                'data-i18n-title="settings.switch_language">EN</button>'
                "</div>",
                elem_id="studio-preferences",
            )

        with gr.Column(elem_classes="studio-viewport-stage"):
            with gr.Column(elem_classes="studio-screens-track"):
                with (
                    gr.Column(elem_id="studio-screen-overview", elem_classes="studio-screen"),
                    gr.Column(elem_classes=["studio-overview-inner", "studio-screen-inner"]),
                ):
                    if not choices and not diagnostics:
                        gr.HTML(
                            '<p><span data-i18n="help.install_plugin">'
                            "Install an example plugin to run inference.</span> "
                            '<a href="https://chimera-ml.readthedocs.io/en/latest/inference/studio/" '
                            'data-i18n="help.studio_quick_start">Studio Quick Start</a></p>'
                        )

                    with gr.Row(elem_classes="studio-main-area"):
                        with gr.Column(scale=1, elem_classes="studio-video-column"):
                            video = gr.Video(label="Source video", elem_id="studio-video", height=340)
                            if samples:
                                gallery = gr.HTML(
                                    galleries.get(initial_config, ""),
                                    elem_id="studio-gallery",
                                    js_on_load="""
                                        element.addEventListener('click', event => {
                                            const card = event.target.closest('[data-studio-sample]');
                                            if (!card) return;
                                            const studio = element.closest('.gradio-container');
                                            const order = Number(studio.dataset.studioSampleOrder || 0) + 1;
                                            studio.dataset.studioSampleOrder = order;
                                            trigger('click', {sample_id: card.dataset.studioSample, order});
                                        });
                                    """,
                                )
                                gallery_notice = gr.HTML("", elem_id="studio-gallery-notice")

                        with gr.Column(scale=1, elem_classes="studio-overview-column"):
                            overview = gr.HTML(value="", elem_id="studio-overview")

                    gr.HTML(
                        '<button type="button" class="studio-screen-nav studio-primary-cta" '
                        'data-studio-section="analysis"><span data-i18n="nav.view_analysis">View analysis</span>'
                        '<span class="studio-nav-circle" aria-hidden="true">↓</span></button>',
                        elem_id="studio-overview-nav",
                    )

                with gr.Column(elem_id="studio-screen-analysis", elem_classes="studio-screen"):
                    timeline = gr.HTML(
                        value=render_workspace({}, empty_waveform),
                        elem_id="studio-workspace",
                        elem_classes="studio-screen-inner",
                    )

            gr.HTML(render_template("frame_preview.html", {}), elem_id="studio-frame-preview")

        gr.HTML(render_template("navigation.html", {}), elem_id="studio-footer")
        busy_timer = gr.Timer(value=0.5, active=False)
        controls = [status, run_button, busy_timer]
        outputs = [overview, timeline, *controls]
        selection_inputs = [video, config, session]
        video.change(reset, inputs=selection_inputs, outputs=outputs, queue=False, show_progress="hidden")

        if samples:
            config.change(
                reset_gallery,
                inputs=selection_inputs,
                outputs=[*outputs, gallery, gallery_notice],
                queue=False,
                show_progress="hidden",
            )
            video.change(lambda: "", outputs=gallery_notice, queue=False, show_progress="hidden")
            gallery.click(
                select_sample,
                inputs=selection_inputs,
                outputs=[video, gallery_notice],
                trigger_mode="multiple",
                concurrency_limit=None,
                show_progress="hidden",
            )
        else:
            config.change(reset, inputs=selection_inputs, outputs=outputs, queue=False, show_progress="hidden")

        run_button.click(
            execute,
            inputs=[video, config, device, session],
            outputs=outputs,
            concurrency_limit=None,
            show_progress="hidden",
        )
        busy_timer.tick(refresh_run_controls, inputs=[session], outputs=controls, queue=False, show_progress="hidden")
        demo.load(run_controls, inputs=[session], outputs=controls, queue=False, show_progress="hidden")
        demo.load(None, js=load_timeline_js())

    return demo


def launch_studio(
    config_paths: list[str] | None = None,
    *,
    search_root: str | Path = "examples",
    host: str | None = None,
    port: int | None = None,
    share: bool = False,
) -> None:
    """Build and launch the Studio app."""
    demo = create_demo(config_paths, search_root=search_root)
    kwargs: dict[str, Any] = {"share": share, "css": load_studio_css(), "head": load_studio_head()}
    if host is not None:
        kwargs["server_name"] = host

    if port is not None:
        kwargs["server_port"] = port

    try:
        demo.launch(**kwargs)
    finally:
        demo.close(verbose=False)
