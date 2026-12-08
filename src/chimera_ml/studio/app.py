"""Gradio application for Chimera ML Studio."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .discovery import discover_tasks
from .inference import run_inference
from .predictions import render_prediction_overview
from .timeline import (
    load_studio_css,
    load_studio_head,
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

    choices, diagnostics = discover_tasks(config_paths, search_root=search_root)
    initial_config = choices[0][1] if choices else None

    empty_waveform = {"peaks": [], "status": "Upload a video to inspect its audio track."}

    def reset(input_path: str | None, config_path: str | None, session: dict[str, Any]) -> tuple[Any, ...]:
        session["revision"] += 1
        revision = session["revision"]
        session["selection"] = (input_path, config_path)
        if input_path != session["waveform_path"]:
            session["waveform"] = empty_waveform
            waveform = extract_waveform(input_path) if input_path else empty_waveform
            if revision != session["revision"]:
                return (gr.skip(),) * 5

            session["waveform"] = waveform
            session["waveform_path"] = input_path

        return (
            render_prediction_overview(None),
            render_workspace({}, session["waveform"]),
            "",
            "Ready" if input_path else "Waiting for input",
            gr.update(interactive=bool(choices)),
        )

    def execute(
        input_path: str | None, config_path: str | None, device: str, session: dict[str, Any]
    ) -> Iterator[tuple[Any, ...]]:
        revision = session["revision"]
        if (input_path, config_path) != session["selection"]:
            yield (gr.skip(),) * 5
            return

        if not input_path or not config_path:
            message = (
                "Select a video before starting inference."
                if not input_path
                else "Select an inference YAML configuration."
            )
            yield (*((gr.skip(),) * 2), message, "Waiting for input", gr.update(interactive=bool(choices)))
            return

        yield (*((gr.skip(),) * 3), "Running inference…", gr.update(interactive=False))
        try:
            result = run_inference(input_path, config_path, device=device)
            outputs = (
                result["overview"],
                render_workspace(result["workspace"], session["waveform"]),
                "",
                "Inference complete",
                gr.update(interactive=bool(choices)),
            )
        except Exception as exc:
            outputs = (
                render_prediction_overview(None),
                render_workspace({}, session["waveform"]),
                f"{type(exc).__name__}: {exc}",
                "Failed — see diagnostics",
                gr.update(interactive=bool(choices)),
            )

        # A reset mutates this session's state even while inference is running.
        yield outputs if revision == session["revision"] else (gr.skip(),) * 5

    with gr.Blocks(title="Chimera ML Studio", fill_width=True) as demo:
        session = gr.State(
            {
                "revision": 0,
                "selection": (None, initial_config),
                "waveform": empty_waveform,
                "waveform_path": None,
            }
        )
        with gr.Row(elem_classes="studio-topbar"):
            gr.HTML(render_template("header.html", {}), elem_id="studio-brand")
            config = gr.Dropdown(
                choices=choices or [("No inference tasks found", "")],
                value=initial_config if choices else "",
                interactive=bool(choices),
                label="Inference configuration",
                scale=0,
                min_width=240,
                elem_id="studio-config",
            )
            device = gr.Dropdown(
                choices=[("Auto", "auto"), ("CPU", "cpu"), ("CUDA", "cuda")],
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
                interactive=bool(choices),
            )
            with gr.Column(scale=0, min_width=150, elem_id="studio-status-area"):
                status = gr.Markdown("Ready", elem_id="studio-status")
                errors = gr.Markdown(value="\n\n".join(diagnostics), elem_id="studio-errors")

            gr.HTML(
                '<div class="studio-preferences">'
                '<button type="button" data-studio-theme aria-label="Switch color theme" title="Switch color theme">'
                '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">'
                '<path d="M20 15.5A8.5 8.5 0 0 1 8.5 4 8.5 8.5 0 1 0 20 15.5Z" '
                'fill="none" stroke="currentColor" stroke-width="1.7"/></svg></button>'
                '<button type="button" data-studio-language aria-label="Switch language" '
                'title="Switch language">EN</button>'
                "</div>",
                elem_id="studio-preferences",
            )

        with gr.Column(elem_classes="studio-viewport-stage"), gr.Column(elem_classes="studio-screens-track"):
            with (
                gr.Column(elem_id="studio-screen-overview", elem_classes="studio-screen"),
                gr.Column(elem_classes=["studio-overview-inner", "studio-screen-inner"]),
            ):
                if not choices:
                    gr.HTML(
                        '<p><span data-i18n="No inference tasks found. Install an example plugin.">'
                        "No inference tasks found. Install an example plugin.</span> "
                        '<a href="https://chimera-ml.readthedocs.io/en/latest/inference/studio/" '
                        'data-i18n="Studio Quick Start">Studio Quick Start</a></p>'
                    )

                with gr.Row(elem_classes="studio-main-area"):
                    with gr.Column(scale=1, elem_classes="studio-video-column"):
                        video = gr.Video(label="Source video", elem_id="studio-video", height=340)

                    with gr.Column(scale=1, elem_classes="studio-overview-column"):
                        overview = gr.HTML(value=render_prediction_overview(None), elem_id="studio-overview")

                gr.HTML(
                    '<button type="button" class="studio-screen-nav studio-primary-cta" '
                    'data-studio-section="analysis"><span data-i18n="View analysis">View analysis</span>'
                    '<span class="studio-nav-circle" aria-hidden="true">↓</span></button>',
                    elem_id="studio-overview-nav",
                )

            with gr.Column(elem_id="studio-screen-analysis", elem_classes="studio-screen"):
                timeline = gr.HTML(
                    value=render_workspace({}, empty_waveform),
                    elem_id="studio-workspace",
                    elem_classes="studio-screen-inner",
                )

        gr.HTML(render_template("navigation.html", {}), elem_id="studio-footer")
        outputs = [overview, timeline, errors, status, run_button]
        for source in (video, config):
            source.change(reset, inputs=[video, config, session], outputs=outputs, queue=False, show_progress="hidden")

        run_button.click(execute, inputs=[video, config, device, session], outputs=outputs, show_progress="hidden")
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

    demo.launch(**kwargs)
