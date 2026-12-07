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
        gr.HTML(render_template("header.html", {}))
        with gr.Row(elem_classes="studio-topbar"):
            config = gr.Dropdown(
                choices=choices or [("No inference tasks found", "")],
                value=initial_config if choices else "",
                interactive=bool(choices),
                label="Inference configuration",
                scale=5,
                min_width=240,
            )
            device = gr.Dropdown(choices=["auto", "cpu", "cuda"], value="auto", label="Device", scale=1, min_width=100)
            run_button = gr.Button(
                "Run inference",
                variant="primary",
                scale=1,
                min_width=150,
                elem_id="studio-run",
                interactive=bool(choices),
            )
            status = gr.Markdown("Ready", elem_id="studio-status")

        if not choices:
            gr.Markdown(
                "No inference tasks found. Install an example plugin. "
                "[Studio Quick Start](https://chimera-ml.readthedocs.io/en/latest/inference/studio/)"
            )

        with gr.Row(elem_classes="studio-main-area"):
            with gr.Column(scale=1, elem_classes="studio-video-column"):
                video = gr.Video(label="Source video", elem_id="studio-video", height=330)

            with gr.Column(scale=1, elem_classes="studio-overview-column"):
                gr.Markdown("## Prediction Overview\nFinal multimodal predictions", elem_classes="studio-section-title")
                overview = gr.HTML(value=render_prediction_overview(None), elem_id="studio-overview")

        timeline = gr.HTML(
            value=render_workspace({}, {"peaks": [], "status": "Upload a video to inspect its audio track."}),
            elem_id="studio-workspace",
        )
        with gr.Accordion("Diagnostics", open=bool(diagnostics)):
            errors = gr.Textbox(value="\n".join(diagnostics), label="Diagnostics and errors", interactive=False)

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
