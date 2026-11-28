"""Gradio application for Chimera ML Studio."""

import json
from pathlib import Path
from typing import Any

from .inference import discover_inference_configs, json_safe, run_inference
from .predictions import build_prediction_overview, extract_timeline, render_prediction_overview
from .timeline import (
    build_timeline_html,
    build_xai_timeline_html,
    load_studio_css,
    load_studio_head,
    load_timeline_js,
    render_template,
)
from .xai import extract_xai_timeline, render_current_segment, render_xai_overview

__all__ = [
    "build_prediction_overview",
    "build_timeline_html",
    "build_xai_timeline_html",
    "create_demo",
    "discover_inference_configs",
    "extract_timeline",
    "extract_xai_timeline",
    "json_safe",
    "launch_studio",
    "render_current_segment",
    "render_prediction_overview",
    "render_xai_overview",
    "run_inference",
    "timeline_sync_js",
]


def timeline_sync_js() -> str:
    """Return the packaged browser synchronization script."""
    return load_timeline_js()


def create_demo(config_paths: list[str] | None = None, *, search_root: str | Path = "examples") -> Any:
    """Build the Studio Gradio app; Gradio is imported only when called."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Studio requires Gradio. Install it with: pip install 'chimera-ml[studio]'") from exc

    choices = config_paths or discover_inference_configs(search_root)

    def execute(
        input_path: str | None, config_path: str | None, device: str
    ) -> tuple[Any, Any, str, str, str, str, str, str, str]:
        if not input_path:
            return None, None, "", "", "", "", "", "Select a video before starting inference.", "Waiting for input"

        if not config_path:
            return None, None, "", "", "", "", "", "Select an inference YAML configuration.", "Select a configuration"

        try:
            result = run_inference(input_path, config_path, device=device)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return None, None, "", "", "", "", "", message, "Failed — see technical data"

        prediction_timeline = (
            {"fusion": result["timeline"]["fusion"]}
            if "fusion" in result["timeline"]
            else extract_timeline({}, result["predictions"])
        )
        timeline_end = max(
            [
                result.get("timeline_duration") or 0.0,
                *(
                    point["end"]
                    for timeline_data in (prediction_timeline, result["xai_timeline"])
                    for series in timeline_data.values()
                    for points in series.values()
                    for point in points
                ),
            ]
        )

        return (
            render_prediction_overview(result["predictions"]),
            result["predictions"],
            build_timeline_html(prediction_timeline, timeline_end),
            render_xai_overview(result.get("xai")),
            build_xai_timeline_html(
                result["xai_timeline"],
                0.0,
                timeline_end,
                output_metadata=(result.get("xai") or {}).get("output_metadata"),
            ),
            render_current_segment(
                result.get("xai"),
                prediction_timeline,
                result["xai_timeline"],
                result.get("xai_sample_ranges"),
            ),
            json.dumps(result["artifacts"], indent=2, ensure_ascii=False),
            "",
            "Inference complete",
        )

    with gr.Blocks(title="Chimera ML Studio", fill_width=True) as demo:
        gr.HTML(render_template("header.html", {}))
        with gr.Row(elem_classes="studio-topbar"):
            config = gr.Dropdown(
                choices=choices,
                value=choices[0] if choices else None,
                label="Inference configuration",
                scale=5,
                min_width=240,
            )
            device = gr.Dropdown(choices=["auto", "cpu", "cuda"], value="auto", label="Device", scale=1, min_width=100)
            run_button = gr.Button("Run inference", variant="primary", scale=1, min_width=150, elem_id="studio-run")
            status = gr.Markdown("Ready", elem_id="studio-status")

        with gr.Row(elem_classes="studio-main-area"):
            with gr.Column(scale=1, elem_classes="studio-video-column"):
                video = gr.Video(label="Source video", elem_id="studio-video", height=330)

            with gr.Column(scale=1, elem_classes="studio-overview-column"):
                gr.Markdown("## Prediction Overview\nFinal multimodal predictions", elem_classes="studio-section-title")
                overview = gr.HTML(value=render_prediction_overview(None), elem_id="studio-overview")

        gr.Markdown("## Prediction Timeline", elem_classes="studio-section-title")
        timeline = gr.HTML(value=build_timeline_html({}), elem_id="studio-timeline")
        gr.Markdown("## XAI Timeline", elem_classes="studio-section-title")
        xai_timeline = gr.HTML(value=build_xai_timeline_html({}), elem_id="studio-xai-timeline")

        current_segment = gr.HTML(
            value=render_current_segment(None, {}, {}),
            elem_id="studio-current-segment",
        )

        with gr.Accordion("Technical data & full XAI artifact", open=False):
            xai_overview = gr.HTML(value=render_xai_overview(None), elem_id="studio-xai-overview")
            raw_predictions = gr.JSON(label="Raw predictions")
            artifacts = gr.Code(label="Raw inference artifacts", language="json")
            errors = gr.Textbox(label="Diagnostics and errors", interactive=False)

        run_button.click(
            lambda: ("Running inference…", gr.update(interactive=False)), outputs=[status, run_button]
        ).then(
            execute,
            inputs=[video, config, device],
            outputs=[
                overview,
                raw_predictions,
                timeline,
                xai_overview,
                xai_timeline,
                current_segment,
                artifacts,
                errors,
                status,
            ],
        ).then(lambda: gr.update(interactive=True), outputs=run_button)
        demo.load(None, js=timeline_sync_js())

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
