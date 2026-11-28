"""Packaged presentation assets and interval data for the Plotly workspace."""

import json
from importlib import resources
from typing import Any


def render_template(template_name: str, context: dict[str, Any]) -> str:
    """Render a packaged Studio template with escaped dynamic values."""
    from jinja2 import DictLoader, Environment, select_autoescape

    resource = resources.files("chimera_ml.studio").joinpath("assets", "templates", template_name)
    source = resource.read_text(encoding="utf-8")
    environment = Environment(loader=DictLoader({template_name: source}), autoescape=select_autoescape(("html", "xml")))
    return environment.get_template(template_name).render(**context)


def load_timeline_js() -> str:
    """Load browser synchronization code from package resources."""
    return resources.files("chimera_ml.studio").joinpath("assets", "js", "timeline.js").read_text(encoding="utf-8")


def load_studio_css() -> str:
    """Load Studio component styles from package resources."""
    return resources.files("chimera_ml.studio").joinpath("assets", "css", "studio.css").read_text(encoding="utf-8")


def load_studio_head() -> str:
    """Serve Plotly from the optional Python distribution, without a CDN."""
    from plotly.offline import get_plotlyjs

    return "<script>" + get_plotlyjs() + "</script>"


def humanize_output(name: str) -> str:
    """Make field paths readable without inventing output semantics or units."""
    if name.isdecimal():
        return f"Model output {name}"

    return " · ".join(part.replace("_", " ").strip().capitalize() for part in name.split("."))


def timeline_context(timeline: dict, start: float, end: float | None) -> dict[str, Any]:
    """Keep interval and missing-value data intact for browser-side plotting."""
    points = [point for outputs in timeline.values() for series in outputs.values() for point in series]
    maximum = max([start + 1e-6, end or 0.0, *(point["end"] for point in points)])
    return {"data_json": json.dumps(timeline, separators=(",", ":")), "start": start, "end": maximum}


def build_xai_timeline_html(
    timeline: dict[str, dict[str, list[dict[str, Any]]]],
    start: float = 0.0,
    end: float | None = None,
    *,
    output_metadata: dict[str, dict[str, str]] | None = None,
) -> str:
    """Render a signed-delta chart host; never transform model deltas."""
    if not any(points for outputs in timeline.values() for points in outputs.values()):
        return '<div class="studio-empty-xai">No temporally linked XAI samples available.</div>'

    return render_template(
        "xai_timeline.html",
        {**timeline_context(timeline, start, end), "metadata_json": json.dumps(output_metadata or {})},
    )


def build_timeline_html(
    timeline: dict[str, dict[str, list[dict[str, float]]]], duration_sec: float | None = None
) -> str:
    """Render interval series without connecting gaps or overlapping windows."""
    if not any(points for outputs in timeline.values() for points in outputs.values()):
        return '<div class="studio-empty-timeline">No temporal predictions available.</div>'

    return render_template("prediction_timeline.html", timeline_context(timeline, 0.0, duration_sec))
