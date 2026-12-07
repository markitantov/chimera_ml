"""Packaged presentation assets and interval data for the Plotly workspace."""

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
