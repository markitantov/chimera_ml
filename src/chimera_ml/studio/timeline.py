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


def load_studio_locales() -> dict[str, dict[str, str]]:
    """Read the built-in locales from the installed Studio package."""
    directory = resources.files("chimera_ml.studio").joinpath("assets", "locales")
    return {
        language: json.loads(directory.joinpath(f"{language}.json").read_text(encoding="utf-8"))
        for language in ("en", "ru")
    }


def load_timeline_js() -> str:
    """Assemble Gradio's browser callback from local package resources."""
    directory = resources.files("chimera_ml.studio").joinpath("assets", "js")
    modules = "\n".join(
        directory.joinpath(name).read_text(encoding="utf-8")
        for name in (
            "localization.js",
            "analysis.js",
            "charts.js",
            "gallery.js",
            "progress.js",
            "webcam.js",
            "navigation.js",
            "screens.js",
        )
    )
    source = directory.joinpath("timeline.js").read_text(encoding="utf-8")
    return source.replace("// __STUDIO_MODULES__", modules).replace(
        "__STUDIO_LOCALES__", json.dumps(load_studio_locales())
    )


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

    return ", ".join(part.replace("_", " ").strip().capitalize() for part in name.split("."))
