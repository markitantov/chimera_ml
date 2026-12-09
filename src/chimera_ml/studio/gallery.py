"""Presentation of plugin-provided demonstration videos."""

from base64 import b64encode
from collections.abc import Mapping
from pathlib import Path

from .config import SampleSpec
from .timeline import render_template


def render_gallery(samples: Mapping[str, SampleSpec], labels: Mapping[str, str]) -> str:
    """Render filenames and bounded still images without opening any video."""
    cards = []
    for sample in samples.values():
        image = None
        if sample.preview is not None:
            media_type = {
                ".jpg": "jpeg",
                ".jpeg": "jpeg",
                ".png": "png",
                ".webp": "webp",
            }.get(Path(sample.preview.name).suffix.lower())
            if media_type:
                try:
                    with sample.preview.open("rb") as resource:
                        data = resource.read(256 * 1024 + 1)

                    if data and len(data) <= 256 * 1024:
                        image = f"data:image/{media_type};base64,{b64encode(data).decode('ascii')}"
                except OSError:
                    pass

        cards.append((sample.id, sample.video.name, image))

    return render_template("gallery.html", {"cards": cards, "labels": labels}) if cards else ""
