"""Model previews: small upright JPEGs with all metadata removed.

The same settings as the backend trial: long edge 1024 px, quality 85, EXIF rotation
applied, no EXIF, XMP or ICC data in the output. A RAW-only frame uses the RAW file's
embedded JPEG preview (no demosaicing).
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

from photocull.core.frames import Frame

PREVIEW_SETTINGS = {
    "version": 1,
    "long_edge": 1024,
    "quality": 85,
    "resample": "lanczos",
    "exif_transpose": True,
    "metadata": "stripped",
}


def settings_key(settings: dict = PREVIEW_SETTINGS) -> str:
    """Short stable key for a settings dict (part of every cache key)."""
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class PreparedPreview:
    jpeg: bytes
    width: int
    height: int
    source: str  # "jpeg" or "raw-embedded"
    source_path: Path


def source_file(frame: Frame) -> tuple[Path, str]:
    """The file a frame's model preview is made from: its JPEG if any, else its RAW."""
    if frame.jpeg is not None:
        return frame.jpeg, "jpeg"
    return frame.raw, "raw-embedded"


def prepare_preview(frame: Frame, settings: dict = PREVIEW_SETTINGS) -> PreparedPreview:
    """Make the model preview of a frame in memory. Reads the original; never writes it."""
    from PIL import Image

    path, source = source_file(frame)
    image = _open_upright(frame)
    image.thumbnail((settings["long_edge"],) * 2, Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=settings["quality"])  # no exif/icc passed: stripped
    return PreparedPreview(out.getvalue(), image.width, image.height, source, path)


def _open_upright(frame: Frame):
    """The frame's preview source as an upright RGB PIL image at full size."""
    from PIL import Image, ImageOps

    path, source = source_file(frame)
    rotation = 0
    if source == "jpeg":
        data = path.read_bytes()  # read once, so no file handle stays open on the original
    else:
        from photocull.imaging.preview import raw_preview

        embedded = raw_preview(path)
        data, rotation = embedded.jpeg, embedded.rotation
    with Image.open(io.BytesIO(data)) as image:
        if image.getexif().get(0x0112, 1) != 1:
            rotation = 0  # the image's own orientation wins, as in the viewer
        upright = ImageOps.exif_transpose(image).convert("RGB")
    if rotation:
        upright = upright.rotate(-rotation, expand=True)  # PIL turns counter-clockwise
    return upright


def source_size(frame: Frame) -> tuple[int, int]:
    """Width and height in pixels of the frame's upright full-size source (what crops are cut
    from)."""
    return _open_upright(frame).size


def prepare_crop(frame: Frame, region: list[float], settings: dict = PREVIEW_SETTINGS) -> PreparedPreview:
    """Cut region [left, top, right, bottom] (fractions of the upright picture) from the
    full-size source and scale it down to the preview size if larger. Metadata stripped."""
    from PIL import Image

    image = _open_upright(frame)
    w, h = image.size
    left, top, right, bottom = region
    (x0, x1), (y0, y1) = _pixel_span(left, right, w), _pixel_span(top, bottom, h)
    crop = image.crop((x0, y0, x1, y1))
    edge = settings["long_edge"]
    crop.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    crop.save(out, "JPEG", quality=settings["quality"])
    path, source = source_file(frame)
    return PreparedPreview(out.getvalue(), crop.width, crop.height, source, path)


def _pixel_span(low: float, high: float, size: int) -> tuple[int, int]:
    """Pixel bounds of a span given as fractions of size: at least one pixel wide and always
    inside 0..size (moved inward at an edge), so a crop is never padding outside the frame."""
    start = min(max(round(low * size), 0), size - 1)
    return start, min(max(round(high * size), start + 1), size)
