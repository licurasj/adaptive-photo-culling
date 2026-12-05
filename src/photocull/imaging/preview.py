"""Embedded JPEG previews of RAW files (no demosaicing)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class PreviewError(RuntimeError):
    """No usable embedded preview."""


@dataclass(frozen=True)
class RawPreview:
    jpeg: bytes
    rotation: int  # degrees clockwise to turn the preview upright: 0, 90, 180 or 270


# LibRaw `sizes.flip`: 0 none, 3 = 180 degrees, 5 = 90 counter-clockwise, 6 = 90 clockwise.
_FLIP_TO_ROTATION = {0: 0, 3: 180, 5: 270, 6: 90}


def raw_preview(path: Path) -> RawPreview:
    """The embedded JPEG preview of a RAW file and the rotation it needs."""
    import rawpy  # imported here so the rest of the core works without it

    try:
        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
            flip = raw.sizes.flip
    except rawpy.LibRawError as exc:
        raise PreviewError(f"{path.name}: {exc}") from exc
    if thumb.format != rawpy.ThumbFormat.JPEG:
        raise PreviewError(f"{path.name}: embedded preview is not a JPEG")
    return RawPreview(jpeg=bytes(thumb.data), rotation=_FLIP_TO_ROTATION.get(flip, 0))
