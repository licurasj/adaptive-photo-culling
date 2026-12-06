"""Read and write a frame's star rating.

Where ratings live:
- JPEG: the XMP packet embedded in the file (xmp:Rating).
- RAW:  an .xmp sidecar next to the file. The RAW file itself is only ever read.
        `stem.xmp` (Adobe naming) and `stem.EXT.xmp` (digiKam's default naming)
        are both read; a rating made in the camera is read from the RAW's own
        embedded XMP when there is no sidecar rating.

This module is the only place that writes to photograph files or sidecars.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from photocull.core.frames import Frame
from photocull.metadata import jpeg, xmp

_RAW_HEAD_BYTES = 4 * 1024 * 1024  # embedded XMP sits near the start of a RAW file
TEMP_SUFFIX = ".photocull-tmp"


@dataclass(frozen=True)
class RatingInfo:
    rating: int  # -1 rejected, 0 unrated, 1..5 stars
    sources: dict[str, int]  # where each rating was found, for display
    consistent: bool  # False when the sources disagree


def sidecar_paths(raw: Path) -> tuple[Path, Path]:
    """(Adobe-style, digiKam-style) sidecar paths for a RAW file."""
    return raw.with_suffix(".xmp"), raw.with_name(raw.name + ".xmp")


def _safe_rating(packet: bytes | None) -> int | None:
    if packet is None:
        return None
    try:
        return xmp.get_rating(packet)
    except xmp.XmpError:
        return None


def read_jpeg_rating(path: Path) -> int | None:
    try:
        return _safe_rating(jpeg.read_xmp_packet(path.read_bytes()))
    except (OSError, jpeg.JpegError):
        return None


def read_raw_ratings(path: Path) -> dict[str, int]:
    found: dict[str, int] = {}
    for sidecar in sidecar_paths(path):
        if sidecar.is_file():
            value = _safe_rating(sidecar.read_bytes())
            if value is not None:
                found[sidecar.name] = value
    try:
        with path.open("rb") as handle:
            head = handle.read(_RAW_HEAD_BYTES)
    except OSError:
        head = b""
    value = _safe_rating(xmp.find_packet(head))
    if value is not None:
        found[f"{path.name} (embedded)"] = value
    return found


def read_rating(frame: Frame) -> RatingInfo:
    """Rating of a frame. Order: JPEG, RAW sidecars, RAW embedded; 0 when none."""
    sources: dict[str, int] = {}
    if frame.jpeg is not None:
        value = read_jpeg_rating(frame.jpeg)
        if value is not None:
            sources[frame.jpeg.name] = value
    if frame.raw is not None:
        sources.update(read_raw_ratings(frame.raw))
    values = list(sources.values())
    # An embedded RAW rating is superseded by a sidecar, so it does not count as a conflict.
    deciding = [v for k, v in sources.items() if not k.endswith("(embedded)")] or values
    return RatingInfo(
        rating=values[0] if values else 0,
        sources=sources,
        consistent=len(set(deciding)) <= 1,
    )


def _replace_file(path: Path, data: bytes) -> None:
    """Write data to path through a new temporary file in the same folder.

    The temporary file gets a unique name and is created exclusively, so no existing
    file is ever truncated; on failure only that file is removed.
    """
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=TEMP_SUFFIX, dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def write_jpeg_rating(path: Path, rating: int) -> None:
    original = path.read_bytes()
    packet = xmp.set_rating(jpeg.read_xmp_packet(original), rating)
    updated = jpeg.replace_xmp_packet(original, packet)
    if xmp.get_rating(jpeg.read_xmp_packet(updated)) != rating:
        raise jpeg.JpegError(f"rating did not verify for {path.name}; file left unchanged")
    _replace_file(path, updated)


def write_raw_rating(path: Path, rating: int) -> list[Path]:
    """Write the rating to the RAW's sidecar(s); returns the sidecars written."""
    existing = [p for p in sidecar_paths(path) if p.is_file()]
    targets = existing or [sidecar_paths(path)[0]]
    for sidecar in targets:
        current = sidecar.read_bytes() if sidecar.is_file() else None
        _replace_file(sidecar, xmp.set_rating(current, rating))
    return targets


def write_rating(frame: Frame, rating: int) -> list[Path]:
    """Set the rating on every file of the frame; returns the files written."""
    written: list[Path] = []
    if frame.jpeg is not None:
        write_jpeg_rating(frame.jpeg, rating)
        written.append(frame.jpeg)
    if frame.raw is not None:
        written.extend(write_raw_rating(frame.raw, rating))
    return written
