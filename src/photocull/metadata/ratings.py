"""Read and write a frame's star rating.

Where ratings live:
- JPEG: the XMP packet embedded in the file (xmp:Rating).
- RAW:  an .xmp sidecar next to the file. The RAW file itself is only ever read.
        `stem.xmp` (Adobe naming) and `stem.EXT.xmp` (digiKam's default naming)
        are both read, whatever their letter case; a rating made in the camera is
        read from the RAW's own embedded XMP when there is no sidecar rating.

A write prepares and checks the new bytes of every file of the frame before it
replaces any of them.

This module is the only place that writes to photograph files or sidecars.
"""
from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from photocull.core.frames import Frame
from photocull.metadata import jpeg, xmp

_RAW_HEAD_BYTES = 4 * 1024 * 1024  # embedded XMP sits near the start of a RAW file
TEMP_SUFFIX = ".photocull-tmp"
# Windows refuses to replace a file while any other handle has it open (a viewer,
# an indexer, antivirus). Such handles are usually short-lived, so wait and retry.
REPLACE_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)  # seconds; about 1.6 s in all


@dataclass(frozen=True)
class RatingInfo:
    rating: int  # -1 rejected, 0 unrated, 1..5 stars
    sources: dict[str, int]  # where each rating was found, for display
    consistent: bool  # False when the sources disagree


def sidecar_paths(raw: Path) -> tuple[Path, Path]:
    """(Adobe-style, digiKam-style) sidecar paths for a RAW file."""
    return raw.with_suffix(".xmp"), raw.with_name(raw.name + ".xmp")


@lru_cache(maxsize=4)
def _listing(folder: str, _mtime_ns: int) -> dict[str, tuple[Path, ...]]:
    """Files of a folder by case-folded name; cached until the folder changes."""
    found: dict[str, list[Path]] = {}
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_file():
                found.setdefault(entry.name.casefold(), []).append(Path(entry.path))
    return {name: tuple(sorted(paths)) for name, paths in found.items()}


def find_sidecars(raw: Path) -> list[Path]:
    """Existing sidecars of a RAW file, Adobe-style first. Letter case is ignored."""
    try:
        listing = _listing(str(raw.parent), raw.parent.stat().st_mtime_ns)
    except OSError:
        return []
    found: list[Path] = []
    for wanted in sidecar_paths(raw):
        found.extend(listing.get(wanted.name.casefold(), ()))
    return found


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
    for sidecar in find_sidecars(path):
        try:
            value = _safe_rating(sidecar.read_bytes())
        except OSError:
            value = None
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
    sidecar_rated = False
    if frame.raw is not None:
        raw_sources = read_raw_ratings(frame.raw)
        sidecar_rated = any(not k.endswith("(embedded)") for k in raw_sources)
        sources.update(raw_sources)
    values = list(sources.values())
    # A RAW sidecar supersedes the RAW's embedded rating, so only then is the embedded
    # value left out of the comparison; against a JPEG alone it still counts.
    deciding = [
        v for k, v in sources.items() if not (sidecar_rated and k.endswith("(embedded)"))
    ]
    return RatingInfo(
        rating=values[0] if values else 0,
        sources=sources,
        consistent=len(set(deciding)) <= 1,
    )


class PartialWriteError(OSError):
    """Some files of a frame got the new rating and one did not."""

    def __init__(self, written: list[Path], failed: Path, cause: BaseException):
        self.written, self.failed, self.cause = written, failed, cause
        done = ", ".join(p.name for p in written)
        super().__init__(f"written to {done} but not to {failed.name}: {cause}")


def _replace(temp: Path, path: Path) -> None:
    for delay in REPLACE_RETRY_DELAYS:
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(temp, path)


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
        _replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _jpeg_edit(path: Path, rating: int) -> tuple[Path, bytes]:
    original = path.read_bytes()
    packet = xmp.set_rating(jpeg.read_xmp_packet(original), rating)
    updated = jpeg.replace_xmp_packet(original, packet)
    if xmp.get_rating(jpeg.read_xmp_packet(updated)) != rating:
        raise jpeg.JpegError(f"rating did not verify for {path.name}; file left unchanged")
    return path, updated


def _sidecar_edits(raw: Path, rating: int) -> list[tuple[Path, bytes]]:
    targets = find_sidecars(raw) or [sidecar_paths(raw)[0]]
    edits = []
    for sidecar in targets:
        current = sidecar.read_bytes() if sidecar.is_file() else None
        edits.append((sidecar, xmp.set_rating(current, rating)))
    return edits


def _apply(edits: list[tuple[Path, bytes]]) -> list[Path]:
    written: list[Path] = []
    for path, data in edits:
        try:
            _replace_file(path, data)
        except Exception as exc:
            if written:
                raise PartialWriteError(written, path, exc) from exc
            raise
        written.append(path)
    return written


def rating_files(frame: Frame) -> list[Path]:
    """The files that hold a frame's rating: its JPEG, and its RAW's sidecars (the default
    sidecar when the RAW has none yet; that path does not exist until written)."""
    files = [frame.jpeg] if frame.jpeg is not None else []
    if frame.raw is not None:
        files += find_sidecars(frame.raw) or [sidecar_paths(frame.raw)[0]]
    return files


def read_file_rating(frame: Frame, path: Path) -> int | None:
    """The rating the app reads from one of the frame's rating files; None when it has none."""
    if path == frame.jpeg:
        return read_jpeg_rating(path)
    try:
        return _safe_rating(path.read_bytes())
    except OSError:
        return None


def write_rating_to(frame: Frame, rating: int, targets: list[Path]) -> list[Path]:
    """Set the rating in only these rating files of the frame (from rating_files); a sidecar
    that does not exist yet is created. Like write_rating, every new content is prepared and
    checked before any file is replaced; PartialWriteError says which files were written when a
    later replacement fails. Returns the files written."""
    allowed = rating_files(frame)
    edits = []
    for path in targets:
        if path not in allowed:
            raise ValueError(f"{path.name} is not a rating file of {frame.stem}")
        if path == frame.jpeg:
            edits.append(_jpeg_edit(path, rating))
        else:
            current = path.read_bytes() if path.is_file() else None
            edits.append((path, xmp.set_rating(current, rating)))
    return _apply(edits)


def write_jpeg_rating(path: Path, rating: int) -> None:
    _apply([_jpeg_edit(path, rating)])


def write_raw_rating(path: Path, rating: int) -> list[Path]:
    """Write the rating to the RAW's sidecar(s); returns the sidecars written."""
    return _apply(_sidecar_edits(path, rating))


def write_rating(frame: Frame, rating: int) -> list[Path]:
    """Set the rating on every file of the frame; returns the files written.

    Every new file content is prepared and checked first, so a file that cannot be
    edited stops the write before anything changes. If a replacement itself fails
    after others succeeded, PartialWriteError says which files have the new rating.
    """
    edits = []
    if frame.jpeg is not None:
        edits.append(_jpeg_edit(frame.jpeg, rating))
    if frame.raw is not None:
        edits.extend(_sidecar_edits(frame.raw, rating))
    return _apply(edits)
