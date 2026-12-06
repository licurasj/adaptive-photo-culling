"""Capture time from EXIF, read-only, for JPEG and TIFF-based RAW files (NEF, DNG, ...).

Only the start of the file is read: cameras put the EXIF block there.
"""
from __future__ import annotations

import struct
from datetime import datetime
from pathlib import Path

_HEAD_BYTES = 256 * 1024
_EXIF_IFD = 0x8769
_DATETIME = 0x0132  # IFD0: last changed, used only when the original time is missing
_DATETIME_ORIGINAL = 0x9003
_SUBSEC_ORIGINAL = 0x9291
_ASCII = 2


def _tiff_block(head: bytes) -> bytes | None:
    """The TIFF structure holding the EXIF data: inside the JPEG's Exif segment, or the file itself."""
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return head
    if head[:2] != b"\xff\xd8":
        return None
    pos = 2
    while pos + 4 <= len(head) and head[pos] == 0xFF:
        marker = head[pos + 1]
        if marker == 0xFF:  # fill byte before a marker
            pos += 1
            continue
        if marker in (0xDA, 0xD9):
            return None
        length = int.from_bytes(head[pos + 2 : pos + 4], "big")
        if marker == 0xE1 and head[pos + 4 : pos + 10] == b"Exif\x00\x00":
            return head[pos + 10 : pos + 2 + length]
        pos += 2 + length
    return None


def _entries(tiff: bytes, order: str, offset: int) -> dict[int, tuple[int, int, bytes]]:
    """Tag -> (type, count, 4-byte value field) for one IFD."""
    (count,) = struct.unpack_from(order + "H", tiff, offset)
    found = {}
    for i in range(count):
        tag, kind, n = struct.unpack_from(order + "HHI", tiff, offset + 2 + 12 * i)
        start = offset + 2 + 12 * i + 8
        found[tag] = (kind, n, tiff[start : start + 4])
    return found


def _ascii(tiff: bytes, order: str, entry) -> str | None:
    kind, n, field = entry
    if kind != _ASCII:
        return None
    if n <= 4:
        raw = field[:n]
    else:
        (at,) = struct.unpack(order + "I", field)
        raw = tiff[at : at + n]
        if len(raw) < n:
            return None
    return raw.split(b"\x00", 1)[0].decode("ascii", "replace").strip()


def capture_time(path: Path) -> datetime | None:
    """When the photograph was taken (EXIF DateTimeOriginal plus sub-seconds), or None."""
    try:
        with Path(path).open("rb") as handle:
            head = handle.read(_HEAD_BYTES)
        tiff = _tiff_block(head)
        if tiff is None or len(tiff) < 8:
            return None
        order = "<" if tiff[:2] == b"II" else ">"
        (ifd0,) = struct.unpack_from(order + "I", tiff, 4)
        main = _entries(tiff, order, ifd0)
        text, subsec = None, None
        if _EXIF_IFD in main:
            (exif_at,) = struct.unpack(order + "I", main[_EXIF_IFD][2])
            exif = _entries(tiff, order, exif_at)
            if _DATETIME_ORIGINAL in exif:
                text = _ascii(tiff, order, exif[_DATETIME_ORIGINAL])
            if _SUBSEC_ORIGINAL in exif:
                subsec = _ascii(tiff, order, exif[_SUBSEC_ORIGINAL])
        if not text and _DATETIME in main:
            text = _ascii(tiff, order, main[_DATETIME])
        if not text:
            return None
        when = datetime.strptime(text, "%Y:%m:%d %H:%M:%S")
        if subsec and subsec.isdigit():
            when = when.replace(microsecond=int((subsec + "000000")[:6]))
        return when
    except (OSError, struct.error, ValueError):
        return None
