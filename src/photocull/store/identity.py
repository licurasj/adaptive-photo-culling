"""Content identity of photograph files.

A file is identified by a SHA-256 hash of its picture, not by its path, so a moved,
renamed or copied folder is recognised again. For a JPEG only the image data (from the
start-of-scan marker on) is hashed: rating writes by this app or by other programs
change the header segments, not the picture. A RAW file is hashed whole; this app never
writes to RAW files (ratings go to sidecars).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from photocull.core.frames import JPEG_EXTENSIONS
from photocull.metadata.jpeg import JpegError, scan_offset

_CHUNK = 1024 * 1024


def content_hash(path: Path) -> str:
    """Hex SHA-256 identity of one photograph file. Reads the file; never writes it."""
    path = Path(path)
    digest = hashlib.sha256()
    if path.suffix.lower() in JPEG_EXTENSIONS:
        data = path.read_bytes()
        try:
            start = scan_offset(data)
        except JpegError:  # damaged or not really a JPEG: identify by the whole file
            digest.update(b"file:")
            digest.update(data)
        else:
            digest.update(b"jpeg-scan:")
            digest.update(memoryview(data)[start:])
    else:
        digest.update(b"file:")
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                digest.update(chunk)
    return digest.hexdigest()
