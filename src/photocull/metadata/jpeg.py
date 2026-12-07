"""Find and replace the XMP packet inside a JPEG without touching anything else."""
from __future__ import annotations

XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
_MAX_SEGMENT_PAYLOAD = 65533  # the 2-byte length field counts itself


class JpegError(ValueError):
    """The file is not a JPEG this module can safely edit."""


def _segments(data: bytes):
    """Yield (marker, start, end) for each header segment before the image data."""
    if data[:2] != b"\xff\xd8":
        raise JpegError("not a JPEG file")
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            raise JpegError("unexpected data between JPEG segments")
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker == 0xDA or marker == 0xD9:  # start of scan / end of image
            return
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if length < 2 or pos + 2 + length > len(data):
            raise JpegError("damaged JPEG segment")
        yield marker, pos, pos + 2 + length
        pos += 2 + length
    raise JpegError("JPEG has no image data")


def read_xmp_packet(data: bytes) -> bytes | None:
    """The main XMP packet of a JPEG, or None."""
    for marker, start, end in _segments(data):
        if marker == 0xE1 and data[start + 4 : start + 4 + len(XMP_HEADER)] == XMP_HEADER:
            return data[start + 4 + len(XMP_HEADER) : end]
    return None


def replace_xmp_packet(data: bytes, packet: bytes) -> bytes:
    """Return the JPEG bytes with its XMP packet replaced (or added)."""
    payload = XMP_HEADER + packet
    if len(payload) > _MAX_SEGMENT_PAYLOAD:
        raise JpegError("XMP packet too large for one JPEG segment")
    segment = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload

    insert_at = 2
    for marker, start, end in _segments(data):
        if marker == 0xE1 and data[start + 4 : start + 4 + len(XMP_HEADER)] == XMP_HEADER:
            return data[:start] + segment + data[end:]
        # A new packet goes after the JFIF (APP0) and Exif (APP1) headers.
        if marker == 0xE0 or (marker == 0xE1 and data[start + 4 : start + 10] == b"Exif\x00\x00"):
            insert_at = end
    return data[:insert_at] + segment + data[insert_at:]


def scan_offset(data: bytes) -> int:
    """Offset of the start-of-scan marker: everything from here on is image data.

    Rating and other metadata edits change only the header segments before this point,
    so a hash of data[scan_offset(data):] identifies the picture across such edits.
    """
    pos = 2
    for _marker, _start, end in _segments(data):
        pos = end
    while pos + 1 < len(data) and data[pos] == 0xFF and data[pos + 1] == 0xFF:
        pos += 1  # fill bytes before the marker
    if data[pos : pos + 2] != b"\xff\xda":
        raise JpegError("JPEG has no image data")
    return pos
