"""Capture time read from EXIF on generated files."""
from datetime import datetime

from PIL import Image

from photocull.metadata.exif import capture_time


def _exif(original=None, subsec=None, changed=None):
    exif = Image.Exif()
    exif[0x010F] = "TestMake"
    if changed:
        exif[0x0132] = changed
    sub = exif.get_ifd(0x8769)
    if original:
        sub[0x9003] = original
    if subsec:
        sub[0x9291] = subsec
    return exif


def test_jpeg_original_time_with_subseconds(tmp_path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(path, exif=_exif("2025:05:28 11:13:52", "85"))
    assert capture_time(path) == datetime(2025, 5, 28, 11, 13, 52, 850000)


def _tiff(order: str) -> bytes:
    """A minimal TIFF laid out like a NEF header: IFD0 -> Exif IFD -> DateTimeOriginal, SubSec.

    Built by hand because Pillow's TIFF writer leaves out the Exif sub-IFD.
    """
    import struct

    pack = lambda fmt, *v: struct.pack(order + fmt, *v)
    text = b"2024:01:03 05:51:49\x00"
    ifd0_at, exif_at, text_at = 8, 8 + 2 + 12 + 4, 8 + 2 + 12 + 4 + 2 + 24 + 4
    data = (b"II*\x00" if order == "<" else b"MM\x00*") + pack("I", ifd0_at)
    data += pack("H", 1) + pack("HHII", 0x8769, 4, 1, exif_at) + pack("I", 0)
    data += pack("H", 2)
    data += pack("HHII", 0x9003, 2, len(text), text_at)
    data += pack("HHI", 0x9291, 2, 3) + b"05\x00\x00"
    data += pack("I", 0) + text
    return data


def test_tiff_based_raw_layout_both_byte_orders(tmp_path):
    for order in "<>":  # NEF and DNG are TIFF files; Nikon uses little-endian, others big
        path = tmp_path / f"a{order == '<'}.NEF"
        path.write_bytes(_tiff(order))
        assert capture_time(path) == datetime(2024, 1, 3, 5, 51, 49, 50000)


def test_falls_back_to_ifd0_datetime(tmp_path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(path, exif=_exif(changed="2023:07:01 08:00:00"))
    assert capture_time(path) == datetime(2023, 7, 1, 8, 0, 0)


def test_no_exif_or_not_an_image(tmp_path):
    plain = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(plain)
    other = tmp_path / "a.NEF"
    other.write_bytes(b"raw")
    assert capture_time(plain) is None
    assert capture_time(other) is None
    assert capture_time(tmp_path / "missing.jpg") is None


def test_fill_bytes_before_a_marker_are_skipped(tmp_path):
    """Review M-4: one or more 0xFF fill bytes may precede any JPEG marker."""
    path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(path, exif=_exif("2025:05:28 11:13:52"))
    data = path.read_bytes()
    path.write_bytes(data[:2] + b"\xff\xff" + data[2:])
    assert capture_time(path) == datetime(2025, 5, 28, 11, 13, 52)
