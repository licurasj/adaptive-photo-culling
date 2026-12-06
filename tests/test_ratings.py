import hashlib
import io

from PIL import Image

from conftest import jpeg_bytes, make_jpeg
from photocull.core.frames import Frame, scan_folder
from photocull.metadata import jpeg, xmp
from photocull.metadata.ratings import read_rating, write_rating


def test_jpeg_round_trip_keeps_image_and_exif(jpeg_file):
    before = jpeg_file.read_bytes()
    pixels_before = Image.open(io.BytesIO(before)).tobytes()
    frame = Frame("IMG_0001", jpeg=jpeg_file)
    assert read_rating(frame).rating == 0

    write_rating(frame, 4)
    assert read_rating(frame).rating == 4
    write_rating(frame, 1)  # second write replaces, does not add a second packet
    after = jpeg_file.read_bytes()

    assert read_rating(frame).rating == 1
    assert after.count(jpeg.XMP_HEADER) == 1
    image = Image.open(io.BytesIO(after))
    assert image.tobytes() == pixels_before
    assert image.getexif()[0x0110] == "TestModel"
    # Removing the XMP segment gives back the original file byte for byte.
    start = after.index(jpeg.XMP_HEADER) - 4
    length = int.from_bytes(after[start + 2 : start + 4], "big")
    assert after[:start] + after[start + 2 + length :] == before
    assert not list(jpeg_file.parent.glob("*.photocull-tmp"))


def test_jpeg_without_exif_gets_packet_after_jfif(tmp_path):
    path = make_jpeg(tmp_path / "plain.jpg", exif=False)
    write_rating(Frame("plain", jpeg=path), 3)
    data = path.read_bytes()
    assert data[2:4] == b"\xff\xe0" and Image.open(io.BytesIO(data)).size == (64, 48)
    assert read_rating(Frame("plain", jpeg=path)).rating == 3


def test_raw_is_never_modified_and_rating_goes_to_sidecar(tmp_path):
    raw = tmp_path / "DSC_0371.NEF"
    raw.write_bytes(b"II*\x00" + b"\x00" * 64 + xmp.set_rating(None, 2) + jpeg_bytes())
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    make_jpeg(tmp_path / "DSC_0371.JPG")
    (frame,) = scan_folder(tmp_path)

    assert read_rating(frame).rating == 2  # in-camera rating embedded in the RAW

    written = write_rating(frame, 5)

    assert {p.name for p in written} == {"DSC_0371.JPG", "DSC_0371.xmp"}
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == digest
    info = read_rating(frame)
    assert info.rating == 5 and info.consistent
    assert info.sources == {
        "DSC_0371.JPG": 5,
        "DSC_0371.xmp": 5,
        "DSC_0371.NEF (embedded)": 2,
    }


def test_existing_digikam_style_sidecar_is_updated_not_duplicated(tmp_path):
    raw = tmp_path / "A.NEF"
    raw.write_bytes(b"raw")
    sidecar = tmp_path / "A.NEF.xmp"
    sidecar.write_bytes(xmp.set_rating(None, 1))
    frame = Frame("A", raw=raw)
    assert read_rating(frame).rating == 1
    assert write_rating(frame, 3) == [sidecar]
    assert not (tmp_path / "A.xmp").exists()
    assert read_rating(frame).rating == 3


def test_disagreeing_files_are_reported(tmp_path):
    path = make_jpeg(tmp_path / "B.JPG")
    raw = tmp_path / "B.NEF"
    raw.write_bytes(b"raw")
    write_rating(Frame("B", jpeg=path), 4)
    (tmp_path / "B.xmp").write_bytes(xmp.set_rating(None, 2))
    info = read_rating(Frame("B", jpeg=path, raw=raw))
    assert info.rating == 4 and not info.consistent


def test_non_jpeg_is_refused_and_left_alone(tmp_path):
    path = tmp_path / "fake.jpg"
    path.write_bytes(b"not a jpeg")
    try:
        write_rating(Frame("fake", jpeg=path), 3)
    except jpeg.JpegError:
        pass
    else:
        raise AssertionError("expected JpegError")
    assert path.read_bytes() == b"not a jpeg"


def test_existing_file_at_old_temp_path_is_left_alone(tmp_path, monkeypatch):
    path = make_jpeg(tmp_path / "A.JPG")
    other = tmp_path / "A.JPG.photocull-tmp"  # the fixed temporary name used before
    other.write_bytes(b"someone else's file")
    write_rating(Frame("A", jpeg=path), 3)
    assert other.read_bytes() == b"someone else's file"
    assert read_rating(Frame("A", jpeg=path)).rating == 3

    # A failed replace removes only the temporary file this write created.
    from photocull.metadata import ratings

    def refuse(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr(ratings.os, "replace", refuse)
    before = path.read_bytes()
    try:
        write_rating(Frame("A", jpeg=path), 5)
    except OSError:
        pass
    else:
        raise AssertionError("expected OSError")
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A.JPG", "A.JPG.photocull-tmp"]
    assert other.read_bytes() == b"someone else's file"
