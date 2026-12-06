from conftest import make_jpeg
from photocull.core.frames import scan_folder


def test_pairs_jpeg_and_raw_with_same_stem(tmp_path):
    make_jpeg(tmp_path / "DSC_0371.JPG")
    (tmp_path / "DSC_0371.NEF").write_bytes(b"raw")
    (tmp_path / "DSC_0372.NEF").write_bytes(b"raw")
    make_jpeg(tmp_path / "DSC_0373.jpg")
    (tmp_path / "DSC_0371.xmp").write_text("sidecar")
    (tmp_path / "notes.txt").write_text("ignored")
    (tmp_path / "sub").mkdir()

    frames = scan_folder(tmp_path)

    assert [(f.stem, f.formats) for f in frames] == [
        ("DSC_0371", "JPG+NEF"),
        ("DSC_0372", "NEF"),
        ("DSC_0373", "JPG"),
    ]
    assert frames[0].jpeg.name == "DSC_0371.JPG" and frames[0].raw.name == "DSC_0371.NEF"


def test_scan_changes_nothing(tmp_path):
    make_jpeg(tmp_path / "a.jpg")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    scan_folder(tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_mac_metadata_files_are_skipped_and_duplicates_kept_aside(tmp_path):
    """Review M-2, M-3."""
    make_jpeg(tmp_path / "A.JPG")
    (tmp_path / "._A.JPG").write_bytes(b"\x00\x05\x16\x07 AppleDouble")
    (tmp_path / "A.NEF").write_bytes(b"raw")
    (tmp_path / "A.NRW").write_bytes(b"raw")
    (frame,) = scan_folder(tmp_path)
    assert (frame.jpeg.name, frame.raw.name) == ("A.JPG", "A.NEF")
    assert [p.name for p in frame.duplicates] == ["A.NRW"]
