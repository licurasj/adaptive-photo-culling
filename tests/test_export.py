"""T-9 export on made-up files: only app-rated frames are written, every write is read back,
RAW files are never changed, and mismatches are reported."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from conftest import make_jpeg
from photocull import export
from photocull.export import __main__ as export_main
from photocull.export.__main__ import main as export_cli
from photocull.metadata import xmp
from photocull.metadata.ratings import read_jpeg_rating, write_jpeg_rating, write_raw_rating
from photocull.store.db import Store
from photocull.store.importer import import_folder

DIGIKAM_EXIFTOOL = Path(r"C:\Program Files\digiKam\exiftool.exe")  # test machine only


def exiftool_or_skip():
    found = export.find_exiftool() or (str(DIGIKAM_EXIFTOOL) if DIGIKAM_EXIFTOOL.is_file() else None)
    if not found:
        pytest.skip("ExifTool not available")
    return found


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


@pytest.fixture
def shoot(tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    for name, color in (("A", (200, 40, 40)), ("B", (40, 200, 40)), ("C", (40, 40, 200))):
        make_jpeg(folder / f"{name}.JPG", size=(320, 200), color=color)  # distinct pictures
    raw = folder / "R.NEF"
    raw.write_bytes(b"II*\x00" + b"\x00" * 200 + b"made-up raw data")
    return folder


def rate_in_app(store, folder, ratings):
    """What the viewer stores when the user rates (origin 'app'), without writing files."""
    for item in import_folder(store, folder, make_previews=False).frames:
        if item.frame.stem in ratings:
            store.record_rating(item.source_hash, ratings[item.frame.stem], "app")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeExifTool:
    """Stands in for ExifTool: reads xmp:Rating from the file text as ExifTool would (3.4 stays
    3.4), plus extra tags per file name; fail names files it cannot read."""

    def __init__(self):
        self.extra, self.fail = {}, set()

    def dump(self, _exiftool, path):
        if path.name in self.fail:
            raise subprocess.CalledProcessError(1, "exiftool", stderr=b"made-up failure")
        tags = dict(self.extra.get(path.name, {}))
        found = re.search(rb'xmp:Rating="([^"]*)"', Path(path).read_bytes())
        if found:
            value = float(found[1])
            tags["XMP-xmp:Rating"] = int(value) if value.is_integer() else value
        return tags


@pytest.fixture
def fake_exiftool(monkeypatch):
    fake = FakeExifTool()
    monkeypatch.setattr(export, "exiftool_dump", fake.dump)
    monkeypatch.setattr(export_main, "find_exiftool", lambda given=None: "fake-exiftool")
    monkeypatch.setattr(export_main, "exiftool_version", lambda path: "0.0-fake")
    return fake


def cli(store, folder, *extra):
    return export_cli([str(folder), "--data", str(store.data_dir), *map(str, extra)])


def by_frame(reports):
    return {r.frame: r for r in reports}


def test_only_app_rated_frames_are_written_and_read_back(store, shoot):
    untouched = sha(shoot / "C.JPG")
    raw_before = sha(shoot / "R.NEF")
    rate_in_app(store, shoot, {"A": 4, "B": -1, "R": 2})
    reports = by_frame(export.export_folder(store, shoot, exiftool=None))
    assert all(reports[f].ok for f in "ABR")
    assert read_jpeg_rating(shoot / "A.JPG") == 4 and read_jpeg_rating(shoot / "B.JPG") == -1
    assert reports["C"].stars is None and sha(shoot / "C.JPG") == untouched  # not rated in the app
    assert reports["R"].action.startswith("written") and (shoot / "R.xmp").is_file()
    assert reports["R"].raw_unchanged is True and sha(shoot / "R.NEF") == raw_before
    assert reports["A"].app_readback == {"A.JPG": 4}


def test_rating_already_in_the_file_is_checked_not_rewritten(store, shoot):
    write_jpeg_rating(shoot / "A.JPG", 3)  # the viewer wrote it when the user rated
    before = (shoot / "A.JPG").stat().st_mtime_ns, sha(shoot / "A.JPG")
    rate_in_app(store, shoot, {"A": 3})
    report = by_frame(export.export_folder(store, shoot, exiftool=None))["A"]
    assert report.ok and report.action.startswith("already")
    assert ((shoot / "A.JPG").stat().st_mtime_ns, sha(shoot / "A.JPG")) == before


def test_file_changed_elsewhere_is_rewritten_to_the_app_rating(store, shoot):
    rate_in_app(store, shoot, {"A": 5})
    write_jpeg_rating(shoot / "A.JPG", 1)  # another program changed it
    report = by_frame(export.export_folder(store, shoot, exiftool=None))["A"]
    assert report.ok and report.action.startswith("written")
    assert read_jpeg_rating(shoot / "A.JPG") == 5


def test_a_write_that_does_not_land_is_reported(store, shoot, monkeypatch, capsys,
                                                 fake_exiftool):
    rate_in_app(store, shoot, {"A": 4})
    monkeypatch.setattr(export, "write_rating_to", lambda frame, stars, targets: [])  # no-op
    report = by_frame(export.export_folder(store, shoot, exiftool=None))["A"]
    assert not report.ok and "app reads no rating from A.JPG, expected 4" in report.problems
    assert cli(store, shoot) == 1
    assert "MISMATCH A" in capsys.readouterr().out


def test_metadata_changes_ignore_rating_and_file_dates():
    before = {"XMP-xmp:Rating": 0, "System:FileModifyDate": "x", "IFD0:Make": "TestMake"}
    after = {"XMP-xmp:Rating": 3, "System:FileModifyDate": "y", "IFD0:Make": "TestMake"}
    assert export.metadata_changes(before, after) == []
    after["IFD0:Make"] = "Other"
    after["XMP-dc:Title"] = "new"
    assert export.metadata_changes(before, after) == [
        "IFD0:Make: 'TestMake' -> 'Other'", "XMP-dc:Title: '<none>' -> 'new'"]


def test_exiftool_reads_back_and_other_metadata_is_kept(store, shoot, tmp_path):
    exiftool = exiftool_or_skip()
    rate_in_app(store, shoot, {"A": 4, "R": 2})
    out = tmp_path / "report.json"
    code = export_cli([str(shoot), "--data", str(store.data_dir), "--exiftool", exiftool,
                       "--report", str(out)])
    frames = {f["frame"]: f for f in json.loads(out.read_text(encoding="utf-8"))["frames"]}
    assert code == 0
    assert frames["A"]["exiftool_readback"] == {"A.JPG": 4} and frames["A"]["other_changes"] == []
    assert frames["R"]["exiftool_readback"] == {"R.xmp": 2} and frames["R"]["raw_unchanged"]


def test_exiftool_sees_a_changed_tag(store, shoot):
    exiftool = exiftool_or_skip()
    path = shoot / "A.JPG"
    before = export.exiftool_dump(exiftool, path)
    make_jpeg(path, size=(320, 200), color=(200, 40, 40), exif=False)  # EXIF removed
    write_jpeg_rating(path, 2)
    changes = export.metadata_changes(before, export.exiftool_dump(exiftool, path))
    assert any(c.startswith("IFD0:Make") for c in changes)


# ---- fix round after the T-8/T-9 reviews ----

def test_report_never_overwrites_an_existing_file(store, shoot, fake_exiftool, tmp_path):
    """Review C-B1: the report path is reserved as a new file before anything is written."""
    rate_in_app(store, shoot, {"A": 4, "R": 2})
    raw_before, a_before = sha(shoot / "R.NEF"), sha(shoot / "A.JPG")
    for target in (shoot / "R.NEF", shoot / "A.JPG", store.data_dir / "photocull.sqlite3"):
        with pytest.raises(SystemExit) as exit_:
            cli(store, shoot, "--report", target)
        assert exit_.value.code == 2
    assert sha(shoot / "R.NEF") == raw_before and sha(shoot / "A.JPG") == a_before
    assert not (shoot / "R.xmp").exists()  # refused before any export write
    report = tmp_path / "report.json"
    assert cli(store, shoot, "--report", report) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["frames"]
    with pytest.raises(SystemExit):
        cli(store, shoot, "--report", report)


def test_export_refuses_to_run_without_exiftool(store, shoot, monkeypatch):
    """Review C-M4: no write without the independent read-back."""
    rate_in_app(store, shoot, {"A": 4})
    monkeypatch.setattr(export_main, "find_exiftool", lambda given=None: None)
    monkeypatch.setenv("PHOTOCULL_EXIFTOOL", "")
    with pytest.raises(SystemExit) as exit_:
        cli(store, shoot)
    assert exit_.value.code == 2 and read_jpeg_rating(shoot / "A.JPG") is None


def test_exiftool_failure_is_reported_and_the_batch_goes_on(store, shoot, fake_exiftool,
                                                            tmp_path, capsys):
    """Reviews C-M3 / CL-M2: an ExifTool error in one file never stops the other frames."""
    rate_in_app(store, shoot, {"A": 4, "B": 3})
    fake_exiftool.fail = {"A.JPG"}
    report = tmp_path / "r.json"
    assert cli(store, shoot, "--report", report) == 1
    frames = {f["frame"]: f for f in json.loads(report.read_text(encoding="utf-8"))["frames"]}
    assert any("ExifTool cannot read A.JPG" in p for p in frames["A"]["problems"])
    assert frames["B"]["problems"] == [] and read_jpeg_rating(shoot / "B.JPG") == 3
    assert "1 mismatch(es)" in capsys.readouterr().out


def test_unreadable_file_in_one_frame_does_not_stop_the_export(store, shoot, monkeypatch):
    rate_in_app(store, shoot, {"A": 4, "B": 3})
    real = export.file_hash

    def failing(store_, path):
        if path.name == "A.JPG":
            raise PermissionError("locked")
        return real(store_, path)
    monkeypatch.setattr(export, "file_hash", failing)
    reports = by_frame(export.export_folder(store, shoot, exiftool=None))
    assert not reports["A"].ok and "cannot identify" in reports["A"].problems[0]
    assert reports["B"].ok and read_jpeg_rating(shoot / "B.JPG") == 3


def make_pair(folder, name="P", color=(90, 30, 160)):
    make_jpeg(folder / f"{name}.JPG", size=(320, 200), color=color)
    (folder / f"{name}.NEF").write_bytes(b"II*\x00" + b"\x01" * 200 + name.encode())


def test_digikam_sidecar_without_rating_is_written(store, shoot, fake_exiftool):
    """Reviews C-M5 / CL-M1: a sidecar with no rating is repaired, and only that file."""
    make_pair(shoot)
    write_jpeg_rating(shoot / "P.JPG", 4)
    (shoot / "P.xmp").write_bytes(xmp.set_rating(None, 4))
    (shoot / "P.NEF.xmp").write_text(  # digiKam's own sidecar, holding tags but no rating
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/'
        '22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/'
        'elements/1.1/" dc:format="image/x-nikon-nef"/></rdf:RDF></x:xmpmeta>', encoding="utf-8")
    unchanged = sha(shoot / "P.JPG"), sha(shoot / "P.xmp")
    rate_in_app(store, shoot, {"P": 4})
    report = by_frame(export.export_folder(store, shoot, "fake"))["P"]
    assert report.ok, report.problems
    assert report.action == "written: P.NEF.xmp"
    assert (sha(shoot / "P.JPG"), sha(shoot / "P.xmp")) == unchanged
    assert report.exiftool_readback == {"P.JPG": 4, "P.xmp": 4, "P.NEF.xmp": 4}


def test_rating_the_app_rounds_but_exiftool_does_not_is_rewritten(store, shoot, fake_exiftool):
    """Review C-M5: xmp:Rating="3.4" reads as 3 in the app but 3.4 in ExifTool."""
    write_raw_rating(shoot / "R.NEF", 3)
    sidecar = shoot / "R.xmp"
    sidecar.write_bytes(sidecar.read_bytes().replace(b'xmp:Rating="3"', b'xmp:Rating="3.4"'))
    rate_in_app(store, shoot, {"R": 3})
    report = by_frame(export.export_folder(store, shoot, "fake"))["R"]
    assert report.action == "written: R.xmp" and report.ok, report.problems
    assert report.exiftool_readback == {"R.xmp": 3}


def test_only_the_file_that_needs_it_is_written(store, shoot, fake_exiftool):
    """Review C-M6: a correct JPEG is not rewritten when only the RAW's sidecar is missing."""
    make_pair(shoot)
    write_jpeg_rating(shoot / "P.JPG", 4)
    before = (shoot / "P.JPG").stat().st_mtime_ns, sha(shoot / "P.JPG")
    rate_in_app(store, shoot, {"P": 4})
    report = by_frame(export.export_folder(store, shoot, "fake"))["P"]
    assert report.ok and report.action == "written: P.xmp"
    assert ((shoot / "P.JPG").stat().st_mtime_ns, sha(shoot / "P.JPG")) == before


def test_other_rating_fields_that_disagree_are_warnings(store, shoot, fake_exiftool, capsys):
    """Reviews C-m8 / CL-m4: shown, not failed, not written."""
    rate_in_app(store, shoot, {"A": 4})
    fake_exiftool.extra = {"A.JPG": {"IFD0:Rating": 1, "XMP-microsoft:RatingPercent": 75,
                                     "IFD0:RatingPercent": 1}}
    report = by_frame(export.export_folder(store, shoot, "fake"))["A"]
    assert report.ok
    assert report.warnings == [
        "A.JPG: other rating field disagrees: IFD0:Rating = 1 (not written)",
        "A.JPG: other rating field disagrees: IFD0:RatingPercent = 1 (not written)"]
    assert cli(store, shoot) == 0
    assert "warning: A.JPG: other rating field disagrees: IFD0:Rating = 1" in capsys.readouterr().out


def test_raw_rated_before_its_jpeg_appeared_is_exported(store, tmp_path):
    """Review C-M2 (part): the app rating is found by any file of the frame."""
    folder = tmp_path / "late"
    folder.mkdir()
    (folder / "P.NEF").write_bytes(b"II*\x00" + b"\x02" * 200)
    rate_in_app(store, folder, {"P": 5})
    make_jpeg(folder / "P.JPG", size=(320, 200), color=(10, 200, 200))  # the JPEG comes later
    report = by_frame(export.export_folder(store, folder, exiftool=None))["P"]
    assert report.stars == 5 and report.ok
    assert read_jpeg_rating(folder / "P.JPG") == 5 and (folder / "P.xmp").is_file()


def test_reimport_keeps_the_app_rating_for_export(store, shoot):
    """Review C-M1: app 4, file 1, import again: export still writes 4."""
    rate_in_app(store, shoot, {"A": 4})
    write_jpeg_rating(shoot / "A.JPG", 1)  # another program, or a stale copy
    import_folder(store, shoot, make_previews=False)
    report = by_frame(export.export_folder(store, shoot, exiftool=None))["A"]
    assert report.stars == 4 and report.ok and read_jpeg_rating(shoot / "A.JPG") == 4

