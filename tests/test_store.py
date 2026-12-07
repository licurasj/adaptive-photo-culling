import hashlib
import json

import pytest
from PIL import Image

from conftest import make_jpeg
from photocull.core.frames import scan_folder
from photocull.imaging.prepare import PREVIEW_SETTINGS, settings_key
from photocull.metadata.ratings import write_rating
from photocull.store.db import Store
from photocull.store.identity import content_hash
from photocull.store.importer import import_folder


def _file_digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


@pytest.fixture
def shoot(tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "A.JPG", size=(1600, 1200), color=(200, 30, 30))
    make_jpeg(folder / "B.JPG", size=(800, 1200), color=(30, 200, 30))
    (folder / "C.NEF").write_bytes(b"fake raw bytes " * 100)  # RAW-only, no usable preview
    return folder


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


def test_jpeg_identity_ignores_rating_writes(shoot):
    before = content_hash(shoot / "A.JPG")
    [frame] = [f for f in scan_folder(shoot) if f.stem == "A"]
    write_rating(frame, 4)
    assert (shoot / "A.JPG").read_bytes() != b""
    assert content_hash(shoot / "A.JPG") == before


def test_identity_differs_between_pictures(shoot):
    assert content_hash(shoot / "A.JPG") != content_hash(shoot / "B.JPG")


def test_import_twice_creates_no_duplicates(store, shoot):
    first = import_folder(store, shoot)
    files, previews = store.file_count(), len(list(store.preview_dir.rglob("*.jpg")))
    second = import_folder(store, shoot)
    assert store.file_count() == files == 3
    assert len(list(store.preview_dir.rglob("*.jpg"))) == previews == 2
    assert second.hashed == 0 and second.previews_made == 0
    assert [f.source_hash for f in first.frames] == [f.source_hash for f in second.frames]


def test_identity_survives_folder_rename(store, shoot, tmp_path):
    first = import_folder(store, shoot)
    renamed = shoot.rename(tmp_path / "renamed shoot")
    second = import_folder(store, renamed)
    assert [f.source_hash for f in second.frames] == [f.source_hash for f in first.frames]
    assert second.previews_made == 0  # previews found again by content
    assert second.moved == 3  # old locations forgotten
    assert store.file_count() == 3


def test_partial_copy_keeps_identity_of_copied_files(store, shoot, tmp_path):
    first = {f.frame.stem: f.source_hash for f in import_folder(store, shoot).frames}
    part = tmp_path / "part"
    part.mkdir()
    (part / "B.JPG").write_bytes((shoot / "B.JPG").read_bytes())
    second = import_folder(store, part)
    assert [f.source_hash for f in second.frames] == [first["B"]]
    assert second.previews_made == 0


def test_existing_ratings_are_read(store, shoot):
    [a] = [f for f in scan_folder(shoot) if f.stem == "A"]
    write_rating(a, 3)
    result = import_folder(store, shoot)
    imported = {f.frame.stem: f for f in result.frames}
    assert imported["A"].rating == 3 and imported["B"].rating == 0
    row = store.rating(imported["A"].source_hash)
    assert row["rating"] == 3 and row["origin"] == "file"


def test_originals_unchanged_by_import(store, shoot):
    before = _file_digests(shoot)
    import_folder(store, shoot)
    import_folder(store, shoot)
    assert _file_digests(shoot) == before  # also: nothing added to the photo folder


def test_previews_outside_photo_folder_with_settings(store, shoot):
    result = import_folder(store, shoot)
    a = next(f for f in result.frames if f.frame.stem == "A")
    assert a.preview_path.is_relative_to(store.data_dir)
    with Image.open(a.preview_path) as im:
        assert max(im.size) == PREVIEW_SETTINGS["long_edge"]
        assert not im.getexif()  # metadata stripped
    row = store.preview(a.source_hash, settings_key())
    assert json.loads(row["settings"]) == PREVIEW_SETTINGS
    assert row["sha256"] == hashlib.sha256(a.preview_path.read_bytes()).hexdigest()


def test_unreadable_raw_reported_not_fatal(store, shoot):
    result = import_folder(store, shoot)
    c = next(f for f in result.frames if f.frame.stem == "C")
    assert c.preview_path is None and c.error
    assert len(result.frames) == 3


def test_raw_first_then_jpeg_added_keeps_raw_hash_for_lookup(store, tmp_path):
    folder = tmp_path / "pair"
    folder.mkdir()
    (folder / "D.NEF").write_bytes(b"raw " * 50)
    [raw_only] = import_folder(store, folder, make_previews=False).frames
    make_jpeg(folder / "D.JPG")
    [pair] = import_folder(store, folder, make_previews=False).frames
    assert pair.source_hash != raw_only.source_hash  # preview now comes from the JPEG
    assert raw_only.source_hash in pair.lookup_hashes  # the old answer can still be found


def test_damaged_jpeg_does_not_stop_import(store, shoot):
    (shoot / "E.JPG").write_bytes(b"\xff\xd8 not really a jpeg")
    result = import_folder(store, shoot)
    e = next(f for f in result.frames if f.frame.stem == "E")
    assert e.preview_path is None and e.error
    assert len(result.frames) == 4
