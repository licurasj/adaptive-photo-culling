"""Starts the real window without a display and rates a frame through its actions."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtGui = pytest.importorskip("PySide6.QtGui")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from conftest import make_jpeg
from photocull.core.frames import Frame
from photocull.metadata.ratings import read_rating, write_rating
from photocull.ui.main_window import MainWindow

NL = "\n"


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_until(condition, timeout_ms=10000):
    waited = 0
    while not condition() and waited < timeout_ms:
        QTest.qWait(50)
        waited += 50
    assert condition()


def test_open_folder_show_and_rate(app, tmp_path):
    first = make_jpeg(tmp_path / "DSC_0001.JPG")
    (tmp_path / "DSC_0001.NEF").write_bytes(b"raw")
    second = make_jpeg(tmp_path / "DSC_0002.JPG", color=(20, 40, 200))
    write_rating(Frame("DSC_0002", jpeg=second), 2)

    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    model = window.model
    assert model.rowCount() == 2
    wait_until(lambda: len(model.ratings) == 2 and len(model.thumbs) == 2)
    assert "JPG+NEF" in model.data(model.index(0))
    assert model.data(model.index(0)).endswith(NL)  # unrated: no stars at all, not five grey ones
    assert model.data(model.index(1)).endswith(NL + "★★")
    wait_until(lambda: window.view._image is not None)

    QTest.keyClick(window, Qt.Key.Key_4)  # frame 1 is current after opening

    assert read_rating(Frame("DSC_0001", jpeg=first)).rating == 4
    assert (tmp_path / "DSC_0001.xmp").exists()
    assert model.data(model.index(0)).endswith(NL + "★★★★")
    assert window.viewer.rating_bar.rating == 4

    QTest.keyClick(window, Qt.Key.Key_0)  # 0 clears
    assert read_rating(Frame("DSC_0001", jpeg=first)).rating == 0

    window.grid.setCurrentIndex(model.index(1))
    bar = window.viewer.rating_bar
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar._star_rect(5).center().toPoint())
    assert read_rating(Frame("DSC_0002", jpeg=second)).rating == 5
    assert window.grid.currentIndex().row() == 1  # auto-advance is off by default
    window.close()
    model.pool.waitForDone()


def test_auto_advance_moves_to_next_frame(app, tmp_path):
    for n in range(3):
        make_jpeg(tmp_path / f"DSC_000{n}.JPG")
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.model.ratings) == 3)
    window.viewer.auto_advance.setChecked(True)
    QTest.keyClick(window, Qt.Key.Key_3)
    assert window.grid.currentIndex().row() == 1
    QTest.keyClick(window, Qt.Key.Key_5)
    QTest.keyClick(window, Qt.Key.Key_1)  # last frame: rated, stays put
    assert window.grid.currentIndex().row() == 2
    assert [window.model.rating(r) for r in range(3)] == [3, 5, 1]
    window.close()
    window.model.pool.waitForDone()


def _open(tmp_path, names_and_ratings):
    for name, rating in names_and_ratings:
        path = make_jpeg(tmp_path / f"{name}.JPG")
        if rating:
            write_rating(Frame(name, jpeg=path), rating)
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.model.ratings) == len(names_and_ratings))
    return window


def _order(window):
    return [frame.stem for frame in window.model.frames]


def test_backtick_clears_rating(app, tmp_path):
    window = _open(tmp_path, [("DSC_0001", 3)])
    QTest.keyClick(window, Qt.Key.Key_QuoteLeft)
    assert window.model.rating(0) == 0
    assert read_rating(Frame("DSC_0001", jpeg=tmp_path / "DSC_0001.JPG")).rating == 0
    window.close()
    window.model.pool.waitForDone()


def test_background_read_does_not_undo_a_new_rating(app, tmp_path):
    window = _open(tmp_path, [("DSC_0001", 0)])
    model = window.model
    stale = read_rating(model.frames[0])  # what a slow background read would deliver: 0
    model.set_rating(0, 5)
    model._on_ratings(model.generation, [("DSC_0001", stale)])
    assert model.rating(0) == 5
    window.close()
    model.pool.waitForDone()


def test_sort_by_name_rating_and_date_keeps_current_frame(app, tmp_path):
    from datetime import datetime

    window = _open(tmp_path, [("DSC_0001", 2), ("DSC_0002", 5), ("DSC_0003", 0), ("DSC_0004", 5)])
    assert _order(window) == ["DSC_0001", "DSC_0002", "DSC_0003", "DSC_0004"]
    window.grid.setCurrentIndex(window.model.index(2))  # DSC_0003

    window.sort_descending.setChecked(True)
    assert _order(window) == ["DSC_0004", "DSC_0003", "DSC_0002", "DSC_0001"]

    window.sort_key.setCurrentIndex(window.sort_key.findData("rating"))
    assert _order(window) == ["DSC_0002", "DSC_0004", "DSC_0001", "DSC_0003"]  # ties by name
    window.sort_descending.setChecked(False)
    assert _order(window) == ["DSC_0003", "DSC_0001", "DSC_0002", "DSC_0004"]
    assert window.model.frames[window.grid.currentIndex().row()].stem == "DSC_0003"
    assert window.viewer.rating_bar.rating == 0

    # Capture date: frame 4 shot first, frame 1 last (generated files have no EXIF date,
    # so give the model the times directly)
    times = {"DSC_0004": 1, "DSC_0002": 2, "DSC_0003": 3, "DSC_0001": 4}
    window.model._times = {s: datetime(2025, 1, 1, 0, 0, t) for s, t in times.items()}
    window.sort_key.setCurrentIndex(window.sort_key.findData("date"))
    assert _order(window) == ["DSC_0004", "DSC_0002", "DSC_0003", "DSC_0001"]

    QTest.keyClick(window, Qt.Key.Key_4)  # rating still goes to the current frame
    assert read_rating(Frame("DSC_0003", jpeg=tmp_path / "DSC_0003.JPG")).rating == 4
    window.close()
    window.model.pool.waitForDone()


def test_theme_stylesheet_is_accepted(app):
    """Qt only warns about a stylesheet it cannot parse; make that a failure."""
    from PySide6.QtCore import qInstallMessageHandler

    from photocull.ui import theme

    messages = []
    previous = qInstallMessageHandler(lambda _kind, _context, text: messages.append(text))
    old_sheet, old_style, old_palette = app.styleSheet(), app.style().objectName(), app.palette()
    try:
        theme.apply_theme(app)
        window = MainWindow()
        window.show()
        QTest.qWait(50)
        window.close()
        assert app.styleSheet() == theme.STYLESHEET
    finally:
        app.setStyleSheet(old_sheet)
        app.setStyle(old_style)
        app.setPalette(old_palette)
        qInstallMessageHandler(previous)
    assert [m for m in messages if "parse" in m.lower()] == []


def _preview_jpeg(orientation=None):
    """A landscape 60x40 JPEG as a camera embeds it, optionally with an EXIF orientation tag."""
    import io

    from PIL import Image

    kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kwargs["exif"] = exif.tobytes()
    buffer = io.BytesIO()
    Image.new("RGB", (60, 40), (90, 90, 90)).save(buffer, "JPEG", **kwargs)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "orientation",
    [None, 8],  # 8 = "Rotate 270 CW", as in a Nikon Z portrait NEF's embedded JPEG
)
def test_raw_preview_portrait_turned_once(app, tmp_path, monkeypatch, orientation):
    from photocull.imaging.preview import RawPreview
    from photocull.ui import main_window

    preview = RawPreview(jpeg=_preview_jpeg(orientation), rotation=270)
    monkeypatch.setattr(main_window, "raw_preview", lambda _path: preview)
    image = main_window.load_image(Frame("DSC_0001", raw=tmp_path / "DSC_0001.NEF"), 2048)
    assert (image.width(), image.height()) == (40, 60)


def test_rating_sort_applies_when_ratings_arrive_and_change(app, tmp_path):
    """Review C-2: sort by rating chosen before opening, then ratings arrive and change."""
    for name, rating in [("A", 1), ("B", 5), ("C", 3)]:
        path = make_jpeg(tmp_path / f"{name}.JPG")
        write_rating(Frame(name, jpeg=path), rating)
    window = MainWindow()
    window.show()
    window.sort_key.setCurrentIndex(window.sort_key.findData("rating"))
    window.sort_descending.setChecked(True)
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.model.ratings) == 3)
    QTest.qWait(50)
    assert _order(window) == ["B", "C", "A"]
    assert window.grid.currentIndex().row() == 0  # untouched: moved to the new first frame

    window.grid.setCurrentIndex(window.model.index(2))  # A (1 star)
    QTest.keyClick(window, Qt.Key.Key_4)  # A moves up; the current frame stays A
    assert _order(window) == ["B", "A", "C"]
    assert window.model.frames[window.grid.currentIndex().row()].stem == "A"
    window.close()
    window.model.pool.waitForDone()


def test_auto_advance_follows_the_order_before_re_sorting(app, tmp_path):
    window = _open(tmp_path, [("A", 0), ("B", 0), ("C", 0)])
    window.sort_key.setCurrentIndex(window.sort_key.findData("rating"))  # ascending
    window.grid.setCurrentIndex(window.model.index(0))
    window.viewer.auto_advance.setChecked(True)
    QTest.keyClick(window, Qt.Key.Key_5)  # A goes to the end; next is B
    assert _order(window) == ["B", "C", "A"]
    assert window.model.frames[window.grid.currentIndex().row()].stem == "B"
    QTest.keyClick(window, Qt.Key.Key_3)  # B -> 3; next is C
    assert _order(window) == ["C", "B", "A"]
    assert window.model.frames[window.grid.currentIndex().row()].stem == "C"
    window.close()
    window.model.pool.waitForDone()


def test_one_bad_frame_does_not_stop_the_rating_read(app, tmp_path, monkeypatch):
    """Review C-3: an error reading one frame leaves the others' ratings intact."""
    from photocull.ui import main_window

    real = main_window.read_rating

    def flaky(frame):
        if frame.stem == "A":
            raise OSError("unreadable")
        return real(frame)

    monkeypatch.setattr(main_window, "read_rating", flaky)
    for name in "ABC":
        write_rating(Frame(name, jpeg=make_jpeg(tmp_path / f"{name}.JPG")), 4)
    window = MainWindow()
    window.open_folder(tmp_path)
    loaded = []
    window.model.ratings_loaded.connect(lambda: loaded.append(True))
    wait_until(lambda: loaded)
    assert [window.model.rating(r) for r in range(3)] == [0, 4, 4]
    window.close()
    window.model.pool.waitForDone()


def test_star_bar_rates_only_the_current_frame(app, tmp_path):
    """Lucas's answer Q-a: the bar rates the frame it shows; keys rate the selection."""
    window = _open(tmp_path, [("A", 0), ("B", 0), ("C", 0)])
    window.grid.selectAll()
    window.grid.selectionModel().setCurrentIndex(
        window.model.index(1), window.grid.selectionModel().SelectionFlag.NoUpdate
    )
    bar = window.viewer.rating_bar
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar._star_rect(2).center().toPoint())
    assert [window.model.rating(r) for r in range(3)] == [0, 2, 0]
    QTest.keyClick(window, Qt.Key.Key_5)
    assert [window.model.rating(r) for r in range(3)] == [5, 5, 5]
    window.close()
    window.model.pool.waitForDone()


def test_empty_folder_resets_the_viewer_and_drops_a_late_preview(app, tmp_path):
    """Review C-5: a preview decoded for the old folder must not appear afterwards."""
    from PySide6.QtGui import QImage

    full = tmp_path / "full"
    full.mkdir()
    window = _open(full, [("A", 2)])
    old_generation = window._view_generation
    empty = tmp_path / "empty"
    empty.mkdir()
    window.open_folder(empty)
    window._on_view_image(old_generation, "A", QImage(10, 10, QImage.Format.Format_RGB32))
    assert window.view._image is None
    assert window.model.rowCount() == 0
    assert not window.viewer.rating_bar.isEnabled()
    assert window.viewer.info.text() == window.viewer.EMPTY_TEXT
    window.close()
    window.model.pool.waitForDone()


def test_date_sort_with_a_vanished_file(app, tmp_path):
    """Review C-7: a file deleted after the folder was read sorts last, without an error."""
    window = _open(tmp_path, [("A", 0), ("B", 0), ("C", 0)])
    (tmp_path / "A.JPG").unlink()
    window.sort_key.setCurrentIndex(window.sort_key.findData("date"))
    assert _order(window)[-1] == "A"
    window.close()
    window.model.pool.waitForDone()


def test_jpeg_is_not_held_open_while_decoding(app, tmp_path, monkeypatch):
    """Review C-1: the image is decoded from bytes in memory, not from the file."""
    from photocull.ui import main_window

    path = make_jpeg(tmp_path / "A.JPG")
    opened = []
    monkeypatch.setattr(
        main_window, "QImageReader",
        lambda *args: opened.append(args) or QtGui.QImageReader(*args),
    )
    image = main_window.load_image(Frame("A", jpeg=path), 2048)
    assert not image.isNull()
    assert all(not isinstance(a, str) for args in opened for a in args)


def test_paired_jpeg_that_cannot_be_decoded_falls_back_to_the_raw(app, tmp_path, monkeypatch):
    """Lucas's answer Q-d."""
    from photocull.imaging.preview import RawPreview
    from photocull.ui import main_window

    broken = tmp_path / "A.JPG"
    broken.write_bytes(b"\xff\xd8 not really a jpeg")
    preview = RawPreview(jpeg=_preview_jpeg(), rotation=0)
    monkeypatch.setattr(main_window, "raw_preview", lambda _path: preview)
    image = main_window.load_image(Frame("A", jpeg=broken, raw=tmp_path / "A.NEF"), 2048)
    assert (image.width(), image.height()) == (60, 40)
    with pytest.raises(main_window.PreviewError):
        main_window.load_image(Frame("A", jpeg=broken), 2048)


def test_duplicate_stems_are_named_in_the_status_bar(app, tmp_path):
    """Review M-2."""
    make_jpeg(tmp_path / "A.JPG")
    make_jpeg(tmp_path / "A.jpeg")
    (tmp_path / "A.NEF").write_bytes(b"raw")
    (tmp_path / "A.NRW").write_bytes(b"raw")
    window = MainWindow()
    window.open_folder(tmp_path)
    message = window.statusBar().currentMessage()
    assert "not shown: A.JPG (same name as A.jpeg), A.NRW (same name as A.NEF)" in message
    window.close()
    window.model.pool.waitForDone()


def test_model_answer_shown_beside_rating_and_never_overwrites_it(app, tmp_path, app_data):
    from photocull.store.db import Store
    from photocull.store.identity import content_hash

    photo = make_jpeg(tmp_path / "DSC_0009.JPG")
    store = Store(app_data)
    store.record_assessment(
        source_hash=content_hash(photo), cache_key="k", run_id="r", backend="ollama",
        model="gemma4:26b", prompt_sha="p", preview_key="v", preview_source="jpeg", status="ok",
        score=72, stars=4, reason="Sharp eyes, busy background", uncertain=1, calls=1,
        log_path="x.jsonl")
    store.close()

    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: "DSC_0009" in window.answers)
    text = window.viewer.model_view.text()
    assert "★★★★ · 72/100" in text and "unsure" in text and "Sharp eyes" in text
    assert window.viewer.rating_bar.rating == 0  # the model's stars are not the user's rating
    assert read_rating(Frame("DSC_0009", jpeg=photo)).rating == 0
    assert window.model.suggestion(0) == 4  # shown faded in the grid
    assert window.viewer.rating_bar.suggestion == 4  # and in the star bar

    QTest.keyClick(window, Qt.Key.Key_2)  # the user disagrees
    assert read_rating(Frame("DSC_0009", jpeg=photo)).rating == 2
    assert window.viewer.rating_bar.rating == 2
    assert window.model.suggestion(0) == 0 and window.viewer.rating_bar.suggestion == 0
    assert "72/100" in window.viewer.model_view.text()  # still shown, dimmed
    assert "9c9c9c" in window.viewer.model_view.styleSheet()
    assert window.store.rating(window.source_hashes["DSC_0009"])["origin"] == "app"
    window.load_answers()  # reloading answers does not touch the rating
    wait_until(lambda: "DSC_0009" in window.answers)
    assert read_rating(Frame("DSC_0009", jpeg=photo)).rating == 2
    window.close()
    window.model.pool.waitForDone()
