"""Starts the real window without a display and rates a frame through its actions."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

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
