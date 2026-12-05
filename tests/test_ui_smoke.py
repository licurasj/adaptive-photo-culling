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
    assert "★★☆☆☆" in model.data(model.index(1))
    wait_until(lambda: window.view._image is not None)

    QTest.keyClick(window, Qt.Key.Key_4)  # frame 1 is current after opening

    assert read_rating(Frame("DSC_0001", jpeg=first)).rating == 4
    assert (tmp_path / "DSC_0001.xmp").exists()
    assert "★★★★☆" in model.data(model.index(0))

    window.grid.setCurrentIndex(model.index(1))
    window.star_buttons[5].click()
    assert read_rating(Frame("DSC_0002", jpeg=second)).rating == 5
    window.close()
    model.pool.waitForDone()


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
