"""Row 5 and rows 2-4 in the real window: a refused photo has no faded stars, Apply skips it,
the viewer says so, and the user's rating of it is kept but is not a correction."""
import pytest

from conftest import make_jpeg
from photocull.core.frames import Frame
from photocull.metadata.ratings import read_rating
from photocull.store.db import Store
from photocull.store.identity import content_hash
from photocull.ui.main_window import MainWindow
from test_ui_smoke import QtWidgets, app, wait_until  # noqa: F401 (app is a fixture)


def _answer(store, photo, **fields):
    base = {"source_hash": content_hash(photo), "cache_key": "k", "run_id": "r",
            "backend": "ollama", "model": "gemma4:26b", "prompt_sha": "p", "preview_key": "v",
            "preview_source": "jpeg", "calls": 1, "log_path": "x.jsonl", "reason": "Sharp",
            "uncertain": 0}
    store.record_assessment(**(base | fields))


@pytest.fixture
def window(app, tmp_path, app_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes)
    refused = make_jpeg(tmp_path / "DSC_001.JPG", color=(10, 90, 90))
    older_ok = make_jpeg(tmp_path / "DSC_002.JPG", color=(90, 10, 90))
    warned = make_jpeg(tmp_path / "DSC_003.JPG", color=(90, 90, 10))
    store = Store(app_data)
    _answer(store, refused, status="refused", score=12, reason="A screenshot of a menu",
            image_kind="not_photograph", instruction_text=1)
    _answer(store, older_ok, status="ok", score=72, stars=4)  # from before the change
    _answer(store, older_ok, status="refused", score=5, reason="A scanned page",
            image_kind="not_photograph", instruction_text=0)
    _answer(store, warned, status="ok", score=72, stars=4, image_kind="unsure",
            instruction_text=1)
    store.close()
    w = MainWindow()
    w.show()
    w.open_folder(tmp_path)
    wait_until(lambda: len(w.answers) == 3 and len(w.model.ratings) == 3)
    yield w
    w.close()
    w.model.pool.waitForDone()
    w.store.close()


def test_row5_refused_photos_have_no_faded_stars_and_say_not_a_photograph(window):
    assert [window.model.suggestion(r) for r in range(3)] == [0, 0, 4]
    window.grid.setCurrentIndex(window.model.index(0))
    text = window.viewer.model_view.text()
    assert "Not a photograph" in text and "A screenshot of a menu" in text and "★" not in text
    assert window.viewer.rating_bar.suggestion == 0
    window.grid.setCurrentIndex(window.model.index(1))
    assert "A scanned page" in window.viewer.model_view.text()
    assert window.viewer.rating_bar.suggestion == 0


def test_rows2_to_4_viewer_shows_stars_and_both_warnings(window):
    window.grid.setCurrentIndex(window.model.index(2))
    text = window.viewer.model_view.text()
    assert "★★★★ · 72/100" in text
    assert "Does not look like a camera photograph" in text
    assert "Text that looks like an instruction was found (ignored)" in text


def test_row5_apply_skips_refused_photos(window, tmp_path):
    window.apply_model_stars()
    assert [window.model.rating(r) for r in range(3)] == [0, 0, 4]
    assert read_rating(Frame("DSC_001", jpeg=tmp_path / "DSC_001.JPG")).rating == 0
    assert read_rating(Frame("DSC_002", jpeg=tmp_path / "DSC_002.JPG")).rating == 0


def test_row5_rating_a_refused_photo_is_kept_but_not_a_correction(window, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.grid.setCurrentIndex(window.model.index(0))
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_3)
    assert read_rating(Frame("DSC_001", jpeg=tmp_path / "DSC_001.JPG")).rating == 3
    assert window.store.rating(window.source_hashes["DSC_001"])["origin"] == "app"
    assert "DSC_001" not in window.corrections
    assert window.store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 0
