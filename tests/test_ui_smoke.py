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
    window.model.pool.waitForDone()  # a thumbnail job may still hold A.JPG open (Windows refuses the delete)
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


def test_correction_reason_becomes_rule_and_one_off_keeps_nothing(app, tmp_path, app_data):
    from photocull.memory import rules as memory
    from photocull.store.db import Store
    from photocull.store.identity import content_hash

    photos = [make_jpeg(tmp_path / f"DSC_00{i}.JPG", color=(30 * i, 90, 90)) for i in (1, 2, 3)]
    store = Store(app_data)
    for photo in photos:
        store.record_assessment(
            source_hash=content_hash(photo), cache_key="k", run_id="r", backend="ollama",
            model="gemma4:26b", prompt_sha="p", preview_key="v", preview_source="jpeg",
            status="ok", score=72, stars=4, reason="Sharp", uncertain=0, calls=1,
            log_path="x.jsonl")
    store.close()

    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.answers) == 3)
    bar = window.viewer.correction
    assert bar.isHidden()
    QTest.keyClick(window, Qt.Key.Key_4)  # agrees with the model: nothing to learn
    assert bar.isHidden() and window.corrections == {}

    QTest.keyClick(window, Qt.Key.Key_1)  # disagrees
    assert not bar.isHidden() and "DSC_001" in window.corrections
    bar.reason.setFocus()
    QTest.keyClicks(bar.reason, "Wires 2 cross the sky")  # digits go to the field, not the rating
    window.model.dataChanged.emit(window.model.index(0), window.model.index(2))  # a refresh
    assert bar.reason.text() == "Wires 2 cross the sky"
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 1
    rules = memory.context_for(window.store, tmp_path, on=True).rules
    assert [r["text"] for r in rules] == ["Wires 2 cross the sky"]
    assert bar.saved.text() == "Saved as a rule"
    assert "rule 1" not in bar.saved.text().lower() and "1 → " not in NL.join(bar.history_lines())
    assert "4 → 1  Wires 2 cross the sky · active" in NL.join(bar.history_lines())
    QTest.keyClick(bar.reason, Qt.Key.Key_Space)  # T-8 as on main (U11, K1): a change
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)  # Enter again with changed text: same rule
    assert bar.saved.text() == "Rule updated"
    assert "Rule updated" in window.statusBar().currentMessage()
    assert window.store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 1
    assert [r["text"] for r in memory.context_for(window.store, tmp_path, on=True).rules] == [
        "Wires 2 cross the sky "]  # stored as typed, as on main

    window.viewer.auto_advance.setChecked(True)
    window.grid.setCurrentIndex(window.model.index(1))
    QTest.keyClick(window, Qt.Key.Key_2)  # differs: stays so a reason can be typed
    assert window.grid.currentIndex().row() == 1 and "Type why" in window.statusBar().currentMessage()
    bar.one_off.click()  # not this time
    rec = memory.correction(window.store, window.corrections["DSC_002"])
    assert rec["one_off"] == 1 and rec["reason"] is None and rec["rule_id"] is None
    assert not bar.reason.isEnabled() and bar.saved.text() == "Not this time"
    assert "4 → 2" not in NL.join(bar.history_lines())  # no reason: not listed (Lucas)
    assert len(memory.context_for(window.store, tmp_path, on=True).rules) == 1
    assert read_rating(Frame("DSC_002", jpeg=photos[1])).rating == 2
    window.grid.setCurrentIndex(window.model.index(2))
    QTest.keyClick(window, Qt.Key.Key_4)  # agrees, never changed before: nothing to learn
    assert "DSC_003" not in window.corrections and bar.isHidden()
    window.close()
    window.model.pool.waitForDone()


# ---- fix round after the T-8/T-9 reviews ----

def seed(tmp_path, app_data, n=3, preset=None):
    """n photos, each with a 4-star model answer in the store; returns the photos."""
    from photocull.memory import rules as memory
    from photocull.store.db import Store
    from photocull.store.identity import content_hash

    photos = [make_jpeg(tmp_path / f"DSC_00{i}.JPG", color=(30 * i, 90, 90))
              for i in range(1, n + 1)]
    store = Store(app_data)
    for photo in photos:
        store.record_assessment(
            source_hash=content_hash(photo), cache_key="k", run_id="r", backend="ollama",
            model="gemma4:26b", prompt_sha="p", preview_key="v", preview_source="jpeg",
            status="ok", score=72, stars=4, reason="Sharp", uncertain=0, calls=1,
            log_path="x.jsonl")
    if preset:
        store.set_preset(preset, "Wide views.")
        store.use_preset(memory.folder_key(tmp_path), preset)
    store.close()
    return photos


def opened(tmp_path, n=3):
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.answers) == n and len(window.model.ratings) == n)
    return window


def closed(window):
    window.close()
    window.model.pool.waitForDone()
    window.store.close()


def test_reopened_folder_shows_the_saved_reason_and_its_scope(app, tmp_path, app_data):
    """I-12 part 2, reviews C-m6 / CL-m2."""
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.applies.summary.click()  # T-19 U8: two ticks instead of the dropdown
    bar.applies.folder.click()  # preset only
    bar.reason.setText("Wires cross the sky")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert bar.applies.value() == "preset"  # still where it was saved
    first = window.corrections["DSC_001"]
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_1)  # the same rating again: the same correction
    assert window.corrections["DSC_001"] == first
    assert window.store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 1
    assert bar.reason.text() == "Wires cross the sky"
    closed(window)

    window = opened(tmp_path)  # reopened
    wait_until(lambda: not window.viewer.correction.isHidden())
    bar = window.viewer.correction
    assert window.corrections == {"DSC_001": first}
    assert bar.reason.text() == "Wires cross the sky" and bar.applies.value() == "preset"
    assert bar.saved.text() == "Saved as a rule"
    closed(window)


def test_applies_to_is_collapsed_with_both_ticked(app, tmp_path, app_data):
    """T-19 U8 (Lucas 2026-12-08): under the reason box, one collapsed line says where the
    reason applies; it opens to two ticks, "This folder" and "Preset: NAME", both ticked."""
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    applies = bar.applies
    assert applies.isVisible() and applies.value() == "both"
    assert applies.summary.isVisible() and applies.summary.text() == "Applies to: folder + preset"
    assert not applies.folder.isVisible() and not applies.preset.isVisible()  # collapsed
    applies.summary.click()
    assert applies.folder.isVisible() and applies.preset.isVisible()
    assert applies.folder.text() == "This folder" and applies.preset.text() == "Preset: trip"
    assert applies.folder.isChecked() and applies.preset.isChecked()
    applies.preset.click()
    assert applies.value() == "folder"
    assert applies.summary.text() == "Applies to: this folder only"
    applies.folder.click()  # the last tick cannot be taken off
    assert applies.folder.isChecked() and applies.value() == "folder"
    bar.reason.setText("Only this shoot has wires")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    cid = window.corrections["DSC_001"]
    state = memory.correction(window.store, cid)
    assert (state["applies_to"], state["scope"]) == ("folder", "project")
    applies.summary.click()  # closes again
    assert not applies.folder.isVisible()
    window.grid.setCurrentIndex(window.model.index(1))
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_2)  # another photo: collapsed, both ticked
    assert "DSC_002" in window.corrections
    assert bar.applies.value() == "both" and not applies.folder.isVisible()
    closed(window)


def _reasons(store, cid):
    from photocull.memory import rules as memory
    return [e for e in memory.events(store, cid) if e["kind"] == "reason"]


def _away_and_back(window):
    """Another photo, then the first again (U10, review G2: keys sent to the window did not
    move the grid); the bar shows another change, or none, in between."""
    bar = window.viewer.correction
    shown = bar._current
    window.grid.setCurrentIndex(window.model.index(1))
    assert window.grid.currentIndex().row() == 1 and bar._current != shown
    window.grid.setCurrentIndex(window.model.index(0))
    assert window.grid.currentIndex().row() == 0 and bar._current == shown


def test_a_tick_change_for_the_saved_reason_is_saved_at_once(app, tmp_path, app_data):
    """T-19 U9 (review X1, X3): with the saved reason unchanged in the box, a tick click is
    saved at once, without a second wording, and is still there after switching photo and
    back. Enter again on it writes nothing new."""
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Wires cross the sky")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    cid = window.corrections["DSC_001"]
    bar.applies.summary.click()
    bar.applies.preset.click()  # folder only
    state = memory.correction(window.store, cid)
    assert (state["applies_to"], state["scope"]) == ("folder", "project")
    assert memory.events(window.store, cid)[-1]["kind"] == "applies_to"
    assert len(_reasons(window.store, cid)) == 1
    assert bar.saved.text() == "Saved as a rule" and not bar.unsaved()
    assert bar.applies.folder.isVisible()  # stays open after the save
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)  # Enter on the same text and tick
    assert len(memory.events(window.store, cid)) == 2
    _away_and_back(window)  # back to the corrected photo
    assert window.corrections["DSC_001"] == cid
    assert bar.reason.text() == "Wires cross the sky" and bar.applies.value() == "folder"
    closed(window)


def test_a_tick_change_beside_unsaved_text_waits_for_enter(app, tmp_path, app_data):
    """U9 (review X1, Proposed): with edited text in the box the tick is not saved alone; the
    bar says "Not saved: Enter saves", a refresh keeps it, and Enter saves both."""
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Wires cross the sky")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    cid = window.corrections["DSC_001"]
    bar.reason.setText("Wires cross every sky")  # edited, not saved
    bar.applies.summary.click()
    bar.applies.preset.click()  # folder only
    assert memory.correction(window.store, cid)["applies_to"] == "both"  # not saved yet
    assert bar.unsaved() and bar.saved.text() == "Not saved: Enter saves"
    window._update_info()  # the frequent refresh
    assert bar.applies.value() == "folder" and bar.reason.text() == "Wires cross every sky"
    assert bar.saved.text() == "Not saved: Enter saves"
    bar.applies.preset.click()  # back to the saved tick: nothing waits
    assert not bar.unsaved() and bar.saved.text() == "Saved as a rule"
    bar.applies.preset.click()
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    state = memory.correction(window.store, cid)
    assert (state["text"], state["applies_to"]) == ("Wires cross every sky", "folder")
    assert len(_reasons(window.store, cid)) == 2
    assert not bar.unsaved() and bar.saved.text() == "Rule updated"
    closed(window)


def test_a_tick_before_any_reason_goes_with_the_first_one(app, tmp_path, app_data):
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.applies.summary.click()
    bar.applies.folder.click()  # preset only, nothing typed yet
    assert not bar.unsaved()  # nothing to save without text
    cid = window.corrections["DSC_001"]
    assert memory.events(window.store, cid) == []
    bar.reason.setText("Mist is lovely")
    assert bar.saved.text() == "Not saved: Enter saves"
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert memory.correction(window.store, cid)["applies_to"] == "preset"
    closed(window)


def test_ticks_are_greyed_while_not_this_time_is_on(app, tmp_path, app_data):
    """U9 (review X2): the ticks cannot be changed during "Not this time"; back on, they can."""
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Wires cross the sky")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    cid = window.corrections["DSC_001"]
    bar.applies.summary.click()
    bar.one_off.click()
    assert not bar.applies.folder.isEnabled() and not bar.applies.preset.isEnabled()
    bar.applies.preset.click()  # disabled: no effect
    assert bar.applies.value() == "both"
    assert memory.correction(window.store, cid)["applies_to"] == "both"
    window._update_info()  # refreshed while one-off: still greyed
    assert not bar.applies.folder.isEnabled()
    bar.one_off.click()
    assert bar.applies.folder.isEnabled() and bar.applies.preset.isEnabled()
    bar.applies.preset.click()
    assert memory.correction(window.store, cid)["applies_to"] == "folder"
    _away_and_back(window)
    assert bar.applies.folder.isEnabled()  # a reopened change with one-off off
    closed(window)


def test_tick_boxes_have_their_own_gray_style_without_the_accent():
    """U9 (review X5, AESTHETICS): an outline on the control colour, a light-gray check, a
    dim check when disabled; the accent stays for selection and focus."""
    import re
    from pathlib import Path

    from photocull.ui import theme
    rules = re.findall(r"QCheckBox[^{]*\{[^}]*\}", theme.STYLESHEET)
    flat = " ".join(rules)
    assert "QCheckBox::indicator {" in flat and "QCheckBox::indicator:checked {" in flat
    assert "QCheckBox::indicator:disabled {" in flat
    assert f"background: {theme.CONTROL}; border: 1px solid {theme.TEXT_DIM}" in flat
    assert theme.ACCENT not in flat
    assert f'stroke="{theme.TEXT}"' in Path(theme.CHECK).read_text(encoding="utf-8")
    assert f'stroke="{theme.STAR_EMPTY}"' in Path(theme.CHECK_DISABLED).read_text(
        encoding="utf-8")


def test_applies_to_is_hidden_without_a_preset(app, tmp_path, app_data):
    from photocull.memory import rules as memory
    seed(tmp_path, app_data)
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    assert bar.reason.isVisible() and not bar.applies.isVisible()
    bar.reason.setText("Too dark")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    state = memory.correction(window.store, window.corrections["DSC_001"])
    assert (state["applies_to"], state["scope"]) == ("both", "project")
    closed(window)


def test_not_this_time_keeps_where_the_draft_applies(app, tmp_path, app_data):
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.applies.summary.click()
    bar.applies.folder.click()  # preset only
    bar.reason.setText("Wires spoil a landscape")
    bar.one_off.click()
    cid = window.corrections["DSC_001"]
    assert memory.events(window.store, cid)[-1]["scope"] == "preset"
    bar.one_off.click()  # undone: the draft becomes a preset rule
    state = memory.correction(window.store, cid)
    assert (state["applies_to"], state["scope"]) == ("preset", "preset")
    closed(window)


# ---- T-19 U10: every row of the tick control's state table (u10/README.md) ----

def _saved_reason(tmp_path, app_data, reason="Wires cross the sky"):
    """A corrected photo with a saved reason (ticked both) and the ticks opened."""
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText(reason)
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    bar.applies.summary.click()
    return window, bar, window.corrections["DSC_001"]


def _kinds(store, cid):
    from photocull.memory import rules as memory
    return [(e["kind"], e["text"], e["scope"]) for e in memory.events(store, cid)]


def test_a_tick_with_an_empty_box_goes_to_the_saved_reason(app, tmp_path, app_data):
    """Row 3 (review Y1, Proposed): an empty box stands for the saved reason, so a tick click is
    saved at once to it, and the box shows the reason that took the tick."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("")
    bar.applies.preset.click()  # folder only
    assert memory.correction(window.store, cid)["applies_to"] == "folder"
    assert _kinds(window.store, cid)[-1] == ("applies_to", None, "folder")
    assert bar.reason.text() == "Wires cross the sky"
    assert not bar.unsaved() and bar.saved.text() == "Saved as a rule"
    _away_and_back(window)
    assert bar.applies.value() == "folder"
    closed(window)


def _hk_wordings(window, folder):
    """What housekeeping reads for the first correction of the folder: (reason_wordings texts,
    reason_now). Only housekeeping treats wordings equal after trimming as one (U11, K1)."""
    from photocull.memory import housekeeping as hk
    from photocull.memory import rules as memory
    data = hk.build_input(window.store, "project", memory.folder_key(folder))
    corr = data.photos[0]["corrections"][0]
    return [w["text"] for w in corr["reason_wordings"]], corr["reason_now"]


def test_a_tick_beside_the_saved_reason_with_spaces_waits_for_enter(app, tmp_path, app_data):
    """Row 2 (U11, K1): the box differs from the saved reason (spaces), so it is an edit as in
    T-8: the tick waits for Enter, which saves the text as typed (main's bytes); housekeeping
    still reads one wording."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("  Wires cross the sky ")
    bar.applies.preset.click()
    assert len(memory.events(window.store, cid)) == 1  # nothing written yet
    assert bar.unsaved() and bar.saved.text() == "Not saved: Enter saves"
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    state = memory.correction(window.store, cid)
    assert (state["text"], state["applies_to"], state["rule_version"]) == (
        "  Wires cross the sky ", "folder", 2)
    assert _hk_wordings(window, tmp_path) == (["Wires cross the sky"], "Wires cross the sky")
    closed(window)


def test_enter_on_the_saved_reason_with_spaces_saves_it_as_typed(app, tmp_path, app_data):
    """Row 13 (U11, K1): the saved reason with a trailing space and the saved tick: Enter saves
    the text as typed, as T-8 on main does (rule text with the space, version 2); housekeeping
    reads one wording."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires cross the sky ")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert _kinds(window.store, cid) == [("reason", "Wires cross the sky", "both"),
                                         ("reason", "Wires cross the sky ", "both")]
    state = memory.correction(window.store, cid)
    assert (state["text"], state["rule_version"]) == ("Wires cross the sky ", 2)
    assert _hk_wordings(window, tmp_path) == (["Wires cross the sky"], "Wires cross the sky")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)  # Enter again on exactly the saved text
    assert len(memory.events(window.store, cid)) == 2  # writes nothing (U9)
    closed(window)


def test_text_edited_back_to_the_saved_reason_with_spaces_saves_it_as_typed(
        app, tmp_path, app_data):
    """Row 14 (U11, K1): a tick waited beside edited text, the text went back to the saved
    reason with a trailing space; Enter saves the text as typed with the tick (main: the same
    text with the dropdown's scope)."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires cross every sky")
    bar.applies.preset.click()  # waits
    bar.reason.setText("Wires cross the sky ")
    assert bar.saved.text() == "Not saved: Enter saves"
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert _kinds(window.store, cid) == [("reason", "Wires cross the sky", "both"),
                                         ("reason", "Wires cross the sky ", "folder")]
    state = memory.correction(window.store, cid)
    assert (state["text"], state["applies_to"]) == ("Wires cross the sky ", "folder")
    assert _hk_wordings(window, tmp_path) == (["Wires cross the sky"], "Wires cross the sky")
    closed(window)


def test_text_edited_back_to_exactly_the_saved_reason_saves_only_the_tick(
        app, tmp_path, app_data):
    """Row 14, exact text (U9/U10 kept): Enter saves the tick alone, no second wording."""
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires cross every sky")
    bar.applies.preset.click()  # waits
    bar.reason.setText("Wires cross the sky")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert _kinds(window.store, cid) == [("reason", "Wires cross the sky", "both"),
                                         ("applies_to", None, "folder")]
    closed(window)


def test_the_last_tick_cannot_be_taken_off_and_nothing_is_written(app, tmp_path, app_data):
    """Row 8 (review Y5): the refused click emits nothing and writes nothing."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.applies.preset.click()  # folder only, saved
    before = memory.events(window.store, cid)
    emitted = []
    bar.applies.changed.connect(emitted.append)
    bar.applies.folder.click()  # refused
    assert emitted == [] and bar.applies.folder.isChecked() and bar.applies.value() == "folder"
    assert memory.events(window.store, cid) == before
    assert bar.saved.text() == "Saved as a rule"
    closed(window)


def test_a_waiting_tick_beside_the_saved_reason_survives_not_this_time(app, tmp_path, app_data):
    """Row 18 (review Y2): a tick waiting beside text edited back to the saved reason is kept
    through "Not this time" and back, as a draft is."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires x")
    bar.applies.preset.click()  # waits
    bar.reason.setText("Wires cross the sky")  # back to the saved reason
    bar.one_off.click()
    assert bar.applies.value() == "folder"  # greyed, still showing the tick
    bar.one_off.click()
    state = memory.correction(window.store, cid)
    assert (state["text"], state["applies_to"], state["state"]) == (
        "Wires cross the sky", "folder", "active")
    assert len(_reasons(window.store, cid)) == 1
    assert bar.applies.value() == "folder" and bar.applies.folder.isEnabled()
    closed(window)


def test_enter_on_an_empty_box_saves_a_waiting_tick(app, tmp_path, app_data):
    """Row 12 (Proposed): a tick waited beside edited text, then the box was cleared: the bar
    still says "Not saved" and Enter saves the tick to the saved reason."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires x")
    bar.applies.preset.click()  # waits
    bar.reason.setText("")
    assert bar.unsaved() and bar.saved.text() == "Not saved: Enter saves"
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert memory.correction(window.store, cid)["applies_to"] == "folder"
    assert _kinds(window.store, cid)[-1] == ("applies_to", None, "folder")
    assert bar.reason.text() == "Wires cross the sky" and not bar.unsaved()
    closed(window)


def test_a_waiting_tick_with_an_empty_box_survives_not_this_time(app, tmp_path, app_data):
    """Row 20: row 12's state, then "Not this time" on and off."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires x")
    bar.applies.folder.click()  # preset only, waits
    bar.reason.setText("")
    bar.one_off.click()
    bar.one_off.click()
    state = memory.correction(window.store, cid)
    assert (state["text"], state["applies_to"]) == ("Wires cross the sky", "preset")
    assert len(_reasons(window.store, cid)) == 1
    closed(window)


def test_a_tick_before_any_reason_survives_not_this_time(app, tmp_path, app_data):
    """Row 21 (Proposed): with nothing to attach it to in the store, the bar keeps the tick
    through "Not this time" and back, and the first reason takes it."""
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.applies.summary.click()
    bar.applies.folder.click()  # preset only, nothing typed
    bar.one_off.click()
    bar.one_off.click()
    assert bar.applies.value() == "preset"
    bar.reason.setText("Mist is lovely")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    cid = window.corrections["DSC_001"]
    assert memory.correction(window.store, cid)["applies_to"] == "preset"
    closed(window)


def test_not_this_time_on_the_saved_reason_with_spaces_keeps_the_draft_as_typed(
        app, tmp_path, app_data):
    """Row 17 (U11, K1; final review Major 1, I-35): saved reason, a trailing space typed,
    "Not this time" on and off: main restores 'Shadows are dark ' (the draft as typed) and
    sends it; so does T-19. Housekeeping reads one wording."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data, reason="Shadows are dark")
    QTest.keyClick(bar.reason, Qt.Key.Key_End)
    QTest.keyClick(bar.reason, Qt.Key.Key_Space)
    bar.one_off.click()
    bar.one_off.click()
    assert bar.reason.text() == "Shadows are dark "
    state = memory.correction(window.store, cid)
    assert (state["text"], state["rule_version"]) == ("Shadows are dark ", 2)
    assert [r["text"] for r in memory.context_for(window.store, tmp_path, on=True).rules] == [
        "Shadows are dark "]
    assert _hk_wordings(window, tmp_path) == (["Shadows are dark"], "Shadows are dark")
    closed(window)


def test_a_removed_rule_shows_as_off(app, tmp_path, app_data):
    """Row 10 (Proposed): a rule in state 'removed' (stores of 2026-12-07) is off: the bar shows
    "Not this time" on, ticks and box greyed; the toggle off switches the rule on again."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    closed(window)
    from photocull.store.db import Store
    store = Store(app_data)
    store.execute("UPDATE rules SET state='removed'")
    store.close()
    window = opened(tmp_path)
    wait_until(lambda: not window.viewer.correction.isHidden())
    bar = window.viewer.correction
    assert bar.one_off.isChecked()
    assert not bar.applies.folder.isEnabled() and not bar.reason.isEnabled()
    assert bar.saved.text() == "Not this time: rule off"
    bar.one_off.click()
    state = memory.correction(window.store, cid)
    assert (state["state"], state["text"]) == ("active", "Wires cross the sky")
    assert bar.applies.folder.isEnabled() and bar.reason.isEnabled()
    assert len(_reasons(window.store, cid)) == 1
    closed(window)


def test_deleting_the_current_rule_starts_the_ticks_afresh(app, tmp_path, app_data):
    """Row 26 (guard): after the current change's rule is deleted the ticks are back to both."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.applies.preset.click()  # folder only, saved
    bar.one_off.click()
    bar.rule_deletes[cid].click()
    assert memory.correction(window.store, cid)["state"] == "deleted"
    assert bar.applies.value() == "both" and not bar.one_off.isChecked()
    assert bar.reason.text() == "" and bar.applies.folder.isEnabled()
    closed(window)


def test_deleting_a_draft_only_line_starts_the_ticks_afresh(app, tmp_path, app_data):
    """Row 26 for a draft kept by "Not this time" without any saved reason (round 3, H1)."""
    from photocull.memory import rules as memory
    seed(tmp_path, app_data, preset="trip")
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Draft only")
    bar.applies.summary.click()
    bar.applies.folder.click()  # preset only
    bar.one_off.click()
    cid = window.corrections["DSC_001"]
    bar.rule_deletes[cid].click()
    assert memory.correction(window.store, cid)["state"] == "deleted"
    assert bar.applies.value() == "both" and not bar.one_off.isChecked()
    closed(window)


def test_not_this_time_after_a_delete_shows_as_on_and_keeps_its_draft(app, tmp_path, app_data):
    """Rows 32, 33 (U10 review F1, F2): after the current rule is deleted, "Not this time" opens
    the change again: the toggle and its label agree after switching photo and back, and a
    draft typed then becomes a new rule when it is undone."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.one_off.click()
    bar.rule_deletes[cid].click()
    bar.one_off.click()  # on, nothing typed
    _away_and_back(window)
    assert bar.one_off.isChecked() and bar.saved.text() == "Not this time"
    assert not bar.reason.isEnabled()
    bar.one_off.click()  # off again, nothing typed: deleted as before (review G1)
    assert memory.correction(window.store, cid)["state"] == "deleted"
    assert not bar.one_off.isChecked() and bar.saved.text() == ""
    bar.reason.setText("New wording typed")
    bar.applies.folder.click()  # preset only
    bar.one_off.click()
    bar.one_off.click()
    state = memory.correction(window.store, cid)
    assert (state["state"], state["text"], state["applies_to"]) == (
        "active", "New wording typed", "preset")
    rules = window.store.execute("SELECT id, state FROM rules ORDER BY id")
    assert [r["state"] for r in rules] == ["deleted", "active"]  # a new rule
    closed(window)


def test_the_history_switch_of_the_current_change_keeps_a_waiting_tick(app, tmp_path, app_data):
    """Row 18 by the history line's switch (the same as "Not this time")."""
    from photocull.memory import rules as memory
    window, bar, cid = _saved_reason(tmp_path, app_data)
    bar.reason.setText("Wires x")
    bar.applies.preset.click()  # waits
    bar.reason.setText("Wires cross the sky")
    bar.rule_switches[cid].click()  # off
    bar.rule_switches[cid].click()  # on again
    state = memory.correction(window.store, cid)
    assert (state["state"], state["applies_to"]) == ("active", "folder")
    assert len(_reasons(window.store, cid)) == 1
    closed(window)


def test_not_this_time_off_again_brings_the_reason_back(app, tmp_path, app_data):
    """I-12 part 1, review C-m5: a saved reason, and a draft never saved."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data)
    window = opened(tmp_path)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Too dark")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    rule = window.store.execute("SELECT id FROM rules")[0]["id"]
    bar.one_off.click()
    assert bar.reason.text() == "" and memory.context_for(window.store, tmp_path, on=True).rules == []
    assert bar.saved.text() == "Not this time: rule off" and "Too dark · off" in NL.join(bar.history_lines())
    bar.one_off.click()
    assert bar.reason.text() == "Too dark" and bar.saved.text() == "Saved as a rule"
    assert [r["id"] for r in memory.context_for(window.store, tmp_path, on=True).rules] == [rule]
    assert [r["text"] for r in memory.context_for(window.store, tmp_path, on=True).rules] == [
        "Too dark"]

    window.grid.setCurrentIndex(window.model.index(1))
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_2)
    bar.reason.setText("Left edge soft")  # typed, Enter not pressed
    bar.one_off.click()
    rec = memory.correction(window.store, window.corrections["DSC_002"])
    assert rec["events"][-1]["text"] == "Left edge soft" and rec["rule_id"] is None
    assert "Left edge soft · off" in NL.join(bar.history_lines())
    bar.one_off.click()
    assert bar.reason.text() == "Left edge soft" and bar.saved.text() == "Saved as a rule"
    assert window.store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 2
    closed(window)


def test_rating_before_the_answers_arrive_is_still_recorded(app, tmp_path, app_data):
    """Review C-M7: identity and answer are looked up at once when still loading."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    window._answers_generation += 1  # the background lookup's result is dropped: never arrives
    wait_until(lambda: len(window.model.ratings) == 1)
    QTest.keyClick(window, Qt.Key.Key_1)
    assert window.statusBar().currentMessage() != ""
    stem_hash = window.source_hashes["DSC_001"]
    assert window.store.rating(stem_hash)["origin"] == "app"
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert (rec["model_stars"], rec["user_stars"]) == (4, 1)
    assert not window.viewer.correction.isHidden()
    closed(window)


def test_a_corrected_frame_becomes_current(app, tmp_path, app_data):
    """Review C-m7: the only selected frame differs from the current one."""
    seed(tmp_path, app_data)
    window = opened(tmp_path)
    grid = window.grid
    grid.setCurrentIndex(window.model.index(2))
    grid.selectionModel().select(window.model.index(0),
                                 grid.selectionModel().SelectionFlag.ClearAndSelect)
    assert grid.currentIndex().row() == 2
    QTest.keyClick(window, Qt.Key.Key_1)  # rates DSC_001, the selected one
    assert "DSC_001" in window.corrections
    assert window.model.frames[grid.currentIndex().row()].stem == "DSC_001"
    closed(window)


def test_bar_lists_every_change_of_the_photo_after_reopening(app, tmp_path, app_data):
    """Lucas, 2026-12-07: one rule per change; the bar lists the photo's changes, newest first."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Too dark")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_2)  # a new change of the same photo
    assert bar.reason.text() == "" and bar.saved.text() == ""
    bar.reason.setText("Fine when small")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert bar.saved.text() == "Saved as a rule"
    assert [r["text"] for r in memory.context_for(window.store, tmp_path, on=True).rules] == [
        "Too dark", "Fine when small"]
    bar.one_off.click()  # switches off only the current change's rule
    closed(window)

    window = opened(tmp_path, n=1)  # reopened
    wait_until(lambda: not window.viewer.correction.isHidden())
    bar = window.viewer.correction
    lines = bar.history_lines()
    assert len(lines) == 2
    assert lines[0].endswith("  1 → 2  Fine when small · off")
    assert lines[1].endswith("model 4 → 1  Too dark · active")
    assert lines[0][:4].isdigit() and "Earlier rule" not in bar.saved.text()
    assert bar.saved.text() == "Not this time: rule off" and bar.one_off.isChecked()
    assert [r["text"] for r in memory.context_for(window.store, tmp_path, on=True).rules] == [
        "Too dark"]
    closed(window)


def test_correction_cites_the_answer_on_screen(app, tmp_path, app_data):
    """Reviews C-M8 / CL-m8: a newer answer recorded meanwhile is not the one corrected."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    shown = window.answers["DSC_001"]["id"]
    window.store.record_assessment(
        source_hash=window.source_hashes["DSC_001"], cache_key="k2", run_id="r2",
        backend="ollama", model="other", prompt_sha="p", preview_key="v", preview_source="jpeg",
        status="ok", score=10, stars=1, reason="Blurred", uncertain=0, calls=1, log_path="y")
    QTest.keyClick(window, Qt.Key.Key_1)  # differs from the 4 stars shown
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert (rec["assessment_id"], rec["model_stars"]) == (shown, 4)
    closed(window)


def test_change_back_to_the_model_stars_shows_the_reason_field(app, tmp_path, app_data):
    """Lucas, 2026-12-07: model 4, user 1, then back to 4 is a change and gets a correction."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Too dark")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    first = window.corrections["DSC_001"]
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_4)  # back to the model's stars
    assert not bar.isHidden() and window.corrections["DSC_001"] != first
    assert bar.reason.text() == "" and bar.reason.isEnabled()
    assert "back to the model" in window.statusBar().currentMessage()
    bar.reason.setText("Fine when small")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert (rec["model_stars"], rec["user_stars"], rec["reason"]) == (4, 4, "Fine when small")
    assert len(bar.history_lines()) == 2
    closed(window)


def test_each_history_line_switches_its_own_rule(app, tmp_path, app_data):
    """Lucas, 2026-12-07: an older change's rule can be switched off and on from its line."""
    from photocull.memory import rules as memory

    def active():
        return [r["text"] for r in memory.context_for(window.store, tmp_path, on=True).rules]

    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    for key, reason in ((Qt.Key.Key_1, "Too dark"), (Qt.Key.Key_2, "Fine when small"),
                        (Qt.Key.Key_3, None)):
        window.grid.setFocus()
        QTest.keyClick(window, key)
        if reason:
            bar.reason.setText(reason)
            QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    oldest, middle, _newest = (c["id"] for c in reversed(
        memory.correction(window.store, window.corrections["DSC_001"])["history"]))
    assert set(bar.rule_switches) == {oldest, middle}
    assert len(bar.history_lines()) == 2  # the no-reason change is not listed
    assert bar.history_lines()[1].endswith("4 → 1  Too dark · active")
    switch = bar.rule_switches[oldest]
    assert switch.isChecked() and switch.focusPolicy() != Qt.FocusPolicy.StrongFocus
    switch.click()  # off
    assert active() == ["Fine when small"]
    assert bar.history_lines()[1].endswith("4 → 1  Too dark · off")
    assert not bar.rule_switches[oldest].isChecked()
    assert not bar.one_off.isChecked()  # the current change is untouched
    events = memory.correction(window.store, oldest)["events"]
    assert [e["kind"] for e in events] == ["reason", "one_off"]  # appended, nothing rewritten
    bar.rule_switches[oldest].click()  # on again
    assert active() == ["Too dark", "Fine when small"]
    assert bar.history_lines()[1].endswith("4 → 1  Too dark · active")
    assert [e["kind"] for e in memory.correction(window.store, oldest)["events"]] == [
        "reason", "one_off", "one_off_cleared"]
    assert not any(s.hasFocus() for s in bar.rule_switches.values())
    QTest.keyClick(window, Qt.Key.Key_5)  # rating keys still work
    assert window.model.rating(0) == 5
    closed(window)


def test_sort_popup_is_one_frameless_rounded_panel(app):
    """Lucas, 2026-12-07: no square window frame or shadow behind the rounded list."""
    window = MainWindow()
    container = window.sort_key.view().parentWidget()
    flags = container.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint and flags & Qt.WindowType.NoDropShadowWindowHint
    assert container.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert window.sort_key.view().objectName() == "comboPopup"
    window.close()


def corrections_count(window):
    return window.store.execute("SELECT COUNT(*) FROM corrections")[0][0]


def active_rules(window, folder):
    from photocull.memory import rules as memory
    return [r["text"] for r in memory.context_for(window.store, folder, on=True).rules]


def test_clear_goes_back_to_the_faded_model_stars_and_switches_earlier_rules_off(
        app, tmp_path, app_data):
    """Lucas, final spec 2026-12-08: Clear acts only on a user rating; it shows the faded model
    stars again (file unrated), is a change with an optional reason, and switches the photo's
    earlier rules off; each can be switched on again."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=2)
    window = opened(tmp_path, n=2)
    bar = window.viewer.correction
    window.viewer.auto_advance.setChecked(True)
    QTest.keyClick(window, Qt.Key.Key_1)
    bar.reason.setText("Too dark")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_0)
    assert window.grid.currentIndex().row() == 0  # a change: auto-advance waits for a reason
    assert "Cleared the rating" in window.statusBar().currentMessage()
    assert window.model.rating(0) == 0
    assert read_rating(Frame("DSC_001", jpeg=tmp_path / "DSC_001.JPG")).rating == 0
    assert window.viewer.rating_bar.rating == 0 and window.viewer.rating_bar.suggestion == 4
    assert window.model.suggestion(0) == 4  # faded model stars, as on a photo never rated
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert (rec["model_stars"], rec["user_stars"]) == (4, 0)
    assert active_rules(window, tmp_path) == []  # the earlier rule is off
    assert not bar.reason.isHidden() and bar.reason.text() == ""
    assert len(bar.history_lines()) == 1  # the clear has no reason yet: not listed
    assert bar.history_lines()[0].endswith("model 4 → 1  Too dark · off")
    bar.reason.setText("Decide later")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert active_rules(window, tmp_path) == ["Decide later"]
    lines = bar.history_lines()
    assert lines[0].endswith("  1 → cleared  Decide later · active")
    assert lines[1].endswith("model 4 → 1  Too dark · off")
    oldest = memory.correction(window.store, window.corrections["DSC_001"])["history"][-1]["id"]
    bar.rule_switches[oldest].click()  # switched back on from its line
    assert active_rules(window, tmp_path) == ["Too dark", "Decide later"]
    window.grid.setFocus()
    message = window.statusBar().currentMessage()
    QTest.keyClick(window, Qt.Key.Key_0)  # no user rating now: nothing
    assert corrections_count(window) == 2 and window.statusBar().currentMessage() == message
    assert window.store.rating(window.source_hashes["DSC_001"])["rating"] == 0
    from photocull.export import app_rating
    assert app_rating(window.store, window.model.frames[0]) == 0  # export writes unrated
    closed(window)

    window = opened(tmp_path, n=2)  # reopened: faded model stars, the history still listed
    bar = window.viewer.correction
    wait_until(lambda: len(bar.history_lines()) == 2)
    assert window.viewer.rating_bar.suggestion == 4 and window.model.suggestion(0) == 4
    assert bar.history_lines()[0].endswith("1 → cleared  Decide later · active")
    closed(window)


def test_backspace_clears_like_0(app, tmp_path, app_data):
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    QTest.keyClick(window, Qt.Key.Key_3)
    QTest.keyClick(window, Qt.Key.Key_Backspace)
    assert window.model.rating(0) == 0 and window.viewer.rating_bar.suggestion == 4
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert rec["user_stars"] == 0 and corrections_count(window) == 2
    closed(window)


def test_clear_on_a_never_rated_photo_does_nothing(app, tmp_path, app_data):
    """Lucas, 2026-12-08: Clear acts only when the user has a rating; faded model stars stay."""
    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    message = window.statusBar().currentMessage()
    for key in (Qt.Key.Key_0, Qt.Key.Key_Backspace):
        QTest.keyClick(window, key)
    assert window.model.rating(0) == 0 and window.viewer.rating_bar.suggestion == 4
    assert window.model.suggestion(0) == 4 and corrections_count(window) == 0
    assert window.viewer.correction.isHidden()
    assert window.statusBar().currentMessage() == message
    closed(window)


def test_clear_does_nothing_without_a_rating_or_an_answer(app, tmp_path, app_data):
    window = _open(tmp_path, [("DSC_0001", 0)])
    QTest.keyClick(window, Qt.Key.Key_0)
    assert window.model.rating(0) == 0
    assert window.store is None or corrections_count(window) == 0
    assert window.viewer.correction.isHidden()
    window.close()
    window.model.pool.waitForDone()


def test_changes_without_a_reason_are_not_listed(app, tmp_path, app_data):
    """Lucas, 2026-12-07: the bar lists only changes with a reason; "previous" is still the
    real previous rating."""
    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    for key, reason in ((Qt.Key.Key_1, "Too dark"), (Qt.Key.Key_2, None),
                        (Qt.Key.Key_5, "Great after all")):
        window.grid.setFocus()
        QTest.keyClick(window, key)
        if reason:
            bar.reason.setText(reason)
            QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    lines = bar.history_lines()
    assert len(lines) == 2 and corrections_count(window) == 3
    assert lines[0].endswith("  2 → 5  Great after all · active")
    assert lines[1].endswith("model 4 → 1  Too dark · active")
    closed(window)


def test_an_off_rule_can_be_deleted_from_its_line(app, tmp_path, app_data):
    """Lucas, final spec 2026-12-08: a × on a rule that is off deletes it: gone from the bar,
    never sent again, not undoable in the app; the text stays in the database."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    for key, reason in ((Qt.Key.Key_1, "Too dark"), (Qt.Key.Key_2, "Fine when small")):
        window.grid.setFocus()
        QTest.keyClick(window, key)
        bar.reason.setText(reason)
        QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    oldest = memory.correction(window.store, window.corrections["DSC_001"])["history"][-1]["id"]
    assert bar.rule_deletes == {}  # both rules on: no ×
    bar.rule_switches[oldest].click()  # off
    assert set(bar.rule_deletes) == {oldest}
    bar.rule_deletes[oldest].click()
    lines = bar.history_lines()
    assert len(lines) == 1 and lines[0].endswith("1 → 2  Fine when small · active")
    assert active_rules(window, tmp_path) == ["Fine when small"]
    assert [e["kind"] for e in memory.events(window.store, oldest)] == [
        "reason", "one_off", "deleted"]
    assert corrections_count(window) == 2
    assert "deleted" in window.statusBar().currentMessage()
    closed(window)

    window = opened(tmp_path, n=1)  # reopened: still gone
    wait_until(lambda: len(window.viewer.correction.history_lines()) == 1)
    assert active_rules(window, tmp_path) == ["Fine when small"]
    closed(window)


def test_apply_model_stars_rates_only_unrated_photos_with_an_answer(app, tmp_path, app_data,
                                                                   monkeypatch):
    """Lucas, final spec 2026-12-08: the model's stars become the rating of every photo the
    user has not rated and the model answered; no correction, no history."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=3)
    make_jpeg(tmp_path / "DSC_009.JPG", color=(10, 10, 200))  # no model answer
    asked = []

    def question(_parent, _title, text, *args, **kwargs):
        asked.append(text)
        return QtWidgets.QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.answers) == 3 and len(window.model.ratings) == 4)
    window.grid.setCurrentIndex(window.model.index(1))
    QTest.keyClick(window, Qt.Key.Key_2)  # DSC_002: the user's own rating
    window.apply_model_stars()
    assert asked == ["Write the model's stars to 2 unrated photos?"]
    assert [window.model.rating(r) for r in range(4)] == [4, 2, 4, 0]
    for name, stars in (("DSC_001", 4), ("DSC_002", 2), ("DSC_003", 4), ("DSC_009", 0)):
        assert read_rating(Frame(name, jpeg=tmp_path / f"{name}.JPG")).rating == stars
    assert [window.model.suggestion(r) for r in range(4)] == [0, 0, 0, 0]  # opaque now
    assert corrections_count(window) == 1  # only the user's own change
    assert window.statusBar().currentMessage() == "Applied model stars to 2 photos"
    assert window.store.rating(window.source_hashes["DSC_001"])["origin"] == "app"
    window.grid.setCurrentIndex(window.model.index(0))
    window.grid.setFocus()
    QTest.keyClick(window, Qt.Key.Key_0)  # Clear works as on any rated photo
    assert window.model.rating(0) == 0 and window.viewer.rating_bar.suggestion == 4
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert (rec["model_stars"], rec["user_stars"]) == (4, 0)
    window.apply_model_stars()
    assert asked[-1] == "Write the model's stars to 1 unrated photos?"
    assert window.model.rating(0) == 4 and "DSC_001" not in window.corrections
    window.apply_model_stars()  # nothing left: no question
    assert len(asked) == 2
    assert window.statusBar().currentMessage() == "No unrated photos with a model answer"
    closed(window)


def test_apply_model_stars_asks_first_and_no_writes_nothing(app, tmp_path, app_data,
                                                           monkeypatch):
    seed(tmp_path, app_data, n=1)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.No)
    window = opened(tmp_path, n=1)
    assert any(a.text() == "Apply model stars" for a in window.findChildren(QtGui.QAction))
    window.apply_model_stars()
    assert window.model.rating(0) == 0
    assert read_rating(Frame("DSC_001", jpeg=tmp_path / "DSC_001.JPG")).rating == 0
    closed(window)


def test_clear_acts_only_on_the_selected_frames_the_user_rated(app, tmp_path, app_data):
    seed(tmp_path, app_data, n=3)
    window = opened(tmp_path, n=3)
    window.grid.setCurrentIndex(window.model.index(1))
    QTest.keyClick(window, Qt.Key.Key_5)
    window.grid.selectAll()
    QTest.keyClick(window, Qt.Key.Key_Backspace)
    assert [window.model.rating(r) for r in range(3)] == [0, 0, 0]
    assert [window.model.suggestion(r) for r in range(3)] == [4, 4, 4]
    assert corrections_count(window) == 2  # model 4 → 5, 5 → cleared; nothing for the others
    window.grid.selectAll()
    QTest.keyClick(window, Qt.Key.Key_1)
    window.grid.selectAll()
    QTest.keyClick(window, Qt.Key.Key_0)
    assert [window.model.rating(r) for r in range(3)] == [0, 0, 0]
    assert corrections_count(window) == 2 + 3 + 3
    closed(window)


def test_typing_backspace_in_the_reason_field_only_edits_the_text(app, tmp_path, app_data):
    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    QTest.keyClick(window, Qt.Key.Key_1)
    bar = window.viewer.correction
    bar.reason.setFocus()
    QTest.keyClicks(bar.reason, "Too darkk")
    QTest.keyClick(bar.reason, Qt.Key.Key_Backspace)
    assert bar.reason.text() == "Too dark" and window.model.rating(0) == 1
    closed(window)


# ---- fix round after the final reviews of 2026-12-08 (T-8 F1 to F11) ----

def add_answer(app_data, path, stars=4, status="ok"):
    """A model answer for one file in the store (failed when status is not 'ok')."""
    from photocull.store.db import Store
    from photocull.store.identity import content_hash

    store = Store(app_data)
    fields = {"source_hash": content_hash(path), "cache_key": f"k-{status}", "run_id": "r",
              "backend": "ollama", "model": "gemma4:26b", "prompt_sha": "p", "preview_key": "v",
              "preview_source": "jpeg", "status": status, "calls": 1, "log_path": "x.jsonl"}
    if status == "ok":
        fields |= {"score": 72, "stars": stars, "reason": "Sharp", "uncertain": 0}
    else:
        fields |= {"error": "made-up failure"}
    answer_id = store.record_assessment(**fields)
    store.close()
    return answer_id


def hold_rating_reads(monkeypatch):
    """The background rating read waits until the returned event is set (a slow disk)."""
    import threading

    from photocull.ui import main_window as mw

    gate = threading.Event()
    real = mw.read_rating

    def slow(frame):
        if threading.current_thread() is not threading.main_thread():
            gate.wait(30)
        return real(frame)

    monkeypatch.setattr(mw, "read_rating", slow)
    return gate


def say_yes(monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes)


def test_apply_while_ratings_load_never_overwrites_a_rating(app, tmp_path, app_data,
                                                            monkeypatch):
    """F1 (C2-1, S-1): answers arrive first, the user's rating of 2 is still being read."""
    photos = seed(tmp_path, app_data, n=2)
    write_rating(Frame("DSC_001", jpeg=photos[0]), 2)
    say_yes(monkeypatch)
    gate = hold_rating_reads(monkeypatch)
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    try:
        wait_until(lambda: len(window.answers) == 2)
        assert window.model.ratings == {}
        window.apply_model_stars()
        assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 2
        assert read_rating(Frame("DSC_002", jpeg=photos[1])).rating == 0
        assert "still loading" in window.statusBar().currentMessage()
    finally:
        gate.set()
    wait_until(lambda: len(window.model.ratings) == 2)
    window.apply_model_stars()
    assert [read_rating(Frame(p.stem, jpeg=p)).rating for p in photos] == [2, 4]
    closed(window)


def test_apply_skips_a_photo_whose_rating_is_not_in_the_viewer(app, tmp_path, app_data,
                                                               monkeypatch):
    """F1 (C2-1 probe): a rating missing from the viewer reads as unknown, not as unrated."""
    from photocull.store.identity import content_hash

    photos = seed(tmp_path, app_data, n=1)
    write_rating(Frame("DSC_001", jpeg=photos[0]), 2)
    say_yes(monkeypatch)
    window = opened(tmp_path, n=1)
    window.store.record_rating(content_hash(photos[0]), 2, "app")
    window.model.ratings.clear()  # as if the read were still pending
    window.apply_model_stars()
    assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 2
    assert window.store.rating(content_hash(photos[0]))["rating"] == 2
    closed(window)


def test_early_clear_clears_a_rated_photo_before_its_rating_arrives(app, tmp_path, app_data,
                                                                    monkeypatch):
    """F1 (C2-1): Clear resolves the frame's rating instead of reading a pending one as 0."""
    photos = seed(tmp_path, app_data, n=1)
    write_rating(Frame("DSC_001", jpeg=photos[0]), 2)
    gate = hold_rating_reads(monkeypatch)
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    try:
        wait_until(lambda: len(window.answers) == 1)
        QTest.keyClick(window, Qt.Key.Key_0)
        assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 0
        assert corrections_count(window) == 1
    finally:
        gate.set()
    wait_until(lambda: window.model.ratings_complete)
    assert window.model.rating(0) == 0  # the late background read does not bring the 2 back
    closed(window)


def test_apply_skips_a_frame_whose_files_disagree(app, tmp_path, app_data, monkeypatch):
    """F1 (S-1 second form): JPEG says 0, the RAW's sidecar says 3: not an unrated photo."""
    from photocull.metadata.ratings import write_jpeg_rating, write_raw_rating

    jpeg = make_jpeg(tmp_path / "DSC_001.JPG")
    raw = tmp_path / "DSC_001.NEF"
    raw.write_bytes(b"raw")
    write_jpeg_rating(jpeg, 0)
    write_raw_rating(raw, 3)
    add_answer(app_data, jpeg)
    say_yes(monkeypatch)
    window = opened(tmp_path, n=1)
    assert not window.model.consistent(0)
    window.apply_model_stars()
    info = read_rating(Frame("DSC_001", jpeg=jpeg, raw=raw))
    assert info.sources == {"DSC_001.JPG": 0, "DSC_001.xmp": 3}
    closed(window)


def test_clear_switches_off_the_rule_of_a_raw_rated_before_its_jpeg(app, tmp_path, app_data):
    """F2 (C2-2, S-4): the rule was saved under the RAW's hash; the JPEG appeared later."""
    from photocull.memory import rules as memory

    raw = tmp_path / "A.NEF"
    raw.write_bytes(b"II*\x00" + b"synthetic" * 100)
    add_answer(app_data, raw)
    window = opened(tmp_path, n=1)
    window.rate_current(2)
    window._save_reason("RAW rule", "project")
    assert active_rules(window, tmp_path) == ["RAW rule"]
    closed(window)
    make_jpeg(tmp_path / "A.JPG")
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    wait_until(lambda: len(bar.history_lines()) == 1)
    window.rate_current(0)
    assert active_rules(window, tmp_path) == []
    window._save_reason("Cleared after the JPEG came", "project")
    lines = bar.history_lines()
    assert lines[0].endswith("2 → cleared  Cleared after the JPEG came · active")
    assert lines[1].endswith("model 4 → 2  RAW rule · off")
    raw_rule = memory.correction(window.store, window.corrections["A"],
                                 hashes=window.frame_hashes["A"])["history"][-1]["id"]
    assert set(bar.rule_switches) == {window.corrections["A"], raw_rule}
    closed(window)


def test_clear_after_apply_is_a_new_change_with_the_real_previous_rating(app, tmp_path,
                                                                        app_data, monkeypatch):
    """F3 (C2-3, S-2): Clear, Apply, Clear records a second Clear and switches its rule off;
    a change after Apply starts from the applied stars."""
    from photocull.memory import rules as memory

    seed(tmp_path, app_data, n=1)
    say_yes(monkeypatch)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    window.rate_current(2)
    window.rate_current(0)
    window._save_reason("clear one", "project")
    first_clear = window.corrections["DSC_001"]
    window.apply_model_stars()
    assert window.model.rating(0) == 4
    window.rate_current(0)
    second_clear = window.corrections["DSC_001"]
    assert second_clear != first_clear and corrections_count(window) == 3
    assert active_rules(window, tmp_path) == []
    assert memory.correction(window.store, second_clear)["previous_stars"] == 4
    window.apply_model_stars()
    window.rate_current(2)
    window._save_reason("changed applied stars", "project")
    lines = bar.history_lines()
    assert lines[0].endswith("4 → 2  changed applied stars · active")
    assert lines[1].endswith("2 → cleared  clear one · off")
    closed(window)


def test_clear_that_fails_to_record_changes_nothing_and_can_be_retried(app, tmp_path, app_data,
                                                                      monkeypatch):
    """F4 (C2-4, S-5): one transaction; a failure puts the file back, a retry works."""
    seed(tmp_path, app_data, n=1)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda _p, _t, text, *a, **k: warnings.append(text))
    window = opened(tmp_path, n=1)
    photo = Frame("DSC_001", jpeg=tmp_path / "DSC_001.JPG")
    window.rate_current(2)
    window._save_reason("still sent", "project")
    window.store.execute("CREATE TRIGGER fail_off BEFORE INSERT ON correction_events "
                         "WHEN NEW.kind='one_off' BEGIN SELECT RAISE(ABORT, 'injected'); END")
    window.rate_current(0)
    assert warnings and "injected" in warnings[0]
    assert read_rating(photo).rating == 2 and window.model.rating(0) == 2
    assert corrections_count(window) == 1
    assert window.store.rating(window.source_hashes["DSC_001"])["rating"] == 2
    assert active_rules(window, tmp_path) == ["still sent"]
    window.store.execute("DROP TRIGGER fail_off")
    window.rate_current(0)
    assert read_rating(photo).rating == 0 and corrections_count(window) == 2
    assert active_rules(window, tmp_path) == []
    closed(window)


@pytest.mark.parametrize("answer", [None, "failed"])
def test_clear_of_a_rated_photo_without_an_answer_is_recorded(app, tmp_path, app_data, answer):
    """F5 (C2-5): Clear on a photo the user rated is a change even without a model answer;
    the reason field is offered."""
    from photocull.memory import rules as memory

    photo = make_jpeg(tmp_path / "DSC_001.JPG")
    if answer:
        add_answer(app_data, photo, status=answer)
    write_rating(Frame("DSC_001", jpeg=photo), 2)
    window = MainWindow()
    window.show()
    window.open_folder(tmp_path)
    wait_until(lambda: len(window.model.ratings) == 1)
    window.rate_current(0)
    assert read_rating(Frame("DSC_001", jpeg=photo)).rating == 0
    assert corrections_count(window) == 1
    rec = memory.correction(window.store, window.corrections["DSC_001"])
    assert (rec["user_stars"], rec["previous_stars"], rec["assessment_id"]) == (0, 2, None)
    bar = window.viewer.correction
    assert not bar.isHidden() and not bar.reason.isHidden()
    window._save_reason("not sure yet", "project")
    assert bar.history_lines()[0].endswith("2 → cleared  not sure yet · active")
    closed(window)


@pytest.mark.parametrize("case", ["failed rerun", "raw only"])
def test_apply_uses_the_latest_successful_answer_of_any_file(app, tmp_path, app_data,
                                                             monkeypatch, case):
    """F7 (C2-8): an ok answer followed by a failed rerun, or an ok answer only on the RAW."""
    jpeg = make_jpeg(tmp_path / "DSC_001.JPG")
    frame = Frame("DSC_001", jpeg=jpeg)
    if case == "failed rerun":
        add_answer(app_data, jpeg)
        add_answer(app_data, jpeg, status="failed")
    else:
        raw = tmp_path / "DSC_001.NEF"
        raw.write_bytes(b"II*\x00" + b"synthetic" * 100)
        frame = Frame("DSC_001", jpeg=jpeg, raw=raw)
        add_answer(app_data, raw)
        add_answer(app_data, jpeg, status="failed")
    say_yes(monkeypatch)
    window = opened(tmp_path, n=1)
    assert window.answers["DSC_001"]["status"] == "failed"  # the newest answer is shown
    assert window.model.suggestion(0) == 4  # faded: the stars Apply writes
    window.apply_model_stars()
    assert read_rating(frame).rating == 4 and read_rating(frame).consistent
    closed(window)


def test_deleting_the_current_change_resets_the_bar(app, tmp_path, app_data):
    """F9 (S-3): after deleting the current change's rule the bar is an empty, enabled reason
    field, and a new reason makes a new rule."""
    seed(tmp_path, app_data, n=1)
    window = opened(tmp_path, n=1)
    bar = window.viewer.correction
    QTest.keyClick(window, Qt.Key.Key_2)
    bar.reason.setText("r2")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    bar.one_off.setChecked(True)
    cid = window.corrections["DSC_001"]
    bar.rule_deletes[cid].click()
    assert bar.history_lines() == []
    assert not bar.one_off.isChecked() and bar.reason.isEnabled() and bar.reason.text() == ""
    assert bar.saved.text() == ""
    bar.reason.setText("new")
    QTest.keyClick(bar.reason, Qt.Key.Key_Return)
    assert active_rules(window, tmp_path) == ["new"]
    assert bar.history_lines()[0].endswith("model 4 → 2  new · active")
    closed(window)


def test_clear_says_earlier_rules_off_only_when_there_were_some(app, tmp_path, app_data):
    """F11 (S-8)."""
    seed(tmp_path, app_data, n=2)
    window = opened(tmp_path, n=2)
    window.rate_current(2)  # no reason: no rule
    window.rate_current(0)
    assert window.statusBar().currentMessage().startswith("Cleared the rating. ")
    window.rate_current(1)
    window._save_reason("too dark", "project")
    window.rate_current(0)
    assert window.statusBar().currentMessage().startswith(
        "Cleared the rating, earlier rules off. ")
    window.grid.selectAll()
    QTest.keyClick(window, Qt.Key.Key_3)
    window.grid.selectAll()
    QTest.keyClick(window, Qt.Key.Key_0)
    assert window.statusBar().currentMessage() == "Cleared 2 frame(s)"
    closed(window)


# ---- Apply on photos whose file says 0 but whose app copy holds a rating (2026-12-08) ----

def answer_warnings(monkeypatch, *answers):
    """Stands in for the per-photo warning: each call takes the next (apply, use_for_all)
    answer; returns the list of (text, remaining) the warnings were shown with."""
    from photocull.ui import main_window as mw

    shown, queue = [], list(answers)

    def ask(_parent, text, remaining):
        shown.append((text, remaining))
        return queue.pop(0)

    monkeypatch.setattr(mw, "ask_mismatch", ask, raising=False)
    return shown


def app_rated(window, photo, stars):
    """The app copy says `stars`; the file stays at 0 (another program reset it)."""
    from photocull.store.identity import content_hash

    window.store.record_rating(content_hash(photo), stars, "app")


def test_apply_on_a_mismatched_photo_writes_model_stars_to_file_and_app(app, tmp_path,
                                                                       app_data, monkeypatch):
    photos = seed(tmp_path, app_data, n=1)
    say_yes(monkeypatch)
    shown = answer_warnings(monkeypatch, (True, False))
    window = opened(tmp_path, n=1)
    app_rated(window, photos[0], 2)
    window.apply_model_stars()
    text = ("DSC_001: your rating in the app is 2 but the file says 0. "
            "Write the model's 4 stars?")
    assert shown == [(text, 0)]
    assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 4
    assert window.store.app_rating(window.frame_hashes["DSC_001"]) == 4
    assert window.model.rating(0) == 4 and window.model.suggestion(0) == 0  # opaque
    assert corrections_count(window) == 0
    assert window.statusBar().currentMessage() == "Applied model stars to 1 photos"
    closed(window)


def test_skip_on_a_mismatched_photo_changes_nothing(app, tmp_path, app_data, monkeypatch):
    photos = seed(tmp_path, app_data, n=1)
    say_yes(monkeypatch)
    shown = answer_warnings(monkeypatch, (False, False))
    window = opened(tmp_path, n=1)
    app_rated(window, photos[0], 2)
    window.apply_model_stars()
    assert len(shown) == 1
    assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 0
    assert window.store.app_rating(window.frame_hashes["DSC_001"]) == 2
    assert window.model.rating(0) == 0
    assert corrections_count(window) == 0
    assert window.statusBar().currentMessage() == "Applied model stars to 0 photos"
    closed(window)


def test_use_for_all_remaining_answers_the_rest_with_one_dialog(app, tmp_path, app_data,
                                                               monkeypatch):
    photos = seed(tmp_path, app_data, n=3)
    say_yes(monkeypatch)
    shown = answer_warnings(monkeypatch, (True, True))
    window = opened(tmp_path, n=3)
    for photo, stars in zip(photos, (1, 2, 3)):
        app_rated(window, photo, stars)
    window.apply_model_stars()
    assert [remaining for _text, remaining in shown] == [2]
    assert [read_rating(Frame(p.stem, jpeg=p)).rating for p in photos] == [4, 4, 4]
    assert [window.store.app_rating(window.frame_hashes[p.stem]) for p in photos] == [4, 4, 4]
    assert window.statusBar().currentMessage() == "Applied model stars to 3 photos"
    closed(window)

    for p in photos:  # Skip for all remaining: the first is skipped, so are the others
        write_rating(Frame(p.stem, jpeg=p), 0)
    shown = answer_warnings(monkeypatch, (False, True))
    window = opened(tmp_path, n=3)
    window.apply_model_stars()
    assert len(shown) == 1
    assert [read_rating(Frame(p.stem, jpeg=p)).rating for p in photos] == [0, 0, 0]
    assert [window.store.app_rating(window.frame_hashes[p.stem]) for p in photos] == [4, 4, 4]
    closed(window)


def test_clean_photos_are_written_before_any_warning(app, tmp_path, app_data, monkeypatch):
    from photocull.ui import main_window as mw

    photos = seed(tmp_path, app_data, n=2)
    asked, at_warning = [], []

    def question(_parent, _title, text, *args, **kwargs):
        asked.append(text)
        return QtWidgets.QMessageBox.StandardButton.Yes

    def ask(_parent, text, remaining):
        at_warning.append(read_rating(Frame("DSC_002", jpeg=photos[1])).rating)
        return (False, False)

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)
    monkeypatch.setattr(mw, "ask_mismatch", ask, raising=False)
    window = opened(tmp_path, n=2)
    app_rated(window, photos[0], 2)  # DSC_001 mismatched, DSC_002 clean
    window.apply_model_stars()
    assert asked == ["Write the model's stars to 1 unrated photos?"]
    assert at_warning == [4]  # the clean photo already had its stars when the warning came
    assert window.statusBar().currentMessage() == "Applied model stars to 1 photos"
    closed(window)


def test_only_mismatched_photos_go_straight_to_the_warnings(app, tmp_path, app_data,
                                                            monkeypatch):
    photos = seed(tmp_path, app_data, n=1)
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a) or QtWidgets.QMessageBox.StandardButton.Yes)
    shown = answer_warnings(monkeypatch, (True, False))
    window = opened(tmp_path, n=1)
    app_rated(window, photos[0], 3)
    window.apply_model_stars()
    assert asked == [] and len(shown) == 1
    assert read_rating(Frame("DSC_001", jpeg=photos[0])).rating == 4
    closed(window)


def test_mismatch_warning_has_apply_skip_and_the_use_for_all_tick(app):
    from photocull.ui import main_window as mw

    box, check = mw.mismatch_box(None, "DSC_001: ...", remaining=3)
    assert [b.text() for b in box.buttons()] == ["Apply", "Skip"] or \
        sorted(b.text() for b in box.buttons()) == ["Apply", "Skip"]
    assert check.text() == "Use this decision for all remaining (3)"
    assert box.defaultButton().text() == "Apply"  # Lucas, 2026-12-08: Apply is the default
    assert box.escapeButton().text() == "Skip"  # closing the dialog is Skip
    box2, check2 = mw.mismatch_box(None, "DSC_001: ...", remaining=0)
    assert check2 is None and box2.checkBox() is None  # nothing left: no tick
