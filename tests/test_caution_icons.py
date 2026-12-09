"""Caution triangles (Lucas, 2026-12-09): before "Not a photograph" and before each warning in
the viewer, all in sentence case; next to the name of a refused photo in the grid only."""
import pytest

from conftest import make_jpeg
from photocull.store.db import Store
from photocull.store.identity import content_hash
from photocull.ui import main_window as mw
from photocull.ui import theme
from photocull.ui.main_window import MainWindow, caution, model_view_text
from test_ui_smoke import QtWidgets, app, wait_until  # noqa: F401 (app is a fixture)

SCREEN = "Does not look like a camera photograph"
INSTRUCTION = "Text that looks like an instruction was found (ignored)"


def _view(**fields):
    answer = {"model": "m", "status": "ok", "score": 72, "stars": 4, "reason": "Sharp",
              "uncertain": 0, "image_kind": "photograph", "instruction_text": 0}
    return model_view_text(answer | fields)


# ---- viewer text, one test per state ----

def test_caution_is_the_svg_triangle_inline():
    assert theme.WARNING.endswith("warning.svg") and theme.WARNING_DIM.endswith("warning-dim.svg")
    assert f'<img src="{theme.WARNING}"' in caution()
    assert f'<img src="{theme.WARNING_DIM}"' in caution(dim=True)


def test_viewer_refused_has_caution_before_not_a_photograph():
    text = _view(status="refused", stars=None, image_kind="not_photograph", reason="A menu")
    assert text == f"Model (m): {caution()}Not a photograph<br>A menu"


def test_viewer_ok_photograph_has_no_caution():
    text = _view()
    assert "<img" not in text
    assert text == "Model (m): ★★★★ · 72/100<br>Sharp"


def test_viewer_unsure_has_caution_on_the_star_line_in_sentence_case():
    text = _view(image_kind="unsure")
    assert text == f"Model (m): ★★★★ · 72/100 · {caution()}{SCREEN}<br>Sharp"


def test_viewer_instruction_text_has_caution_on_the_star_line_in_sentence_case():
    text = _view(instruction_text=1)
    assert text == f"Model (m): ★★★★ · 72/100 · {caution()}{INSTRUCTION}<br>Sharp"


def test_viewer_both_warnings_each_have_a_caution_on_the_star_line():
    text = _view(image_kind="unsure", instruction_text=1)
    assert text == (f"Model (m): ★★★★ · 72/100 · {caution()}{SCREEN}"
                    f" · {caution()}{INSTRUCTION}<br>Sharp")
    assert text.count("<img") == 2


def test_viewer_dimmed_after_rating_uses_the_dim_triangle():
    text = model_view_text({"model": "m", "status": "refused", "reason": "A menu"}, dim=True)
    assert caution(dim=True) in text and f'src="{theme.WARNING}"' not in text


# ---- grid tiles, in the real window ----

def _answer(store, photo, **fields):
    base = {"source_hash": content_hash(photo), "cache_key": "k", "run_id": "r",
            "backend": "ollama", "model": "gemma4:26b", "prompt_sha": "p", "preview_key": "v",
            "preview_source": "jpeg", "calls": 1, "log_path": "x.jsonl", "reason": "Sharp",
            "uncertain": 0}
    store.record_assessment(**(base | fields))


@pytest.fixture
def window(app, tmp_path, app_data):  # noqa: F811
    photos = [make_jpeg(tmp_path / f"DSC_00{i}.JPG", color=(20 * i, 90, 90)) for i in range(1, 6)]
    store = Store(app_data)
    _answer(store, photos[0], status="refused", score=12, image_kind="not_photograph",
            instruction_text=0)
    _answer(store, photos[1], status="ok", score=72, stars=4, image_kind="photograph",
            instruction_text=0)
    _answer(store, photos[2], status="ok", score=72, stars=4, image_kind="unsure",
            instruction_text=0)
    _answer(store, photos[3], status="ok", score=72, stars=4, image_kind="photograph",
            instruction_text=1)
    store.close()  # photos[4] has no answer
    w = MainWindow()
    w.show()
    w.open_folder(tmp_path)
    wait_until(lambda: len(w.answers) == 4 and len(w.model.ratings) == 5)
    yield w
    w.close()
    w.model.pool.waitForDone()
    w.store.close()


def _painted_icons(window, monkeypatch):
    """Paint every tile; returns the stems whose tile drew the caution triangle."""
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QStyleOptionViewItem

    drawn, current = [], []

    class Recorder:
        def paint(self, _painter, _rect):
            drawn.append(current[0])

    monkeypatch.setattr(mw, "_caution_icon", Recorder)
    delegate = window.grid.itemDelegate()
    image = QImage(mw.TILE_SIZE, QImage.Format.Format_ARGB32)
    for row, frame in enumerate(window.model.frames):
        current[:] = [frame.stem]
        option = QStyleOptionViewItem()
        option.rect = image.rect()
        painter = QPainter(image)
        delegate.paint(painter, option, window.model.index(row))
        painter.end()
    return drawn


def test_grid_refused_tile_has_the_caution_icon_others_do_not(window, monkeypatch):
    assert _painted_icons(window, monkeypatch) == ["DSC_001"]


def test_grid_tile_draws_the_real_svg_icon(window):
    icon = mw._caution_icon()
    assert not icon.isNull() and not icon.pixmap(14, 13).isNull()
    window.grid.viewport().repaint()  # paints DSC_001 with the real icon without error


def test_grid_refused_set_follows_the_answers(window):
    assert window.model.refused == {"DSC_001"}
    assert [window.model.is_refused(r) for r in range(5)] == [True, False, False, False, False]


def test_grid_refused_set_follows_answers_a_run_adds(window, tmp_path, app_data):
    store = Store(app_data)
    _answer(store, tmp_path / "DSC_005.JPG", status="refused", score=3,
            image_kind="not_photograph", instruction_text=0)
    _answer(store, tmp_path / "DSC_001.JPG", status="ok", score=60, stars=4,
            image_kind="photograph", instruction_text=0)
    store.close()
    window.refresh_answers(["DSC_001", "DSC_005"])
    assert window.model.refused == {"DSC_005"}


def test_refusal_after_an_ok_answer_drops_the_old_stars(window, tmp_path, app_data):
    """A refusal arriving during a run for a frame that had an older OK answer: the old stars
    are no longer a suggestion (Apply must not write them) and the tile shows refused."""
    assert window.model.suggestions["DSC_002"] == 4
    store = Store(app_data)
    _answer(store, tmp_path / "DSC_002.JPG", status="refused", score=5,
            image_kind="not_photograph", instruction_text=0)
    store.close()
    window.refresh_answers(["DSC_002"])
    assert "DSC_002" not in window.model.suggestions
    assert "DSC_002" not in window.ok_answers
    assert window.answers["DSC_002"]["status"] == "refused"
    assert window.model.refused == {"DSC_001", "DSC_002"}
    assert window.model.suggestion(window.model.row_of("DSC_002")) == 0


def test_older_answers_job_does_not_bring_back_stale_stars(window, tmp_path, app_data):
    """An answers job read before the refusal finishes after it: its older OK answer for an
    already looked-up frame is not merged back."""
    stale = dict(window.ok_answers["DSC_002"])
    store = Store(app_data)
    _answer(store, tmp_path / "DSC_002.JPG", status="refused", score=5,
            image_kind="not_photograph", instruction_text=0)
    store.close()
    window.refresh_answers(["DSC_002"])
    window._on_answers(window._answers_generation, {}, {"DSC_002": stale}, {}, {})
    assert "DSC_002" not in window.ok_answers
    assert "DSC_002" not in window.model.suggestions
    assert "DSC_002" in window.model.refused
