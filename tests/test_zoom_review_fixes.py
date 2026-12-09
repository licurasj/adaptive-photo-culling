"""Fixes after a review of the required zoom: returning to an earlier setting shows that setting's
answer again; the "already rated" skip uses the cache's identity; a crop that cannot be made
takes the "detail call failed" path; a crop box never leaves the frame. Stubbed responses only,
no model calls."""
import io

import pytest
from PIL import Image

from conftest import make_jpeg
from photocull.imaging.prepare import _pixel_span, prepare_crop
from photocull.pipeline import assess
from photocull.pipeline.assess import assess_frames, widen_region
from photocull.pipeline.prompt import region_fractions
from photocull.store.db import Store
from photocull.store.importer import import_folder
from test_require_detail import AREA, BIG, PHOTO, FakeGemini, FakeOllama, script

SAME = ("source_hash", "cache_key", "run_id", "backend", "model", "status", "score", "stars",
        "reason", "uncertain", "image_kind", "instruction_text", "detail_request", "error")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


@pytest.fixture
def frames(store, tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    for i, color in enumerate([(200, 30, 30), (30, 200, 30)]):
        make_jpeg(folder / f"P{i}.JPG", size=PHOTO, color=color)
    return import_folder(store, folder).frames


def rows(store, frame):
    return store.execute("SELECT * FROM assessments WHERE source_hash=? ORDER BY id",
                         (frame.source_hash,))


def shown(store, frame):
    """What the window shows and "Apply model stars" uses (main_window: newest by id)."""
    return store.latest_assessment([frame.source_hash]), store.latest_ok_assessment(
        [frame.source_hash])


# ---- 1. returning to an earlier setting ----

def other_model(answers):
    backend = FakeGemini(answers)
    backend.model = "gemini-other"
    return backend


@pytest.mark.parametrize("second", ["zoom", "model"])
def test_1_earlier_setting_is_current_again_after_cache_hit(store, frames, second):
    item = frames[:1]
    first = assess_frames(store, item, FakeGemini(script((41, None))), require_detail="off")
    assert first.done == 1
    original = dict(rows(store, item[0])[-1])
    if second == "zoom":
        assess_frames(store, item, FakeGemini(script((50, AREA), (96, None))), require_detail="on")
    else:
        assess_frames(store, item, other_model(script((96, None))), require_detail="off")
    assert shown(store, item[0])[0]["score"] == 96
    count = len(rows(store, item[0]))

    backend = FakeGemini(script((99, None)))
    summary = assess_frames(store, item, backend, require_detail="off")
    assert summary.cached == 1 and summary.calls == 0 and backend.sent == []
    latest, ok = shown(store, item[0])
    assert {k: latest[k] for k in SAME} == {k: original[k] for k in SAME}
    assert latest["score"] == 41 and ok["stars"] == original["stars"]
    assert len(rows(store, item[0])) == count + 1  # one copy made current
    assert latest["calls"] == 0  # served from the cache: no call counted again

    for _ in range(3):  # repeated re-runs: no further rows
        assess_frames(store, item, FakeGemini(script((99, None))), require_detail="off")
    assert len(rows(store, item[0])) == count + 1


def test_1_cache_hit_that_is_already_current_adds_no_row(store, frames):
    assess_frames(store, frames, FakeGemini(script((41, None))), require_detail="off")
    before = [len(rows(store, f)) for f in frames]
    summary = assess_frames(store, frames, FakeGemini(script((99, None))), require_detail="off")
    assert summary.cached == 2 and [len(rows(store, f)) for f in frames] == before


def test_1_refused_answer_is_current_again(store, frames):
    item = frames[:1]
    assess_frames(store, item, FakeGemini(script((30, None, "not_photograph"))),
                  require_detail="off")
    assess_frames(store, item, FakeGemini(script((50, AREA), (96, None))), require_detail="on")
    assert shown(store, item[0])[1]["stars"] == 5
    assess_frames(store, item, FakeGemini(script((99, None))), require_detail="off")
    latest, ok = shown(store, item[0])
    assert latest["status"] == "refused" and ok is None  # no stars suggested, as at first


# ---- 2. the "already rated" skip ----

def test_2_rated_photo_with_answer_under_other_cache_key_is_assessed(store, frames, monkeypatch):
    """An Ollama zoom-on answer made before the lower-only rule (65 then 96) does not count as
    this run's answer for a rated photo: it is assessed again, and the hand rating stays."""
    item = frames[:1]
    with monkeypatch.context() as m:
        m.setattr(assess, "lower_only", lambda backend, zoom: False)  # before the rule
        assess_frames(store, item, FakeOllama(script((65, AREA), (96, None))), require_detail="on")
    assert shown(store, item[0])[0]["score"] == 96
    store.record_rating(item[0].source_hash, 3, "app")
    item[0].rating = 3
    backend = FakeOllama(script((65, AREA), (96, None)))
    summary = assess_frames(store, item, backend, require_detail="on")
    assert summary.kept_rated == 0 and summary.done == 1 and summary.calls == 2
    assert shown(store, item[0])[0]["score"] == 65  # the rule: 96 is not 20 lower, first kept
    assert store.rating(item[0].source_hash)["rating"] == 3

    again = assess_frames(store, item, FakeOllama(script((10, None))), require_detail="on")
    assert again.kept_rated == 1 and again.calls == 0  # now an answer under this run's settings


def test_2_rated_photo_skip_makes_its_answer_current(store, frames):
    item = frames[:1]
    assess_frames(store, item, FakeGemini(script((41, None))), require_detail="off")
    assess_frames(store, item, FakeGemini(script((50, AREA), (96, None))), require_detail="on")
    item[0].rating = 3
    summary = assess_frames(store, item, FakeGemini(script((99, None))), require_detail="off")
    assert summary.kept_rated == 1 and summary.calls == 0
    assert shown(store, item[0])[0]["score"] == 41


# ---- 3. a crop that cannot be made ----

def vanish_after_first(frame, answers):
    def wrapped(body, n):
        if n == 1:
            frame.frame.jpeg.rename(frame.frame.jpeg.with_suffix(".gone"))
        return answers(body, n)
    return wrapped


@pytest.mark.parametrize("zoom", ["on", "off"])
def test_3_missing_source_after_first_look_takes_detail_failed_path(store, frames, zoom):
    detail = BIG if zoom == "on" else {"region": [400, 400, 500, 500], "why": "check the eye"}
    answers = script((62, detail), (90, None))
    backend = FakeGemini(vanish_after_first(frames[0], answers))
    summary = assess_frames(store, frames, backend, require_detail=zoom)
    assert summary.done == 2 and summary.failed == 0  # the run went on to the next photo
    first = summary.results[0]
    assert first["calls"] == 1 and first["score"] == 62  # first answer kept, no detail call
    assert "detail call failed (crop not made: FileNotFoundError)" in first["error"]
    if zoom == "on":
        assert summary.zoom_failed == 1 and first["zoom"]["status"] == "failed"
        assert first["error"].startswith("zoom failed: ")
    assert summary.results[1]["calls"] == (2 if zoom == "on" else 1)


def test_3_missing_source_in_widen_step_also_takes_detail_failed_path(store, frames):
    small = {"region": [450, 450, 500, 500], "why": "check the eye"}  # widened: needs the size
    backend = FakeGemini(vanish_after_first(frames[0], script((62, small), (90, None))))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.zoom_failed == 1 and summary.results[0]["score"] == 62


# ---- 4. crop boxes stay inside the frame ----

EDGES = {"right": [999, 100, 1000, 600], "left": [0, 100, 1, 600],
         "bottom": [100, 999, 600, 1000], "top": [100, 0, 600, 1]}


@pytest.mark.parametrize("size", [(480, 2400), (2400, 480), (7, 5)])
@pytest.mark.parametrize("edge", EDGES)
def test_4_edge_area_gives_a_crop_inside_the_frame(tmp_path, size, edge):
    path = make_jpeg(tmp_path / "p.jpg", size=size, color=(250, 250, 250), exif=False)
    frame = type("F", (), {"jpeg": path, "raw": None})()
    crop = prepare_crop(frame, region_fractions(EDGES[edge]))
    pixels = Image.open(io.BytesIO(crop.jpeg)).convert("L")
    assert pixels.getextrema()[0] > 200  # no black padding from outside the frame
    width, height = size
    left, top, right, bottom = region_fractions(EDGES[edge])
    for low, high, n in ((left, right, width), (top, bottom, height)):
        start, end = _pixel_span(low, high, n)
        assert 0 <= start < end <= n


def test_4_codex_case_right_edge_of_narrow_frame():
    assert _pixel_span(0.999, 1.0, 480) == (479, 480)
    assert _pixel_span(0.0, 0.001, 480) == (0, 1)


@pytest.mark.parametrize("edge", EDGES)
def test_4_widened_edge_area_stays_inside(edge):
    out = widen_region(EDGES[edge], (480, 2400))
    assert 0 <= out[0] < out[2] <= 1000 and 0 <= out[1] < out[3] <= 1000


# ---- optional: the lower-only rule keeps the first look ----

def test_kept_first_look_has_no_ignored_request_note(store, frames):
    backend = FakeOllama(script((65, AREA), (90, AREA)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.zoom_kept_first == 1 and summary.results[0]["score"] == 65
    assert summary.results[0]["error"] is None
