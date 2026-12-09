"""Required zoom (--require-detail auto|on|off): with the effective value on, the first look must
name one area, the detail pass sends it, and the answer after it is final; off, everything is as
without the zoom. Stubbed responses only, no model calls. Expected texts and hashes come from the
prompt module, never from literals, so these tests hold whatever the rest of the prompt says."""
import base64
import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from conftest import make_jpeg
from photocull.pipeline import __main__ as cli
from photocull.pipeline import prompt
from photocull.pipeline.assess import (
    DETAIL_MAX_SIDE,
    REQUIRE_DETAIL_CHOICES,
    ZOOM_MIN_LONG_SIDE,
    RateLimited,
    assess_frames,
    cache_key,
    shrink_region,
    widen_region,
    zoom_effective,
)
from photocull.pipeline.backends import Gemini, Ollama, Reply
from photocull.pipeline.prompt import (
    DETAIL_TEXT,
    PROMPT_SHA,
    PROMPT_SHA_ZOOM,
    SYSTEM_TEXT,
    SYSTEM_TEXT_ZOOM,
    ZOOM_MISSING_ERROR,
    ZOOM_TEXT,
    retry_text,
    user_text,
    with_zoom_text,
)
from photocull.store.db import Store
from photocull.store.importer import import_folder

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("eval_score", ROOT / "tools" / "eval" / "score.py")
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)


class FakeOllama(Ollama):
    """Ollama request format (zoom_default off, as Ollama), scripted answers."""

    def __init__(self, answers):
        super().__init__("gemma4:26b")
        self.answers, self.sent = answers, []

    def send(self, body, timeout=300):
        self.sent.append(json.loads(json.dumps(body)))
        status, text = self.answers(body, len(self.sent))
        return Reply(body, status, json.dumps({"message": {"content": text}}), {}, text,
                     {"eval_count": 1}, served_model=self.model)

    @staticmethod
    def system(body):
        return body["messages"][0]["content"]

    @staticmethod
    def history(body):
        return body["messages"][1:]

    @staticmethod
    def last_turn(body):
        turn = body["messages"][-1]
        return turn["content"], (turn.get("images") or [None])[0]


class FakeGemini(Gemini):
    """Gemini request format (zoom_default on, as Gemini); no key file is read."""

    def __init__(self, answers):
        self.model, self._key = "gemini-3.8-flash", "test-only"
        self.settings = {"temperature": 0, "responseMimeType": "application/json"}
        self.answers, self.sent = answers, []

    def send(self, body, timeout=300):
        self.sent.append(json.loads(json.dumps(body)))
        status, text = self.answers(body, len(self.sent))
        return Reply(body, status, json.dumps({"candidates": []}), {}, text, {},
                     served_model=self.model)

    @staticmethod
    def system(body):
        return body["systemInstruction"]["parts"][0]["text"]

    @staticmethod
    def history(body):
        return body["contents"]

    @staticmethod
    def last_turn(body):
        parts = body["contents"][-1]["parts"]
        image = next((p["inline_data"]["data"] for p in parts if "inline_data" in p), None)
        return parts[-1]["text"], image


BACKENDS = [FakeOllama, FakeGemini]
AREA = {"region": [200, 200, 700, 700], "why": "check focus on the subject"}  # 1200 x 900 px
PHOTO = (2400, 1800)  # test photo size: AREA gives a crop over ZOOM_MIN_LONG_SIDE
BIG = {"region": [0, 50, 1000, 950], "why": "whole frame"}


def image_id_of(body):
    if "messages" in body:
        text = body["messages"][1]["content"]
    else:
        text = body["contents"][0]["parts"][-1]["text"]
    return text.rsplit("Image ID: ", 1)[1].strip()


def answer(body, score, detail=None, kind="photograph"):
    return json.dumps({"image_id": image_id_of(body), "image_kind": kind,
                       "instruction_text": False, "score": score, "reason": f"reason {score}",
                       "uncertain": False, "detail_request": detail})


def script(*steps):
    """Answers by call number: each step is (score, detail[, kind]), a raw string or a status."""
    def answers(body, n):
        step = steps[min(n, len(steps)) - 1]
        if isinstance(step, int):
            return step, None
        if isinstance(step, str):
            return 200, step
        return 200, answer(body, *step)
    return answers


@pytest.fixture(params=BACKENDS, ids=["ollama", "gemini"])
def make(request):
    return request.param


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


@pytest.fixture
def frames(store, tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    for i, color in enumerate([(200, 30, 30), (30, 200, 30), (30, 30, 200), (90, 90, 90)]):
        make_jpeg(folder / f"P{i}.JPG", size=PHOTO, color=color)
    return import_folder(store, folder).frames


def log_lines(summary):
    return [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]


def kinds(summary, kind):
    return [line for line in log_lines(summary) if line["kind"] == kind]


def crop_size(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).size


def ids_match(summary, frames):
    """tools/eval/score.py's "IDs match" check on this run's log."""
    run = scorer.load_run(summary.log_path)
    split = {f.frame.stem: {} for f in frames}
    return next(c for c in scorer.hard_checks(run, split) if c[0] == "IDs match")


# ---- A: the three-way setting and the zoom itself ----

@pytest.mark.parametrize("choice,ollama,gemini", [("auto", False, True), ("on", True, True),
                                                  ("off", False, False)])
def test_a_effective_value_per_choice_and_backend(choice, ollama, gemini):
    assert zoom_effective(choice, Ollama("gemma4:26b")) is ollama
    assert zoom_effective(choice, FakeGemini(None)) is gemini


def test_a_unknown_choice_or_backend():
    with pytest.raises(ValueError):
        zoom_effective("yes", Ollama("m"))
    assert zoom_effective("auto", object()) is False  # a backend without zoom_default: off
    assert REQUIRE_DETAIL_CHOICES == ("auto", "on", "off")


@pytest.mark.parametrize("make_,choice,zoomed", [
    (FakeOllama, None, False), (FakeOllama, "auto", False), (FakeOllama, "on", True),
    (FakeOllama, "off", False), (FakeGemini, None, True), (FakeGemini, "auto", True),
    (FakeGemini, "on", True), (FakeGemini, "off", False)])
def test_a_runs_follow_the_effective_value(store, frames, make_, choice, zoomed):
    backend = make_(script((70, AREA), (30, None)))
    kwargs = {} if choice is None else {"require_detail": choice}  # None: the default, auto
    summary = assess_frames(store, frames[:1], backend, **kwargs)
    assert (ZOOM_TEXT in backend.system(backend.sent[0])) is zoomed
    assert ("zoom" in kinds(summary, "result")[0]) is zoomed
    assert summary.zoom_on is zoomed and summary.zoom_done == int(zoomed)


def test_a_on_valid_area_gets_crop_and_final_score(store, frames, make):
    backend = make(script((70, AREA), (25, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 2
    text, image = backend.last_turn(backend.sent[1])
    assert text == DETAIL_TEXT and crop_size(image) == (1024, 768)  # 1200 x 900, scaled
    row = store.latest_assessment([frames[0].source_hash])
    assert (row["score"], row["stars"], row["calls"], row["error"]) == (25, 2, 2, None)


def test_a_on_no_area_then_area_on_retry(store, frames, make):
    backend = make(script((70, None), (60, AREA), (20, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 3 and summary.zoom_done == 1
    assert backend.last_turn(backend.sent[1])[0] == retry_text([ZOOM_MISSING_ERROR])
    zoom = kinds(summary, "result")[0]["zoom"]
    assert (zoom["status"], zoom["first_score"], zoom["final_score"]) == ("done", 60, 20)


def test_a_area_with_placeholder_why_is_still_sent(store, frames, make):
    backend = make(script((70, {"region": [100, 100, 300, 300], "why": "n/a"}), (40, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 2 and summary.zoom_done == 1


@pytest.mark.parametrize("asked,sent", [
    ([250, 250, 500, 500], [250, 250, 500, 500]),
    ([0, 0, 1000, 1000], [100, 100, 900, 900]),
    ([0, 50, 1000, 950], [100, 100, 900, 900]),
    ([0, 0, 900, 300], [50, 0, 850, 300]),
    ([0, 0, 801, 801], [0, 0, 800, 800]),
    ([0, 0, 800, 800], [0, 0, 800, 800]),
])
def test_a_shrink_region(asked, sent):
    out = shrink_region(asked)
    assert out == sent
    assert all(0 <= v <= 1000 for v in out)
    assert max(out[2] - out[0], out[3] - out[1]) <= DETAIL_MAX_SIDE * 1000


def test_a_oversized_area_is_shrunk_and_both_logged(store, frames, make):
    backend = make(script((70, BIG), (40, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 2 and summary.zoom_shrunk == 1
    assert crop_size(backend.last_turn(backend.sent[1])[1]) == (1024, 768)  # 0.8, scaled
    zoom = kinds(summary, "result")[0]["zoom"]
    assert zoom["asked_region"] == BIG["region"] and zoom["sent_region"] == [100, 100, 900, 900]
    assert zoom["shrunk"] is True
    stored = json.loads(store.latest_assessment([frames[0].source_hash])["detail_request"])
    assert stored["asked_region"] == BIG["region"] and stored["shrunk"] is True


def test_a_first_look_logged_beside_final(store, frames, make):
    backend = make(script((72, AREA), (18, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    zoom = kinds(summary, "result")[0]["zoom"]
    expected = {"status": "done", "kept_answer": "zoom", "first_score": 72, "first_stars": 4,
                "first_reason": "reason 72", "first_uncertain": False,
                "asked_region": AREA["region"], "sent_region": AREA["region"],
                "shrunk": False, "widened": False, "final_score": 18, "final_reason": "reason 18"}
    if make is FakeOllama:  # the lower-only rule's fields (72 -> 18 is lower by 20+: zoom kept)
        expected |= {"lower_only": 20, "second_score": 18, "second_reason": "reason 18"}
    assert zoom == expected


def test_a_detail_answer_invalid_twice_keeps_first_look_marked_failed(store, frames, make):
    backend = make(script((70, AREA), "nope", "nope"))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 3 and summary.zoom_failed == 1 and summary.done == 1
    row = store.latest_assessment([frames[0].source_hash])
    assert row["score"] == 70 and row["error"].startswith("zoom failed: detail call failed")
    assert kinds(summary, "result")[0]["zoom"]["kept_answer"] == "first look"


def test_a_detail_call_rate_limited_stops_run(store, frames, make):
    backend = make(script((70, AREA), 429))
    with pytest.raises(RateLimited):
        assess_frames(store, frames[:1], backend, require_detail="on")


def test_a_summary_counts_done_missing_failed_shrunk(store, frames, make):
    plans = {0: [(70, AREA), (30, None)],  # done
             1: [(70, None), (65, None)],  # missing
             2: [(70, BIG), "x", "x"],  # shrunk, then failed
             3: [(50, BIG), (45, None)]}  # shrunk, done
    order = iter(plans.values())
    state = {}

    def answers(body, n):
        iid = image_id_of(body)
        if iid not in state:
            state[iid] = [next(order), 0]
        steps, i = state[iid]
        state[iid][1] += 1
        return script(*steps)(body, i + 1)

    summary = assess_frames(store, frames, make(answers), require_detail="on")
    assert (summary.zoom_done, summary.zoom_missing, summary.zoom_failed,
            summary.zoom_shrunk) == (2, 1, 1, 2)


@pytest.mark.parametrize("argv,expected", [([], "auto"), (["--require-detail", "on"], "on"),
                                           (["--require-detail", "off"], "off"),
                                           (["--require-detail", "auto"], "auto")])
def test_a_cli_passes_choice(tmp_path, monkeypatch, argv, expected):
    seen = {}

    def fake_assess(store, frames, backend, **kwargs):
        seen.update(kwargs)
        return type("S", (), {"run_id": "r", "done": 0, "cached": 0, "failed": 0, "refused": 0,
                              "kept_rated": 0, "calls": 0, "log_path": "x", "zoom_on": False})()

    monkeypatch.setattr(cli, "assess_frames", fake_assess)
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "P0.JPG")
    assert cli.main([str(folder), "--data", str(tmp_path / "d")] + argv) == 0
    assert seen["require_detail"] == expected


def test_a_cli_rejects_other_values(tmp_path):
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path), "--require-detail", "yes"])


def test_a_cli_prints_first_look_and_zoom_counts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda model: FakeOllama(script((70, AREA), (20, None))))
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "P0.JPG", size=(1200, 800))
    args = [str(folder), "--data", str(tmp_path / "d"), "--memory", "off", "--no-preset"]
    assert cli.main(args + ["--require-detail", "on"]) == 0
    out = capsys.readouterr().out
    assert "P0: 20 = 2 stars (2 calls) [first 70, zoom done] reason 20" in out
    assert ("\nzoom done 1, no area named 0, detail call failed 0, areas shrunk 0, areas widened 1, "
            "first looks kept 0\n") in out  # Ollama: the lower-only rule's count
    monkeypatch.setattr(cli, "Ollama", lambda model: FakeOllama(script((70, None))))
    assert cli.main(args + ["--data", str(tmp_path / "d2")]) == 0  # auto on Ollama: off
    out = capsys.readouterr().out
    assert "P0: 70 = 4 stars (1 calls) reason 70\n" in out
    assert "[first" not in out and "zoom" not in out


def app_patterns():
    """The app window's patterns for the command line's printed lines, from the window itself:
    the ok, failed, refused and other photo patterns (tried in that order, as the window's
    _out_line does) and the summary pattern."""
    run_panel = pytest.importorskip("photocull.ui.run_panel")
    return ((run_panel._PHOTO_OK, run_panel._PHOTO_FAILED, run_panel._PHOTO_REFUSED,
             run_panel._PHOTO_OTHER), run_panel._SUMMARY)


def app_reads(line):
    """Which pattern the app window would read the line with (its order), with the stem."""
    photo, summary = app_patterns()
    if summary.match(line):
        return "summary", None
    for pattern in photo:
        if m := pattern.match(line):
            return pattern.pattern, m["stem"]
    return None, None


def test_a_printed_lines_read_by_the_app_as_with_zoom_off(tmp_path, monkeypatch, capsys):
    (photo_ok, _failed, photo_refused, _other), app_summary = app_patterns()
    plans = iter([[(70, AREA), (20, None)],  # ok, zoom done
                  [(10, None, "not_photograph")],  # refused
                  ["x", "x"],  # failed
                  [(70, None), (66, None)],  # zoom missing
                  [(55, AREA), "x", "x"]])  # zoom failed: first look kept
    state = {}

    def answers(body, n):
        iid = image_id_of(body)
        if iid not in state:
            state[iid] = [next(plans), 0]
        state[iid][1] += 1
        return script(*state[iid][0])(body, state[iid][1])

    monkeypatch.setattr(cli, "Ollama", lambda model: FakeOllama(answers))
    seen = []
    original = cli.result_line

    def recording(stem, result):
        seen.append((stem, result))
        return original(stem, result)

    monkeypatch.setattr(cli, "result_line", recording)
    folder = tmp_path / "shoot"
    folder.mkdir()
    for i in range(5):
        make_jpeg(folder / f"P{i}.JPG", size=PHOTO, color=(40 * i, 90, 90))
    args = [str(folder), "--data", str(tmp_path / "d"), "--memory", "off", "--no-preset",
            "--require-detail", "on"]
    assert cli.main(args) == 1  # one photo failed
    lines = capsys.readouterr().out.splitlines()
    statuses = sorted((r.get("zoom") or {}).get("status", r["status"]) for _, r in seen)
    assert statuses == ["done", "failed", "failed", "missing", "refused"]  # FAILED photo too
    photo_lines = [original(stem, result) for stem, result in seen]
    assert photo_lines == lines[1:6]  # after the import line, in order
    for (stem, result), line in zip(seen, photo_lines, strict=True):
        off_line = original(stem, {k: v for k, v in result.items() if k != "zoom"})
        assert app_reads(line) == app_reads(off_line) == (app_reads(line)[0], stem)
        if result["status"] == "ok":
            assert photo_ok.match(line) and "[first " in line
        else:
            assert line == off_line  # refused and failed lines exactly as without the zoom
        if result["status"] == "refused":
            assert app_reads(line)[0] == photo_refused.pattern
    summary, zoom_line = lines[6], lines[7]
    assert app_reads(summary) == ("summary", None)
    assert app_summary.match(summary)["done"] == "4" and "zoom" not in summary
    assert app_summary.match(summary)["refused"] == "1"
    assert zoom_line == ("zoom done 1, no area named 1, detail call failed 1, areas shrunk 0, "
                         "areas widened 0, first looks kept 0")  # Ollama: lower-only count
    assert app_reads(zoom_line) == (None, None) and len(lines) == 8
    # A reason with a line break and runs of spaces: the zoom-on line stays one line, read
    # like the zoom-off line, with the note after "(N calls)" and the reason collapsed.
    stem, done = next((stem, r) for stem, r in seen if r.get("zoom", {}).get("status") == "done")
    messy = {**done, "reason": "sharp  eye\nsoft   wing\r\n\tbehind"}
    line = original(stem, messy)
    off_line = original(stem, {k: v for k, v in messy.items() if k != "zoom"})
    assert "\n" not in line and "\r" not in line and "  " not in line
    assert line.endswith(f"calls) [first {done['zoom']['first_score']}, zoom done] "
                         "sharp eye soft wing behind")
    assert app_reads(line) == app_reads(off_line) == (photo_ok.pattern, stem)
    assert photo_ok.match(line)["score"] == str(done["score"])


# ---- A, floor: an area whose crop would be under ZOOM_MIN_LONG_SIDE px is widened ----

def frame_of(store, tmp_path, size):
    folder = tmp_path / f"shoot{size[0]}x{size[1]}"
    folder.mkdir()
    make_jpeg(folder / "P0.JPG", size=size, color=(120, 60, 30))
    return import_folder(store, folder).frames


def px(region, size):
    """A 0-1000 box in pixels (width, height) of a picture of size (width, height)."""
    return ((region[2] - region[0]) * size[0] / 1000, (region[3] - region[1]) * size[1] / 1000)


def check_widened(asked, sent, size):
    """Same centre and shape (to the 0-1000 rounding), long side at least the floor and less
    than one step of 1/1000 of the frame above it, inside the frame."""
    assert 0 <= sent[0] < sent[2] <= 1000 and 0 <= sent[1] < sent[3] <= 1000
    (aw, ah), (sw, sh) = px(asked, size), px(sent, size)
    long_side = max(sw, sh)
    assert ZOOM_MIN_LONG_SIDE <= long_side < ZOOM_MIN_LONG_SIDE + max(size) / 1000
    assert sw / sh == pytest.approx(aw / ah, rel=0.02)
    return (sent[0] + sent[2]) / 2 - (asked[0] + asked[2]) / 2, \
        (sent[1] + sent[3]) / 2 - (asked[1] + asked[3]) / 2


def test_a_floor_constant():
    assert ZOOM_MIN_LONG_SIDE == 1024


@pytest.mark.parametrize("asked,shape", [
    ([450, 450, 550, 550], "square"),  # 240 x 180 px on 2400 x 1800
    ([480, 400, 520, 600], "portrait"),  # 96 x 360 px
    ([300, 480, 700, 520], "landscape"),  # 960 x 72 px
])
def test_a_floor_widens_around_centre_keeping_shape(asked, shape):
    sent = widen_region(asked, PHOTO)
    dx, dy = check_widened(asked, sent, PHOTO)
    assert abs(dx) <= 1 and abs(dy) <= 1  # same centre, to the rounding
    sw, sh = px(sent, PHOTO)
    assert (sh > sw) == (shape == "portrait") and (sw > sh * 3) == (shape == "landscape")


@pytest.mark.parametrize("asked,expected_corner", [
    ([0, 0, 50, 40], (0, 0)),  # top left
    ([960, 950, 1000, 1000], (1000, 1000)),  # bottom right
])
def test_a_floor_near_a_corner_shifts_inward(asked, expected_corner):
    sent = widen_region(asked, PHOTO)
    check_widened(asked, sent, PHOTO)
    if expected_corner == (0, 0):
        assert sent[:2] == [0, 0]
    else:
        assert sent[2:] == [1000, 1000]


@pytest.mark.parametrize("asked,size", [
    ([250, 250, 500, 500], (4096, 3072)),  # exactly 1024 x 768 px
    ([0, 0, 250, 500], (4096, 2048)),  # exactly 1024 x 1024 px
    ([200, 200, 700, 700], PHOTO),  # 1200 x 900 px: above
    ([100, 0, 954, 1000], (1200, 800)),  # 1024.8 x 800 px: just above
])
def test_a_floor_leaves_areas_at_or_above_it(asked, size):
    assert max(px(asked, size)) >= ZOOM_MIN_LONG_SIDE
    assert widen_region(asked, size) == asked


def test_a_floor_never_grows_past_the_upper_limit_on_a_small_photo():
    sent = widen_region([450, 450, 550, 550], (1200, 800))  # 1024 px would be 0.85 of the width
    assert sent == [100, 100, 900, 900]  # stops at DETAIL_MAX_SIDE, same centre and shape
    assert max(sent[2] - sent[0], sent[3] - sent[1]) <= DETAIL_MAX_SIDE * 1000
    wide = widen_region([450, 480, 550, 520], (1200, 800))  # 120 x 32 px: width hits the limit
    assert wide == [100, 340, 900, 660]  # 800 x 320 units: the shape kept, not just clipped


def test_a_floor_real_case_from_the_check():
    """The area asked in the paid check (0.88% of the frame) on the test photo size."""
    asked = [235, 435, 345, 515]
    sent = widen_region(asked, PHOTO)
    check_widened(asked, sent, PHOTO)
    assert sent == [76, 320, 503, 631]


def test_a_small_area_widened_in_a_run_and_logged(store, frames, make):
    small = {"region": [450, 450, 550, 550], "why": "eyes"}
    backend = make(script((70, small), (40, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 2 and summary.zoom_widened == 1 and summary.zoom_shrunk == 0
    sent = widen_region(small["region"], PHOTO)
    w, h = px(sent, PHOTO)
    crop = crop_size(backend.last_turn(backend.sent[1])[1])
    assert max(crop) == ZOOM_MIN_LONG_SIDE and crop[0] / crop[1] == pytest.approx(w / h, rel=0.01)
    zoom = kinds(summary, "result")[0]["zoom"]
    assert (zoom["asked_region"], zoom["sent_region"]) == (small["region"], sent)
    assert zoom["widened"] is True and zoom["shrunk"] is False
    stored = json.loads(store.latest_assessment([frames[0].source_hash])["detail_request"])
    assert stored["widened"] is True and stored["sent_region"] == sent


def test_a_area_exactly_at_the_floor_sent_unchanged_in_a_run(store, tmp_path, make):
    frames = frame_of(store, tmp_path, (2048, 1536))
    exact = {"region": [250, 250, 750, 750], "why": "subject"}  # 1024 x 768 px
    backend = make(script((70, exact), (40, None)))
    summary = assess_frames(store, frames, backend, require_detail="on")
    zoom = kinds(summary, "result")[0]["zoom"]
    assert zoom["sent_region"] == exact["region"] and zoom["widened"] is False
    assert summary.zoom_widened == 0
    assert crop_size(backend.last_turn(backend.sent[1])[1]) == (1024, 768)


def test_a_floor_not_applied_with_zoom_off(store, frames, make):
    """The model's own optional request with the zoom off: sent as asked, as on main."""
    small = {"region": [450, 450, 550, 550], "why": "eyes"}
    backend = make(script((70, small), (40, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="off")
    assert crop_size(backend.last_turn(backend.sent[1])[1]) == (240, 180)
    stored = json.loads(store.latest_assessment([frames[0].source_hash])["detail_request"])
    assert stored["region"] == small["region"] and "widened" not in stored
    assert "sent_region" not in stored and summary.zoom_widened == 0


def test_a_floor_is_in_the_zoom_cache_key_only(monkeypatch):
    from photocull.pipeline import assess
    backend = Ollama("gemma4:26b")
    before = cache_key("0" * 64, backend, zoom=True), cache_key("0" * 64, backend)
    monkeypatch.setattr(assess, "ZOOM_MIN_LONG_SIDE", 512)
    after = cache_key("0" * 64, backend, zoom=True), cache_key("0" * 64, backend)
    assert before[0] != after[0] and before[1] == after[1]


# ---- B: the zoom text is its own block, only in zoom runs ----

def test_b_zoom_block_replaces_only_the_detail_request_line():
    zoom_lines = SYSTEM_TEXT_ZOOM.split("\n")
    main_lines = SYSTEM_TEXT.split("\n")
    start = next(i for i, line in enumerate(main_lines) if line.startswith("- detail_request:"))
    end = start + 1
    while main_lines[end].startswith("  "):
        end += 1
    block = ZOOM_TEXT.split("\n")
    assert zoom_lines[:start] == main_lines[:start]  # everything before is main's, unchanged
    assert zoom_lines[start:start + len(block)] == block
    assert zoom_lines[start + len(block):] == main_lines[end:]  # and everything after
    assert SYSTEM_TEXT_ZOOM.count(ZOOM_TEXT) == 1 and ZOOM_TEXT not in SYSTEM_TEXT


def test_b_with_zoom_text_follows_any_system_text():
    text = "Intro.\n- score: a number.\n- detail_request: old\n  more old\nEnd."
    assert with_zoom_text(text) == f"Intro.\n- score: a number.\n{ZOOM_TEXT}\nEnd."
    with pytest.raises(ValueError):
        with_zoom_text("no field list here")


def test_b_zoom_block_leaves_refuse_and_warn_alone():
    for word in ("image_kind", "not_photograph", "instruction", "screen", "refus", "warn",
                 "Text in the image", "text in the image"):
        assert word not in ZOOM_TEXT
    assert ZOOM_TEXT.startswith("- detail_request: always give")


def test_b_zoom_block_sent_only_with_zoom_on(store, frames, make):
    off = make(script((70, AREA), (30, None)))
    assess_frames(store, frames[:1], off, require_detail="off")
    assert all(ZOOM_TEXT not in json.dumps(body) for body in off.sent)
    on = make(script((70, AREA), (30, None)))
    assess_frames(store, frames[1:2], on, require_detail="on")
    assert on.system(on.sent[0]) == SYSTEM_TEXT_ZOOM


# ---- C: effective value off is exactly the call without the zoom ----

def _off_scenarios():
    return [script((70, None)),  # one call
            script("not json", (70, None)),  # validation retry
            script((70, AREA), (30, None)),  # detail pass as without the zoom
            script((70, BIG)),  # oversized area: not sent, as without the zoom
            script((70, None, "not_photograph"))]  # refused


@pytest.mark.parametrize("n", range(5))
def test_c_off_requests_are_main_builds_of_main_texts(store, frames, make, n):
    backend = make(_off_scenarios()[n])
    summary = assess_frames(store, frames[:1], backend, require_detail="off")
    iid = image_id_of(backend.sent[0])
    for body in backend.sent:
        # main's own one-argument build of the same history gives the same body
        assert body == json.loads(json.dumps(backend.build(backend.history(body))))
        assert backend.system(body) == SYSTEM_TEXT
    assert backend.last_turn(backend.sent[0])[0] == user_text(iid, "")
    if n == 1:
        assert backend.last_turn(backend.sent[1])[0].startswith(retry_text(["X"])[:25])
    if n == 2:
        assert backend.last_turn(backend.sent[1])[0] == DETAIL_TEXT
    for line in kinds(summary, "call") + kinds(summary, "result"):
        assert line["prompt_sha"] == PROMPT_SHA
        assert not {k for k in line if "zoom" in k or "area_missing" in k}
    row = store.latest_assessment([frames[0].source_hash])
    assert row["prompt_sha"] == PROMPT_SHA and "asked_region" not in (row["detail_request"] or "")


@pytest.mark.parametrize("n", range(5))
def test_c_off_and_ollama_auto_give_the_same_run(tmp_path, n):
    """Two identical stores: Ollama auto (effective off) and forced off send, log and store the
    same; only the header's chosen value differs."""
    outs = []
    for choice in ("off", "auto"):
        root = tmp_path / choice
        (root / "shoot").mkdir(parents=True)
        make_jpeg(root / "shoot" / "P0.JPG", size=(1200, 800), exif=False)
        store = Store(root / "app")
        backend = FakeOllama(_off_scenarios()[n])
        summary = assess_frames(store, import_folder(store, root / "shoot").frames, backend,
                                run_id="r", require_detail=choice)
        drop = {"time", "latency_s", "log_path"}
        lines = [{k: v for k, v in line.items() if k not in drop} for line in log_lines(summary)]
        row = dict(store.latest_assessment([summary.results[0]["source_hash"]]))
        outs.append((backend.sent, lines, {k: v for k, v in row.items()
                                           if k not in ("id", "created_at", "log_path")}))
        store.close()
    (sent_off, lines_off, row_off), (sent_auto, lines_auto, row_auto) = outs
    assert sent_off == sent_auto and row_off == row_auto
    assert lines_off[1:] == lines_auto[1:]
    assert lines_off[0]["require_detail"] == "off" and lines_auto[0]["require_detail"] == "auto"
    assert {k: v for k, v in lines_off[0].items() if k != "require_detail"} \
        == {k: v for k, v in lines_auto[0].items() if k != "require_detail"}


def test_c_off_cache_key_and_hash_are_mains(store, frames, make):
    backend = make(script((70, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="off")
    result = summary.results[0]
    assert result["cache_key"] == cache_key(frames[0].source_hash, backend, memory_key="")
    assert prompt.prompt_sha_for(False) == PROMPT_SHA
    assert kinds(summary, "run")[0]["system_text"] == SYSTEM_TEXT
    assert "zoom_system_text" not in kinds(summary, "run")[0]


# ---- D: chosen and effective value in the header; effective value in the cache key ----

@pytest.mark.parametrize("make_,choice,effective", [
    (FakeOllama, "auto", "off"), (FakeOllama, "on", "on"), (FakeOllama, "off", "off"),
    (FakeGemini, "auto", "on"), (FakeGemini, "on", "on"), (FakeGemini, "off", "off")])
def test_d_header_has_chosen_and_effective_value(store, frames, make_, choice, effective):
    summary = assess_frames(store, frames[:1], make_(script((70, AREA), (30, None))),
                            require_detail=choice)
    header = kinds(summary, "run")[0]
    assert (header["require_detail"], header["require_detail_effective"]) == (choice, effective)
    on = effective == "on"
    assert header["prompt_sha"] == (PROMPT_SHA_ZOOM if on else PROMPT_SHA)
    assert header.get("zoom_system_text") == (SYSTEM_TEXT_ZOOM if on else None)


def test_d_zoom_hash_logged_on_every_line(store, frames, make):
    summary = assess_frames(store, frames[:1], make(script((70, AREA), (30, None))),
                            require_detail="on")
    assert PROMPT_SHA_ZOOM != PROMPT_SHA
    assert {line["prompt_sha"] for line in kinds(summary, "call") + kinds(summary, "result")} \
        == {PROMPT_SHA_ZOOM}
    assert store.latest_assessment([frames[0].source_hash])["prompt_sha"] == PROMPT_SHA_ZOOM


def test_d_gemini_default_and_forced_on_share_cache_off_does_not(store, frames):
    first = assess_frames(store, frames[:1], FakeGemini(script((70, AREA), (30, None))))
    assert first.calls == 2
    forced = assess_frames(store, frames[:1], FakeGemini(script((1, None))), require_detail="on")
    assert forced.cached == 1 and forced.calls == 0
    off = assess_frames(store, frames[:1], FakeGemini(script((55, None))), require_detail="off")
    assert off.cached == 0 and off.calls == 1
    again = assess_frames(store, frames[:1], FakeGemini(script((1, None))), require_detail="off")
    assert again.cached == 1 and again.calls == 0


def test_d_ollama_on_and_off_do_not_share_cache(store, frames):
    assess_frames(store, frames[:1], FakeOllama(script((70, None))))  # auto: off
    on = assess_frames(store, frames[:1], FakeOllama(script((70, AREA), (30, None))),
                       require_detail="on")
    assert on.cached == 0 and on.calls == 2


def test_d_effective_value_itself_is_in_cache_key(monkeypatch):
    """The keys differ by the zoom even if the two prompt hashes were ever the same."""
    from photocull.pipeline import assess
    monkeypatch.setattr(assess, "prompt_sha_for", lambda zoom: "same")
    backend = Ollama("gemma4:26b")
    assert cache_key("0" * 64, backend, zoom=True) != cache_key("0" * 64, backend, zoom=False)


def test_d_zoom_key_follows_the_zoom_prompt_hash(monkeypatch):
    """A change to the zoom text (so to PROMPT_SHA_ZOOM) gives new zoom keys, not off keys."""
    from photocull.pipeline import assess
    backend = Ollama("gemma4:26b")
    keys = []
    for zoom_sha in ("zoom-a", "zoom-b"):
        monkeypatch.setattr(assess, "prompt_sha_for",
                            lambda zoom, s=zoom_sha: s if zoom else PROMPT_SHA)
        keys.append((cache_key("0" * 64, backend, zoom=True), cache_key("0" * 64, backend)))
    assert keys[0][0] != keys[1][0]  # zoom keys changed
    assert keys[0][1] == keys[1][1]  # off keys did not


# ---- E: a refused first answer gets no zoom call ----

@pytest.mark.parametrize("detail", [None, AREA])
def test_e_refused_first_answer_no_zoom_call_not_missing(store, frames, make, detail):
    backend = make(script((10, detail, "not_photograph"), (99, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 1 and summary.refused == 1
    assert (summary.zoom_done, summary.zoom_missing, summary.zoom_failed) == (0, 0, 0)
    result = kinds(summary, "result")[0]
    assert result["status"] == "refused" and result["zoom"]["status"] == "refused"
    assert result["zoom"]["first_stars"] is None
    assert kinds(summary, "call")[0]["area_missing"] is False


# ---- F: no area after the retry: a valid answer kept, the scorer's IDs check passes ----

def test_f_no_area_twice_keeps_retry_answer_and_ids_match(store, frames, make):
    backend = make(script((70, None), (66, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.calls == 2 and summary.zoom_missing == 1 and summary.done == 1
    calls = kinds(summary, "call")
    assert [(c["valid"], c["area_missing"], c["errors"]) for c in calls] == [
        (True, True, []), (True, True, [])]
    result = kinds(summary, "result")[0]
    assert result["status"] == "ok" and result["score"] == 66
    assert result["zoom"]["kept_answer"] == "first look retry"
    assert result["error"] == "zoom missing: no area named; first look retry answer kept"
    zoom = result["zoom"]  # the original first look beside the kept retry answer
    assert (zoom["first_score"], zoom["first_reason"], zoom["first_stars"]) == (70, "reason 70", 4)
    assert (zoom["final_score"], zoom["final_reason"]) == (66, "reason 66")
    _name, passed, detail = ids_match(summary, frames[:1])
    assert passed, detail


def test_f_no_area_then_invalid_retry_keeps_first_look_and_ids_match(store, frames, make):
    backend = make(script((70, None), "not json"))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    result = kinds(summary, "result")[0]
    assert result["status"] == "ok" and result["score"] == 70
    assert result["zoom"]["kept_answer"] == "first look"
    assert result["zoom"]["first_score"] == result["zoom"]["final_score"] == 70
    assert [c["valid"] for c in kinds(summary, "call")] == [True, False]
    _name, passed, detail = ids_match(summary, frames[:1])
    assert passed, detail


def test_f_ids_match_passes_on_a_mixed_zoom_run(store, frames, make):
    plans = iter([[(70, AREA), (30, None)], [(70, None), (60, None)], [(70, AREA), "x", "x"],
                  [(70, None), (50, AREA), (40, None)]])
    state = {}

    def answers(body, n):
        iid = image_id_of(body)
        if iid not in state:
            state[iid] = [next(plans), 0]
        state[iid][1] += 1
        return script(*state[iid][0])(body, state[iid][1])

    summary = assess_frames(store, frames, make(answers), require_detail="on")
    _name, passed, detail = ids_match(summary, frames)
    assert passed, detail


def test_f_first_look_invalid_twice_is_failed(store, frames, make):
    backend = make(script("x", "x"))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert summary.failed == 1 and summary.zoom_missing == 0
    assert kinds(summary, "result")[0]["zoom"] is None


# ---- G: the detail call does not ask for an area again ----

def test_g_detail_call_uses_main_system_text(store, frames, make):
    backend = make(script((70, AREA), (30, None)))
    assess_frames(store, frames[:1], backend, require_detail="on")
    assert backend.system(backend.sent[0]) == SYSTEM_TEXT_ZOOM
    assert backend.system(backend.sent[1]) == SYSTEM_TEXT
    assert ZOOM_TEXT not in json.dumps(backend.sent[1])
    assert backend.last_turn(backend.sent[1])[0] == DETAIL_TEXT


def test_g_first_look_retry_keeps_zoom_text_and_second_request_is_still_ignored(store, frames,
                                                                                make):
    backend = make(script((70, None), (60, AREA), (30, AREA)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    assert [backend.system(b) for b in backend.sent] == [SYSTEM_TEXT_ZOOM, SYSTEM_TEXT_ZOOM,
                                                         SYSTEM_TEXT]
    assert summary.calls == 3  # never a fourth call
    row = store.latest_assessment([frames[0].source_hash])
    assert row["score"] == 30 and "second detail request ignored" in row["error"]


# ---- H: README ----

def test_h_readme_describes_the_setting():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--require-detail auto|on|off" in text  # the section that describes the setting
    section = text[text.index("--require-detail auto|on|off"):][:1500]
    for word in ("auto", "Gemini", "Ollama", "on", "off", "twice"):
        assert word in section
