"""Required zoom on Ollama (Gemma): the closer look may lower the score but not raise it. Its
answer is final only when its score is lower than the first look's by ZOOM_LOWER_ONLY_POINTS or
more; otherwise the first-look answer stays final. Gemini and the zoom off are unchanged, and
nothing sent to the model changes. Stubbed responses only, no model calls. "Main" below is the
same code with the rule switched off (assess.lower_only always false), which is what main runs."""
import hashlib
import json

import pytest

from conftest import make_jpeg
from photocull.imaging.prepare import PREVIEW_SETTINGS, settings_key
from photocull.pipeline import __main__ as cli
from photocull.pipeline import assess
from photocull.pipeline.assess import (
    PIPELINE_VERSION,
    ZOOM_LOWER_ONLY_POINTS,
    ZOOM_MIN_LONG_SIDE,
    assess_frames,
    cache_key,
)
from photocull.pipeline.backends import Gemini, Ollama
from photocull.pipeline.prompt import prompt_sha_for
from photocull.store.db import Store
from photocull.store.importer import import_folder
from test_require_detail import (
    AREA,
    BIG,
    PHOTO,
    FakeGemini,
    FakeOllama,
    app_patterns,
    app_reads,
    image_id_of,
    kinds,
    script,
)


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


def raw(body, score, detail=None, kind="photograph", instruction=False, uncertain=False):
    return json.dumps({"image_id": image_id_of(body), "image_kind": kind,
                       "instruction_text": instruction, "score": score,
                       "reason": f"reason {score}", "uncertain": uncertain,
                       "detail_request": detail})


def steps(*items):
    """Like script(), but each step may be a dict of raw() keyword arguments."""
    def answers(body, n):
        step = items[min(n, len(items)) - 1]
        if isinstance(step, dict):
            return 200, raw(body, **step)
        return script(step)(body, 1)
    return answers


def row_of(store, frame):
    return dict(store.latest_assessment([frame.source_hash]))


def test_constant_and_backend_flags():
    assert ZOOM_LOWER_ONLY_POINTS == 20
    assert Ollama.zoom_may_only_lower is True and Gemini.zoom_may_only_lower is False
    assert assess.lower_only(Ollama("gemma4:26b"), True) is True
    assert assess.lower_only(Ollama("gemma4:26b"), False) is False
    assert assess.lower_only(FakeGemini(script()), True) is False
    assert assess.lower_only(object(), True) is False  # a backend without the attribute


# ---- row 1: Ollama, zoom on: the closer look is final only when lower by 20 or more ----

@pytest.mark.parametrize("first,second,kept", [
    (60, 40, "zoom"),  # lower by exactly 20
    (60, 41, "first look"),  # lower by 19
    (60, 60, "first look"),  # equal
    (60, 75, "first look"),  # higher
    (95, 5, "zoom"),  # far lower
])
def test_row1_rule_boundaries(store, frames, first, second, kept):
    summary = assess_frames(store, frames[:1], FakeOllama(script((first, AREA), (second, None))),
                            require_detail="on")
    final = second if kept == "zoom" else first
    assert summary.calls == 2 and summary.zoom_done == 1
    assert summary.zoom_kept_first == (kept != "zoom")
    row = row_of(store, frames[0])
    assert (row["score"], row["stars"], row["reason"]) == (final, min(5, final // 20 + 1),
                                                          f"reason {final}")
    result = kinds(summary, "result")[0]
    assert (result["score"], result["reason"]) == (final, f"reason {final}")
    zoom = result["zoom"]
    assert zoom["status"] == "done" and zoom["kept_answer"] == kept
    assert zoom["lower_only"] == ZOOM_LOWER_ONLY_POINTS
    assert (zoom["first_score"], zoom["first_reason"]) == (first, f"reason {first}")
    assert (zoom["second_score"], zoom["second_reason"]) == (second, f"reason {second}")
    assert (zoom["final_score"], zoom["final_reason"]) == (final, f"reason {final}")


def test_row1_first_look_from_the_area_retry_is_kept_as_such(store, frames):
    backend = FakeOllama(script((70, None), (60, AREA), (55, None)))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    zoom = kinds(summary, "result")[0]["zoom"]
    assert zoom["kept_answer"] == "first look retry" and zoom["final_score"] == 60
    assert row_of(store, frames[0])["score"] == 60


# ---- rows 2 and 4: Gemini unchanged; nothing sent changes on any path ----

def _scenarios():
    return [script((70, AREA), (30, None)),  # lower by 40
            script((70, AREA), (60, None)),  # lower by 10
            script((70, AREA), (85, None)),  # higher
            script((70, None), (60, AREA), (55, None)),  # area on the retry
            script((70, None), (66, None)),  # no area named
            script((70, AREA), "x", "x"),  # detail call fails
            script((70, BIG), (40, None)),  # shrunk area
            script((70, AREA), (35, AREA)),  # second area request ignored
            script((10, AREA, "not_photograph")),  # refused first look
            steps({"score": 70, "detail": AREA}, {"score": 65, "instruction": True, "uncertain": True})]


def _run_everything(tmp_path, tag, make, choice, scenario, rule_on, monkeypatch, capsys):
    """One stubbed run through the command line's printing: requests, log lines without
    times, stored rows without ids and times, printed photo lines and the summary."""
    if not rule_on:
        monkeypatch.setattr(assess, "lower_only", lambda backend, zoom: False)  # main
    else:
        monkeypatch.undo()
    root = tmp_path / tag
    (root / "shoot").mkdir(parents=True)
    make_jpeg(root / "shoot" / "P0.JPG", size=PHOTO, exif=False)
    store = Store(root / "app")
    backend = make(scenario)
    printed = []
    summary = assess_frames(store, import_folder(store, root / "shoot").frames, backend,
                            run_id="r", require_detail=choice,
                            on_result=lambda item, r: printed.append(cli.result_line("P0", r)))
    drop = {"time", "latency_s", "log_path"}
    lines = [{k: v for k, v in line.items() if k not in drop}
             for line in (json.loads(x) for x in summary.log_path.read_text("utf-8").splitlines())]
    row = {k: v for k, v in dict(store.latest_assessment([summary.results[0]["source_hash"]])).items()
           if k not in ("id", "created_at", "log_path")}
    store.close()
    counts = {k: getattr(summary, k) for k in ("done", "failed", "refused", "calls", "zoom_done",
                                               "zoom_missing", "zoom_failed", "zoom_shrunk",
                                               "zoom_widened")}
    return [json.dumps(b, sort_keys=True).encode() for b in backend.sent], lines, row, printed, counts


@pytest.mark.parametrize("n", range(10))
@pytest.mark.parametrize("choice", ["auto", "on"])
def test_row2_gemini_zoom_on_is_mains_in_every_respect(tmp_path, monkeypatch, capsys, n, choice):
    main = _run_everything(tmp_path, "main", FakeGemini, choice, _scenarios()[n], False,
                           monkeypatch, capsys)
    new = _run_everything(tmp_path, "new", FakeGemini, choice, _scenarios()[n], True,
                          monkeypatch, capsys)
    assert new == main
    assert "zoom_lower_only" not in new[1][0]
    assert all("lower_only" not in (line.get("zoom") or {}) for line in new[1])


@pytest.mark.parametrize("n", range(10))
@pytest.mark.parametrize("make", [FakeOllama, FakeGemini], ids=["ollama", "gemini"])
def test_row3_zoom_off_is_mains(tmp_path, monkeypatch, capsys, n, make):
    main = _run_everything(tmp_path, "main", make, "off", _scenarios()[n], False,
                           monkeypatch, capsys)
    new = _run_everything(tmp_path, "new", make, "off", _scenarios()[n], True,
                          monkeypatch, capsys)
    assert new == main


@pytest.mark.parametrize("n", range(10))
def test_row4_ollama_zoom_on_sends_byte_identical_requests(tmp_path, monkeypatch, capsys, n):
    main = _run_everything(tmp_path, "main", FakeOllama, "on", _scenarios()[n], False,
                           monkeypatch, capsys)
    new = _run_everything(tmp_path, "new", FakeOllama, "on", _scenarios()[n], True,
                          monkeypatch, capsys)
    assert new[0] == main[0] and len(new[0]) > 0  # requests
    calls = lambda lines: [x for x in lines if x["kind"] == "call"]
    assert [c["request"] for c in calls(new[1])] == [c["request"] for c in calls(main[1])]


# ---- row 5: header and cache key ----

def _mains_key(source_hash, backend, zoom):
    """main's cache_key, written out: no lower-only part anywhere."""
    parts = [source_hash, settings_key(PREVIEW_SETTINGS), prompt_sha_for(zoom), backend.name,
             backend.model, f"pipeline{PIPELINE_VERSION}"]
    if zoom:
        parts.append(f"require_detail-min{ZOOM_MIN_LONG_SIDE}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def test_row5_cache_keys():
    ollama, gemini, h = Ollama("gemma4:26b"), FakeGemini(script()), "0" * 64
    assert cache_key(h, gemini, zoom=True) == _mains_key(h, gemini, True)
    assert cache_key(h, gemini, zoom=False) == _mains_key(h, gemini, False)
    assert cache_key(h, ollama, zoom=False) == _mains_key(h, ollama, False)
    assert cache_key(h, ollama, zoom=True) != _mains_key(h, ollama, True)
    parts = [h, settings_key(PREVIEW_SETTINGS), prompt_sha_for(True), "ollama", "gemma4:26b",
             f"pipeline{PIPELINE_VERSION}", f"require_detail-min{ZOOM_MIN_LONG_SIDE}",
             f"lower_only{ZOOM_LOWER_ONLY_POINTS}"]
    assert cache_key(h, ollama, zoom=True) == hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def test_row5_earlier_gemma_zoom_entries_not_reused(store, frames, monkeypatch):
    monkeypatch.setattr(assess, "lower_only", lambda backend, zoom: False)  # a run made on main
    assess_frames(store, frames[:1], FakeOllama(script((70, AREA), (30, None))), require_detail="on")
    monkeypatch.undo()
    again = assess_frames(store, frames[:1], FakeOllama(script((70, AREA), (30, None))),
                          require_detail="on")
    assert again.cached == 0 and again.calls == 2
    cached = assess_frames(store, frames[:1], FakeOllama(script((1, None))), require_detail="on")
    assert cached.cached == 1 and cached.calls == 0


@pytest.mark.parametrize("make,choice,present", [
    (FakeOllama, "on", True), (FakeOllama, "auto", False), (FakeOllama, "off", False),
    (FakeGemini, "auto", False), (FakeGemini, "on", False), (FakeGemini, "off", False)])
def test_row5_header(store, frames, make, choice, present):
    summary = assess_frames(store, frames[:1], make(script((70, AREA), (30, None))),
                            require_detail=choice)
    header = kinds(summary, "run")[0]
    assert header.get("zoom_lower_only") == (ZOOM_LOWER_ONLY_POINTS if present else None)
    assert summary.zoom_lower_only is present
    result = kinds(summary, "result")[0]
    assert result["cache_key"] == cache_key(frames[0].source_hash, make(script()),
                                            zoom=header["require_detail_effective"] == "on")


# ---- row 6: everything taken from the final answer comes from the kept one ----

def test_row6_kept_first_look_brings_its_flags(store, frames):
    backend = FakeOllama(steps({"score": 70, "detail": AREA},
                               {"score": 65, "instruction": True, "uncertain": True, "kind": "unsure"}))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    row = row_of(store, frames[0])
    assert (row["score"], row["instruction_text"], row["uncertain"], row["image_kind"]) == (
        70, 0, 0, "photograph")
    line = cli.result_line("P0", summary.results[0])
    assert "·" not in line  # no warnings: they belonged to the answer not kept


def test_row6_kept_second_answer_brings_its_flags(store, frames):
    backend = FakeOllama(steps({"score": 70, "detail": AREA},
                               {"score": 40, "instruction": True, "uncertain": True, "kind": "unsure"}))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    row = row_of(store, frames[0])
    assert (row["score"], row["instruction_text"], row["uncertain"], row["image_kind"]) == (
        40, 1, 1, "unsure")
    assert cli.result_line("P0", summary.results[0]).count(" · ") == 2


@pytest.mark.parametrize("second,status,score", [(10, "refused", 10), (60, "ok", 70)])
def test_row6_refused_second_answer_follows_the_rule(store, frames, second, status, score):
    backend = FakeOllama(script((70, AREA), (second, None, "not_photograph")))
    summary = assess_frames(store, frames[:1], backend, require_detail="on")
    row = row_of(store, frames[0])
    assert (row["status"], row["score"]) == (status, score)
    assert (row["stars"] is None) == (status == "refused")
    assert summary.refused == (status == "refused")


@pytest.mark.parametrize("detail", [None, AREA])
def test_row6_refused_first_look_still_gets_no_zoom_call(store, frames, detail):
    summary = assess_frames(store, frames[:1], FakeOllama(script((10, detail, "not_photograph"))),
                            require_detail="on")
    assert summary.calls == 1 and summary.refused == 1
    zoom = kinds(summary, "result")[0]["zoom"]
    assert zoom["status"] == "refused" and "second_score" not in zoom


@pytest.mark.parametrize("n,status", [(4, "missing"), (5, "failed")])
def test_row6_missing_and_failed_are_mains(tmp_path, monkeypatch, capsys, n, status):
    main = _run_everything(tmp_path, "main", FakeOllama, "on", _scenarios()[n], False,
                           monkeypatch, capsys)
    new = _run_everything(tmp_path, "new", FakeOllama, "on", _scenarios()[n], True,
                          monkeypatch, capsys)
    no_key = lambda d: {k: v for k, v in d.items() if k not in ("cache_key", "zoom")}
    assert new[0] == main[0] and new[3] == main[3] and new[4] == main[4]
    assert no_key(new[2]) == no_key(main[2])  # stored row; only the key differs (row 5)
    assert new[2]["cache_key"] != main[2]["cache_key"]
    result_new = next(x for x in new[1] if x["kind"] == "result")
    result_main = next(x for x in main[1] if x["kind"] == "result")
    assert no_key(result_new) == no_key(result_main)
    assert result_new["zoom"]["status"] == status
    assert result_new["zoom"] == result_main["zoom"] | {"lower_only": ZOOM_LOWER_ONLY_POINTS}


# ---- row 7: printed lines ----

def test_row7_printed_lines_and_the_window_reads_them(tmp_path, monkeypatch, capsys):
    (photo_ok, *_), _app_summary = app_patterns()
    plans = iter([[(62, AREA), (75, None)],  # kept first
                  [(70, AREA), (20, None)],  # kept second
                  [(60, AREA), (50, {"region": [0, 0, 500, 500], "why": "more"})]])
    state = {}

    def answers(body, n):
        iid = image_id_of(body)
        if iid not in state:
            state[iid] = [next(plans), 0]
        state[iid][1] += 1
        return script(*state[iid][0])(body, state[iid][1])

    monkeypatch.setattr(cli, "Ollama", lambda model: FakeOllama(answers))
    folder = tmp_path / "shoot"
    folder.mkdir()
    for i in range(3):
        make_jpeg(folder / f"P{i}.JPG", size=PHOTO, color=(60 * i, 90, 90))
    assert cli.main([str(folder), "--data", str(tmp_path / "d"), "--memory", "off", "--no-preset",
                     "--require-detail", "on"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "P0: 62 = 4 stars (2 calls) [first 62, zoom done, kept first] reason 62"
    assert lines[2] == "P1: 20 = 2 stars (2 calls) [first 70, zoom done] reason 20"
    assert lines[3] == "P2: 60 = 4 stars (2 calls) [first 60, zoom done, kept first] reason 60"
    for line, stem, score in ((lines[1], "P0", "62"), (lines[2], "P1", "20"), (lines[3], "P2", "60")):
        assert app_reads(line) == (photo_ok.pattern, stem)
        assert photo_ok.match(line)["score"] == score
    assert app_reads(lines[4]) == ("summary", None)
    assert lines[5] == ("zoom done 3, no area named 0, detail call failed 0, areas shrunk 0, "
                        "areas widened 0, first looks kept 2")
    assert ":" not in lines[5] and app_reads(lines[5]) == (None, None) and len(lines) == 6


def test_row7_gemini_zoom_line_has_no_kept_count(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Gemini", lambda model, key: FakeGemini(script((62, AREA), (75, None))))
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "P0.JPG", size=PHOTO)
    key = tmp_path / "key.txt"
    key.write_text("unused", encoding="utf-8")
    assert cli.main([str(folder), "--data", str(tmp_path / "d"), "--memory", "off", "--no-preset",
                     "--backend", "gemini", "--model", "gemini-3.8-flash", "--key-file", str(key)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "P0: 75 = 4 stars (2 calls) [first 62, zoom done] reason 75"
    assert lines[-1] == ("zoom done 1, no area named 0, detail call failed 0, areas shrunk 0, "
                         "areas widened 0")


# ---- row 8: the window's tooltip (the README is updated separately) ----

def test_row8_tooltip_says_what_zoom_on_means_for_gemma():
    run_panel = pytest.importorskip("photocull.ui.run_panel")
    tip = run_panel.ZOOM_TIP
    assert "Gemma" in tip and "lower" in tip and "not raise" in tip
    assert [value for _label, value in run_panel.ZOOM_CHOICES] == ["auto", "on", "off"]

