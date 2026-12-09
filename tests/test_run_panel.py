"""Rating a folder from the window (photocull.ui.run_panel): one test per row of the run
panel's state table. The child process is tests/run_child_stub.py: either scripted lines, or
the real command line with the model's HTTP call replaced. No model is called."""
import itertools
import json
import os
import re
import sys
import urllib.error
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

import photocull
from conftest import make_jpeg
from photocull.core.frames import Frame
from photocull.memory import housekeeping as hk
from photocull.memory import rules as memory
from photocull.memory.__main__ import main as memory_cli
from photocull.metadata.ratings import read_rating
from photocull.pipeline.prompt import stars_for
from photocull.store.db import Store
from photocull.ui import run_panel
from photocull.ui.main_window import MainWindow
from test_housekeeping import FakeText, a_rule, always, answer, good, history

STUB = Path(__file__).with_name("run_child_stub.py")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_until(condition, timeout_ms=30000):
    waited = 0
    while not condition() and waited < timeout_ms:
        QTest.qWait(50)
        waited += 50
    assert condition()


@pytest.fixture
def child(monkeypatch, tmp_path):
    """Make the window start the stub; returns a function setting the stub's behaviour."""
    monkeypatch.setattr(run_panel, "child_command",
                        lambda module: [sys.executable, "-u", str(STUB), module])
    monkeypatch.setenv("PYTHONPATH", str(Path(photocull.__file__).parents[1]))
    monkeypatch.delenv(run_panel.KEY_FILE_ENV, raising=False)
    monkeypatch.delenv(run_panel.GPU_CLAIM_ENV, raising=False)

    def use(**spec):
        monkeypatch.setenv("PHOTOCULL_TEST_CHILD", json.dumps(spec))
    use(score=70)
    return use


@pytest.fixture
def ollama(monkeypatch):
    """Ollama answers with gemma4:26b installed (change state["tags"] or raise)."""
    state = {"tags": {"models": [{"name": "gemma4:26b", "model": "gemma4:26b"}]}, "calls": 0}

    def fetch(timeout=run_panel.OLLAMA_TIMEOUT):
        state["calls"] += 1
        if isinstance(state["tags"], Exception):
            raise state["tags"]
        return state["tags"]
    monkeypatch.setattr(run_panel, "fetch_tags", fetch)
    return state


@pytest.fixture
def claim(monkeypatch, tmp_path):
    path = tmp_path / "locks" / "gemma.lock"
    monkeypatch.setenv(run_panel.GPU_CLAIM_ENV, str(path))
    return path


def make_photos(folder: Path, n=3):
    folder.mkdir(exist_ok=True)
    for i in range(n):
        make_jpeg(folder / f"DSC_000{i}.JPG", size=(320, 240), color=(40 * i, 90, 200 - 40 * i))
    return folder


def open_window(folder: Path) -> MainWindow:
    window = MainWindow()
    window.show()
    window.open_folder(folder)
    wait_until(lambda: window.model.ratings_complete and window._answers_loaded)
    return window


def close(window):
    window.run_panel.stop(wait=True)
    window.close()
    window.model.pool.waitForDone()


def status(window) -> str:
    return window.statusBar().currentMessage()


def run_to_end(window, timeout_ms=60000):
    panel = window.run_panel
    panel.start_run()
    wait_until(lambda: panel.busy or not panel.checking, timeout_ms)
    wait_until(lambda: not panel.busy and not panel.checking, timeout_ms)


def gemini(window):
    window.run_panel.model_choice.setCurrentIndex(1)


def controls(panel):
    return {"model": panel.model_choice.isEnabled(), "memory": panel.memory_choice.isEnabled(),
            "preset": panel.preset_choice.isEnabled(), "edit": panel.edit_button.isEnabled(),
            "memory view": panel.memory_button.isEnabled(), "rate": panel.rate_button.isEnabled()}


# ---- rows 1-3: idle states ----

def test_row_1_no_folder_open_everything_off(app):
    window = MainWindow()
    panel = window.run_panel
    assert controls(panel) == {"model": False, "memory": False, "preset": False, "edit": False,
                               "memory view": False, "rate": False}
    assert panel.rate_button.text() == "Rate folder"
    for combo in (panel.model_choice, panel.memory_choice, panel.preset_choice):
        assert combo.focusPolicy() == Qt.FocusPolicy.NoFocus  # number keys stay for rating
    assert [panel.model_choice.itemText(i) for i in range(2)] == [
        "Gemma (local)", "Gemini (Google, paid)"]
    assert [panel.memory_choice.itemText(i) for i in range(3)][:2] == ["Memory off", "Memory on"]
    assert panel.memory_choice.currentData() == "on"
    assert not panel.zoom_choice.isEnabled()
    assert panel.zoom_choice.focusPolicy() == Qt.FocusPolicy.NoFocus
    window.close()


def test_zoom_choice_labels_default_and_tip(app):
    """Auto / On / Off beside Memory, default Auto (the command line's default), and a tip that
    says what Auto means for each model, since the row shows no other hints."""
    window = MainWindow()
    panel = window.run_panel
    combo = panel.zoom_choice
    assert [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())] == [
        ("Auto zoom", "auto"), ("Zoom on", "on"), ("Zoom off", "off")]
    assert combo.currentData() == "auto"
    assert "on for Gemini, off for Gemma" in combo.toolTip()
    bar = panel.toolbar
    widgets = [bar.widgetForAction(a) for a in bar.actions()]
    at = widgets.index(combo)
    assert widgets[at - 2] is panel.memory_choice  # beside Memory, after its own label
    assert widgets[at - 1].text() == "Zoom"
    window.close()


def test_zoom_choice_enabled_like_the_memory_choice(app, tmp_path):
    window = MainWindow()
    panel = window.run_panel
    states = [(panel.zoom_choice.isEnabled(), panel.memory_choice.isEnabled())]  # no folder
    window.close()
    window = open_window(make_photos(tmp_path / "shoot"))
    panel = window.run_panel
    states.append((panel.zoom_choice.isEnabled(), panel.memory_choice.isEnabled()))  # idle
    panel.checking = True  # waiting for the Ollama check
    panel.refresh()
    states.append((panel.zoom_choice.isEnabled(), panel.memory_choice.isEnabled()))
    panel.checking = False
    panel.refresh()
    assert states == [(False, False), (True, True), (False, False)]
    close(window)


def test_row_2_empty_folder(app, tmp_path):
    (tmp_path / "empty").mkdir()
    window = open_window(tmp_path / "empty")
    assert not window.run_panel.rate_button.isEnabled()
    assert status(window) == "No photos in this folder"
    close(window)


def test_row_3_idle_shows_the_folders_preset(app, tmp_path):
    folder = make_photos(tmp_path / "shoot")
    store = Store()
    store.set_preset("landscape", "Wide views.")
    store.set_preset("birds", "Sharp eyes.")
    store.use_preset(memory.folder_key(folder), "landscape")
    store.close()
    window = open_window(folder)
    panel = window.run_panel
    assert controls(panel) == {"model": True, "memory": True, "preset": True, "edit": True,
                               "memory view": True, "rate": True}
    assert panel.preset_choice.currentText() == "landscape"
    assert [panel.preset_choice.itemText(i) for i in range(panel.preset_choice.count())] == [
        "(none)", "birds", "landscape", "New preset…"]
    close(window)


# ---- rows 6-9: runs that do not start ----

def test_row_6_ollama_not_running(app, tmp_path, child, ollama):
    record = tmp_path / "args.json"
    child(record=str(record))
    ollama["tags"] = urllib.error.URLError("refused")
    window = open_window(make_photos(tmp_path / "shoot"))
    window.run_panel.start_run()
    wait_until(lambda: not window.run_panel.checking)
    assert status(window) == "Ollama is not running. Start it and try again."
    assert not window.run_panel.busy and not record.exists()
    assert window.run_panel.rate_button.isEnabled()
    close(window)


def test_row_7_model_not_installed(app, tmp_path, child, ollama):
    record = tmp_path / "args.json"
    child(record=str(record))
    ollama["tags"] = {"models": [{"name": "llama3:8b"}]}
    window = open_window(make_photos(tmp_path / "shoot"))
    window.run_panel.start_run()
    wait_until(lambda: not window.run_panel.checking)
    assert status(window) == "Ollama has no model gemma4:26b"
    assert not window.run_panel.busy and not record.exists()
    close(window)


def test_row_8_gpu_claim_taken(app, tmp_path, child, ollama, claim):
    record = tmp_path / "args.json"
    child(record=str(record))
    claim.parent.mkdir()
    line = "exp runner | case 3 gemma | est 9 min | start 2026-12-09 02:15:00"
    claim.write_text(line + "\n", encoding="utf-8")
    window = open_window(make_photos(tmp_path / "shoot"))
    window.run_panel.start_run()
    assert status(window) == f"The GPU is busy: {line}. Try again when it is free."
    assert not window.run_panel.busy and not window.run_panel.checking
    assert ollama["calls"] == 0 and not record.exists()
    assert claim.read_text(encoding="utf-8") == line + "\n"  # untouched
    close(window)


def test_row_9_compiled_without_a_version_is_greyed(app, tmp_path, child):
    record = tmp_path / "args.json"
    child(record=str(record))
    window = open_window(make_photos(tmp_path / "shoot"))
    panel = window.run_panel
    item = panel.memory_choice.model().item(run_panel.COMPILED_INDEX)
    assert not item.isEnabled()
    assert item.text() == "Compiled memory (not compiled yet)"
    panel.memory_choice.setCurrentIndex(run_panel.COMPILED_INDEX)  # e.g. chosen in another folder
    assert not panel.rate_button.isEnabled()
    panel.start_run()
    assert not panel.busy and not record.exists()
    close(window)


# ---- rows 10-19: a run ----

def test_row_10_run_starting(app, tmp_path, child, ollama):
    child(script=[["sleep", 10], ["exit", 0]])
    window = open_window(make_photos(tmp_path / "shoot"))
    panel = window.run_panel
    panel.start_run()
    wait_until(lambda: panel.busy)
    assert status(window) == "Preparing 3 photos…"
    assert not window.open_action.isEnabled() and not window.apply_action.isEnabled()
    assert controls(panel) == {"model": False, "memory": False, "preset": False, "edit": False,
                               "memory view": True, "rate": True}
    assert panel.rate_button.text() == "Stop"
    window.load_answers()  # F5 during the run does not switch Apply model stars back on
    wait_until(lambda: window._answers_loaded)
    assert not window.apply_action.isEnabled(), (panel.busy, status(window))
    close(window)


def test_row_11_answers_arrive_without_the_others_blinking(app, tmp_path, child, ollama):
    folder = make_photos(tmp_path / "shoot", 3)
    window = open_window(folder)
    panel = window.run_panel
    panel.memory_choice.setCurrentIndex(0)
    child(score=30)  # a first run: every photo has an answer of 2 stars
    run_to_end(window)
    assert window.model.suggestions == {f"DSC_000{i}": 2 for i in range(3)}
    window.grid.setCurrentIndex(window.model.index(2))
    scroll = window.grid.verticalScrollBar().value()
    window.store.execute("DELETE FROM assessments")  # so all are rated again
    child(score=90, delay=1.5)
    panel.start_run()
    wait_until(lambda: panel.busy and panel.rated_lines >= 1)  # counted again from 0
    stem = next(s for s, v in window.model.suggestions.items() if v == 5)
    assert re.fullmatch(rf"Rating 1 of 3 · {stem}: 5 stars", status(window))
    assert window.model.suggestions == {s: 5 if s == stem else 2 for s in window.model.suggestions}
    assert window.answers[stem]["stars"] == stars_for(90)
    assert window.grid.currentIndex().row() == 2  # selection and scroll stay
    assert window.grid.verticalScrollBar().value() == scroll
    wait_until(lambda: not panel.busy)
    assert set(window.model.suggestions.values()) == {5}
    close(window)


def test_row_12_rating_by_hand_during_a_run(app, tmp_path, child, ollama):
    folder = make_photos(tmp_path / "shoot", 3)
    window = open_window(folder)
    panel = window.run_panel
    child(score=90, delay=1.0)
    panel.start_run()
    wait_until(lambda: panel.busy)
    window.grid.setCurrentIndex(window.model.index(1))
    QTest.keyClick(window, Qt.Key.Key_2)
    frame = window.model.frames[1]
    assert read_rating(Frame(frame.stem, jpeg=frame.jpeg)).rating == 2
    assert window.store.app_rating(window.frame_hashes[frame.stem]) == 2
    wait_until(lambda: not panel.busy)
    assert status(window) == "Done: 3 rated, 0 failed"
    assert read_rating(Frame(frame.stem, jpeg=frame.jpeg)).rating == 2  # the run kept it
    assert window.model.ratings[frame.stem].rating == 2
    close(window)


def test_row_13_stop(app, tmp_path, child, ollama, claim):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    panel = window.run_panel
    child(score=70, hang_after=1)  # photo 1 finishes; photo 2's call never answers
    panel.start_run()
    wait_until(lambda: panel.rated_lines >= 1)
    assert claim.exists()
    assert claim.read_text(encoding="utf-8").startswith("app window | rate folder shoot, 3 photos")
    panel.rate_button.click()  # Stop
    assert not panel.rate_button.isEnabled() and panel.rate_button.text() == "Stop"
    wait_until(lambda: not panel.busy)
    assert status(window) == ("Stopped after 1 of 3. Rated photos are kept; "
                              "Rate folder continues."), (status(window), panel.rated_lines)
    rated = {r["source_hash"] for r in window.store.execute(
        "SELECT source_hash FROM assessments WHERE status = 'ok'")}
    assert len(rated) == 1  # the photo the status names is stored; the other two are not
    assert not claim.exists()
    log = (claim.parent / "gemma-log.txt").read_text(encoding="utf-8").splitlines()
    assert len(log) == 1 and log[0].startswith("app window | rate folder shoot") and " | end " in log[0]
    assert panel.rate_button.text() == "Rate folder" and panel.rate_button.isEnabled()
    assert window.open_action.isEnabled()
    close(window)


def test_row_14_run_ends_all_ok(app, tmp_path, child, ollama, claim):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    run_to_end(window)
    assert status(window) == "Done: 3 rated, 0 failed"
    assert controls(window.run_panel)["rate"] and window.open_action.isEnabled()
    assert window.apply_action.isEnabled()
    assert not claim.exists()
    # cached and kept counts are named when not 0
    window.run_panel.memory_choice.setCurrentIndex(0)
    window.grid.setCurrentIndex(window.model.index(0))
    QTest.keyClick(window, Qt.Key.Key_4)  # rated by hand, and it has an answer of this model
    store = window.store
    store.execute("DELETE FROM assessments WHERE id = (SELECT MAX(id) FROM assessments)")
    run_to_end(window)
    assert status(window) == "Done: 1 rated, 0 failed, 1 already done, 1 rated by you (kept)"
    close(window)


def test_row_15_some_failed(app, tmp_path, child, ollama):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    child(score=70, fail_first=True)
    run_to_end(window)
    assert status(window) == ("Done: 2 rated, 1 failed. Rate folder tries the failed ones "
                              "again.")
    assert controls(window.run_panel)["rate"]
    close(window)


def test_row_15_unknown_result_kind_counts_as_a_finished_photo(app, tmp_path, child, ollama):
    """A per-photo line of a kind the window does not know (a later result status) counts as
    one finished photo, is shown as printed, and is not an error; failures come only from the
    summary line and the exit code."""
    window = open_window(make_photos(tmp_path / "shoot", 3))
    panel = window.run_panel
    refreshed = []
    real_refresh = window.refresh_answers
    window.refresh_answers = lambda stems: refreshed.append(list(stems)) or real_refresh(stems)
    refused = "DSC_0001: refused (not a photograph) 40"
    child(script=[
        ["out", "imported 3 frames (0 files hashed, 3 previews made) into x"],
        ["out", "DSC_0000: 70 = 4 stars (1 calls) sharp subject"], ["sleep", 0.3],
        ["out", refused], ["sleep", 2.5],
        ["out", "DSC_0002: 30 = 1 stars (1 calls) soft"],
        ["out", ("run r1: 3 assessed, 0 already done, 0 failed, 0 rated by you (kept), 3 calls; "
                 "log x")],
        ["exit", 0]])
    panel.start_run()
    wait_until(lambda: panel.rated_lines == 2)
    assert status(window) == f"Rating 2 of 3 · {refused}"
    assert panel.busy and panel.rate_button.text() == "Stop" and not panel.stopping
    wait_until(lambda: not panel.busy)
    assert panel.rated_lines == 3
    assert status(window) == "Done: 3 rated, 0 failed"
    assert ["DSC_0001"] in refreshed
    # the same line with failures named only by the summary and the exit code
    child(script=[
        ["out", "imported 3 frames (0 files hashed, 3 previews made) into x"],
        ["out", refused], ["out", "DSC_0000: FAILED no answer"],
        ["out", ("run r2: 1 assessed, 1 already done, 1 failed, 0 rated by you (kept), 2 calls; "
                 "log x")],
        ["exit", 1]])
    run_to_end(window)
    assert panel.rated_lines == 2
    assert status(window) == ("Done: 1 rated, 1 failed, 1 already done. "
                              "Rate folder tries the failed ones again.")
    # lines before the import line, and the rate-limit line, are not photos
    child(script=[
        ["out", "note: something"],
        ["out", "imported 3 frames (0 files hashed, 0 previews made) into x"],
        ["out", "stopped: rate limited"], ["exit", 3]])
    run_to_end(window)
    assert panel.rated_lines == 0
    assert status(window) == run_panel.RATE_LIMITED
    close(window)


def test_row_15_refused_photo_from_the_real_command_line(app, tmp_path, child, ollama):
    """The real command line refuses a photo answered as not a photograph: its line and the
    summary's "(1 refused: ...)" part are read as a finished photo, not a failure."""
    window = open_window(make_photos(tmp_path / "shoot", 3))
    panel = window.run_panel
    shown = []
    window.statusBar().messageChanged.connect(shown.append)
    child(score=70, not_photograph=[1])
    run_to_end(window)
    assert "Rating 2 of 3 · DSC_0001: not a photograph" in shown
    assert not [t for t in shown if "refused" in t]
    assert panel.rated_lines == 3
    assert panel.summary == {"done": 3, "refused": 1, "cached": 0, "failed": 0, "kept": 0}
    assert status(window) == "Done: 2 rated, 1 not a photograph, 0 failed"
    statuses = [r["status"] for r in window.store.execute(
        "SELECT status FROM assessments ORDER BY id")]
    assert sorted(statuses) == ["ok", "ok", "refused"]
    assert window.model.suggestions.get("DSC_0001", 0) == 0  # no model stars for it
    assert window.model.suggestions.get("DSC_0000", 0) > 0
    close(window)


def test_row_16_folder_already_rated(app, tmp_path, child, ollama):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    run_to_end(window)
    run_to_end(window)
    assert status(window) == "Nothing to do: all 3 photos already have this model's answer"
    close(window)


def test_row_17_rate_limited(app, tmp_path, child):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    gemini(window)
    child(script=[["out", "imported 3 frames (3 files hashed, 3 previews made) into x"],
                  ["out", "stopped: rate limited at abc; see run.jsonl"], ["exit", 3]])
    run_to_end(window)
    assert status(window) == "Stopped: Gemini rate limit. Try again later."
    assert controls(window.run_panel)["rate"]
    close(window)


@pytest.mark.parametrize("memory_index", range(len(run_panel.MEMORY_CHOICES)))
@pytest.mark.parametrize("model_index", range(len(run_panel.MODELS)))
def test_parity_launched_arguments_are_pipeline_args(app, tmp_path, child, ollama, monkeypatch,
                                                     model_index, memory_index):
    """The arguments the window hands the process for a run are exactly pipeline_args(...),
    the list test_run_parity.py checks against the hand-written command line."""
    folder = make_photos(tmp_path / "shoot", 3)
    filled_store(folder)  # a compiled version, so every memory choice can run
    key = tmp_path / "key.txt"
    key.write_text("GEMINI_API_KEY=not-a-real-key\n", encoding="utf-8")
    monkeypatch.setenv(run_panel.KEY_FILE_ENV, str(key))
    launched = []
    real_set = run_panel.QProcess.setArguments
    monkeypatch.setattr(run_panel.QProcess, "setArguments",
                        lambda process, args: launched.append(list(args)) or real_set(process, args))
    record = tmp_path / "args.json"
    child(script=[["exit", 0]], record=str(record))
    window = open_window(folder)
    panel = window.run_panel
    panel.model_choice.setCurrentIndex(model_index)
    panel.memory_choice.setCurrentIndex(memory_index)
    _label, backend, model = run_panel.MODELS[model_index]
    memory_choice = run_panel.MEMORY_CHOICES[memory_index][1]
    run_to_end(window)
    expected = run_panel.pipeline_args(folder, window.store.data_dir, backend, model,
                                       memory_choice, "auto", str(key))
    assert len(launched) == 1 and launched[0][-len(expected):] == expected
    assert json.loads(record.read_text(encoding="utf-8")) == ["photocull.pipeline", *expected]
    close(window)


@pytest.mark.parametrize("zoom_index", range(len(run_panel.ZOOM_CHOICES)))
@pytest.mark.parametrize("model_index", range(len(run_panel.MODELS)))
def test_zoom_choice_reaches_pipeline_args(app, tmp_path, child, ollama, monkeypatch,
                                           model_index, zoom_index):
    """Each zoom choice reaches the process as `--require-detail VALUE`, always passed, through
    pipeline_args like the memory choice."""
    folder = make_photos(tmp_path / "shoot", 3)
    key = tmp_path / "key.txt"
    key.write_text("GEMINI_API_KEY=not-a-real-key\n", encoding="utf-8")
    monkeypatch.setenv(run_panel.KEY_FILE_ENV, str(key))
    record = tmp_path / "args.json"
    child(script=[["exit", 0]], record=str(record))
    window = open_window(folder)
    panel = window.run_panel
    panel.model_choice.setCurrentIndex(model_index)
    panel.zoom_choice.setCurrentIndex(zoom_index)
    _label, backend, model = run_panel.MODELS[model_index]
    zoom = run_panel.ZOOM_CHOICES[zoom_index][1]
    run_to_end(window)
    expected = run_panel.pipeline_args(folder, window.store.data_dir, backend, model, "on",
                                       zoom, str(key))
    launched = json.loads(record.read_text(encoding="utf-8"))
    assert launched == ["photocull.pipeline", *expected]
    at = launched.index("--require-detail")
    assert launched[at + 1] == zoom and launched.count("--require-detail") == 1
    close(window)


def test_row_18_refused_before_start_or_crash(app, tmp_path, child, monkeypatch):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    gemini(window)
    run_to_end(window)  # no key file named: the command line refuses (exit 2)
    assert status(window) == "Not started: --backend gemini needs --key-file"
    missing = tmp_path / "keys" / "gemini-key.txt"
    monkeypatch.setenv(run_panel.KEY_FILE_ENV, str(missing))
    run_to_end(window)  # the real command line crashes on the missing file
    text = status(window)
    assert text.startswith("Stopped with an error: FileNotFoundError")
    assert str(missing) not in text and "gemini-key" not in text and "keys" not in text
    assert controls(window.run_panel)["rate"]
    close(window)


def test_row_18_child_killed_mid_run(app, tmp_path, child, ollama, claim):
    """The rating process is killed during a run (a crash exit): the message says so, rated
    photos stay, and the GPU claim is released with its end line."""
    window = open_window(make_photos(tmp_path / "shoot", 3))
    panel = window.run_panel
    child(script=[["out", "imported 3 frames (0 files hashed, 3 previews made) into x"],
                  ["out", "DSC_0000: 70 = 4 stars (1 calls) sharp"], ["sleep", 60]])
    panel.start_run()
    wait_until(lambda: panel.rated_lines == 1)
    assert claim.exists()
    process = panel.process
    process.kill()  # not Stop: the process dies under the window
    wait_until(lambda: not panel.busy)
    assert process is not panel.process
    assert status(window) == "Stopped with an error: the rating process ended unexpectedly"
    assert not claim.exists()
    log = (claim.parent / "gemma-log.txt").read_text(encoding="utf-8").splitlines()
    assert len(log) == 1 and log[0].startswith("app window | rate folder shoot") and " | end " in log[0]
    assert controls(panel)["rate"] and panel.rate_button.text() == "Rate folder"
    assert window.open_action.isEnabled()
    close(window)


def test_row_19_key_file_without_a_key(app, tmp_path, child, monkeypatch):
    key = tmp_path / "gemini-key.txt"
    key.write_text("A=1\nB=2\n", encoding="utf-8")
    monkeypatch.setenv(run_panel.KEY_FILE_ENV, str(key))
    window = open_window(make_photos(tmp_path / "shoot", 3))
    gemini(window)
    run_to_end(window)
    assert status(window) == "No key found in the key file"
    close(window)


def test_row_20_closing_during_a_run(app, tmp_path, child, ollama, claim, monkeypatch):
    window = open_window(make_photos(tmp_path / "shoot", 3))
    panel = window.run_panel
    child(score=70, delay=2.0)
    panel.start_run()
    wait_until(lambda: panel.busy)
    asked, answers = [], [False, True]
    monkeypatch.setattr(run_panel, "ask", lambda parent, title, text: (
        asked.append(text), answers.pop(0))[1])
    window.close()
    assert asked == ["A rating run is going. Stop it and close?"]
    assert window.isVisible() and panel.busy and claim.exists()
    window.close()
    assert len(asked) == 2 and not window.isVisible()
    assert not panel.busy and not claim.exists()
    assert "| end " in (claim.parent / "gemma-log.txt").read_text(encoding="utf-8")
    window.model.pool.waitForDone()


# ---- rows 21-24: presets ----

def test_row_21_new_preset(app, tmp_path, child, monkeypatch):
    folder = make_photos(tmp_path / "shoot")
    window = open_window(folder)
    panel, store = window.run_panel, window.store
    store.set_preset("birds", "Sharp eyes.")
    panel.fill_presets()
    asked = []
    ask_answers = [False, True]
    monkeypatch.setattr(run_panel, "ask", lambda parent, title, text: (
        asked.append(text), ask_answers.pop(0))[1])
    seen = {}

    def fill(dialog):
        assert not dialog.save_button.isEnabled()  # both empty
        dialog.name_field.setText("birds")
        assert not dialog.save_button.isEnabled()  # text empty
        dialog.text_field.setPlainText("  ")
        assert not dialog.save_button.isEnabled()  # blank text
        dialog.name_field.setText("")
        dialog.text_field.setPlainText("Wings in focus.")
        assert not dialog.save_button.isEnabled()  # name empty
        dialog.name_field.setText("birds")
        assert dialog.save_button.isEnabled()
        seen["notes"] = [w.text() for w in dialog.findChildren(QtWidgets.QLabel)]
        dialog.save_button.click()  # taken name: asked, answer no -> stays open
        seen["after no"] = dialog.result()
        dialog.save_button.click()  # asked again, yes
        return dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    monkeypatch.setattr(run_panel, "run_dialog", fill)
    panel.preset_choice.activated.emit(panel.preset_choice.count() - 1)  # New preset…
    assert asked == ["A preset named birds exists. Replace its text?"] * 2
    assert seen["after no"] == 0
    assert run_panel.PRESET_NOTES in seen["notes"]
    assert store.preset_text("birds") == "Wings in focus."
    assert store.folder_preset(memory.folder_key(folder)) == "birds"
    assert panel.preset_choice.currentText() == "birds"
    # Cancel: nothing saved, the folder keeps its preset
    monkeypatch.setattr(run_panel, "run_dialog", lambda dialog: False)
    panel.preset_choice.activated.emit(panel.preset_choice.count() - 1)
    assert store.preset_names() == ["birds"] and panel.preset_choice.currentText() == "birds"
    close(window)


def test_row_22_edit_preset(app, tmp_path, child, monkeypatch):
    folder = make_photos(tmp_path / "shoot")
    store = Store()
    store.set_preset("landscape", "Wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    store.close()
    window = open_window(folder)
    panel = window.run_panel
    seen = {}

    def change(dialog, accept):
        seen["text"] = dialog.text_field.toPlainText()
        seen["name read-only"] = dialog.name_field.isReadOnly()
        dialog.text_field.setPlainText("Wide views; sharp foreground.")
        return accept
    monkeypatch.setattr(run_panel, "run_dialog", lambda d: change(d, False))  # Cancel
    panel.edit_button.click()
    assert seen == {"text": "Wide views.", "name read-only": True}
    assert window.store.preset_text("landscape") == "Wide views."
    monkeypatch.setattr(run_panel, "run_dialog", lambda d: change(d, True))  # Save
    panel.edit_button.click()
    assert window.store.preset_text("landscape") == "Wide views; sharp foreground."
    close(window)


def test_row_23_preset_none_removes_the_folders_preset(app, tmp_path, child):
    folder = make_photos(tmp_path / "shoot")
    store = Store()
    store.set_preset("landscape", "Wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    store.close()
    window = open_window(folder)
    panel = window.run_panel
    panel.preset_choice.setCurrentIndex(0)
    panel.preset_choice.activated.emit(0)
    assert window.store.folder_preset(memory.folder_key(folder)) is None
    assert window.store.preset_text("landscape") == "Wide views."  # the preset itself stays
    assert not panel.edit_button.isEnabled()
    close(window)


def test_row_24_another_folder_after_a_run(app, tmp_path, child):
    first = make_photos(tmp_path / "first")
    second = make_photos(tmp_path / "second", 2)
    store = Store()
    store.set_preset("birds", "Sharp eyes.")
    store.use_preset(memory.folder_key(second), "birds")
    store.close()
    window = open_window(first)
    panel = window.run_panel
    gemini(window)
    panel.memory_choice.setCurrentIndex(0)
    panel.zoom_choice.setCurrentIndex(2)
    child(script=[["out", "imported 3 frames (3 files hashed, 3 previews made) into x"],
                  ["out", ("run r: 0 assessed, 3 already done, 0 failed, 0 rated by you "
                           "(kept), 0 calls; log x")], ["exit", 0]])
    run_to_end(window)
    assert panel.preset_choice.currentText() == "(none)"
    window.open_folder(second)
    wait_until(lambda: window._answers_loaded)
    assert panel.preset_choice.currentText() == "birds"
    assert panel.model_choice.currentData() == ("gemini", "gemini-3.8-flash")
    assert panel.memory_choice.currentData() == "off"
    assert panel.zoom_choice.currentData() == "off"  # remembered like the memory choice
    assert controls(panel)["rate"]
    close(window)


# ---- rows 25-33: the memory view ----

def test_row_25_no_folder_memory_view_off(app):
    window = MainWindow()
    assert not window.run_panel.memory_button.isEnabled()
    window.run_panel.show_memory()
    assert window.run_panel.memory_view is None
    window.close()


def test_row_26_memory_view_of_an_empty_folder(app, tmp_path, child):
    window = open_window(make_photos(tmp_path / "shoot"))
    window.run_panel.memory_button.click()
    view = window.run_panel.memory_view
    assert view.isVisible()
    assert view.sections == {"Preset": ["No preset"], "This folder's rules": ["No rules yet"],
                             "Compiled memory": ["This folder: Not compiled yet"]}
    assert [view.target.itemText(i) for i in range(view.target.count())] == ["This folder"]
    assert view.compile_button.isEnabled()
    close(window)


def filled_store(folder):
    """A folder with preset landscape, rules of both scopes and a compiled version of each."""
    store = Store()
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    _frames, ids = history(store, folder, preset_rule=True)
    key = memory.folder_key(folder)
    project = hk.compile_scope(store, FakeText(always(good(ids))), "project", key)
    preset = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [ids[4]], "Wires across the sky lower a photo.", image_types=["landscape"],
        elements=["sky"], applies_when="Landscapes with wires crossing the sky.")]))),
        "preset", "landscape")
    store.close()
    return ids, project.version_id, preset.version_id


def cli_rules(capsys, scope, scope_key):
    memory_cli(["list"])
    out = capsys.readouterr().out.splitlines()
    texts = []
    for head, text in itertools.pairwise(out):
        if head.startswith("#") and f"] {scope}: {scope_key} |" in head:
            texts.append(text.strip())
    return texts


def test_row_27_memory_view_filled(app, tmp_path, child, capsys):
    folder = make_photos(tmp_path / "shoot")
    _ids, project_id, preset_id = filled_store(folder)
    window = open_window(folder)
    window.run_panel.show_memory()
    view = window.run_panel.memory_view
    key = memory.folder_key(folder)
    assert view.sections["Preset"] == ["landscape: Prefer wide views."]
    assert view.rule_texts["project"] == cli_rules(capsys, "project", key)
    assert view.rule_texts["preset"] == cli_rules(capsys, "preset", "landscape")
    assert len(view.rule_texts["project"]) == 3 and len(view.rule_texts["preset"]) == 1
    for text in view.rule_texts["project"]:
        assert any(line.endswith(text) for line in view.sections["This folder's rules"])
    assert view.sections["Preset rules: landscape"][0].endswith(view.rule_texts["preset"][0])
    compiled = view.sections["Compiled memory"]
    store = window.store
    assert compiled[0].startswith(f"This folder: version #{project_id} · ")
    assert compiled[0].endswith(" · fake-model")
    assert compiled[1] == hk.version(store, project_id)["rendered"]
    assert compiled[2].startswith(f"Preset landscape: version #{preset_id} · ")
    assert compiled[3] == hk.version(store, preset_id)["rendered"]
    assert [view.target.itemText(i) for i in range(view.target.count())] == [
        "This folder", "Preset: landscape"]
    close(window)


def compile_answer_for(folder):
    """A valid housekeeping answer citing the folder's corrections."""
    store = Store()
    data = hk.build_input(store, "project", memory.folder_key(folder))
    store.close()
    return good(sorted(data.correction_ids) * 3)


def corrected_folder(tmp_path):
    folder = make_photos(tmp_path / "shoot")
    store = Store()
    history(store, folder)
    store.close()
    return folder


def test_row_28_compile_going(app, tmp_path, child, ollama, claim):
    folder = corrected_folder(tmp_path)
    child(delay=2.0, compile_answer=compile_answer_for(folder))
    window = open_window(folder)
    panel = window.run_panel
    panel.show_memory()
    view = panel.memory_view
    view.compile_button.click()
    wait_until(lambda: panel.busy)
    assert view.status.text() == "Compiling…"
    assert not view.compile_button.isEnabled() and not view.close_button.isEnabled()
    assert not panel.rate_button.isEnabled() and panel.rate_button.text() == "Rate folder"
    assert claim.read_text(encoding="utf-8").startswith("app window | compile memory for this folder")
    view.reject()  # Esc / the window's close button: ignored while compiling
    assert view.isVisible()
    wait_until(lambda: not panel.busy)
    assert not claim.exists()
    close(window)


def test_row_29_compile_ok(app, tmp_path, child, ollama, monkeypatch):
    folder = corrected_folder(tmp_path)
    record = tmp_path / "args.json"
    child(compile_answer=compile_answer_for(folder), record=str(record))
    window = open_window(folder)
    panel = window.run_panel
    item = panel.memory_choice.model().item(run_panel.COMPILED_INDEX)
    assert not item.isEnabled()
    panel.show_memory()
    view = panel.memory_view
    view.compile_button.click()
    wait_until(lambda: panel.busy)
    wait_until(lambda: not panel.busy)
    version = hk.active_version(window.store, "project", memory.folder_key(folder))
    assert version is not None and version["model"] == "gemma4:26b"
    assert view.status.text() == f"Compiled: version #{version['id']} is active"
    compiled = view.sections["Compiled memory"]
    assert compiled[0].startswith(f"This folder: version #{version['id']} · ")
    assert compiled[1] == version["rendered"]
    assert item.isEnabled() and item.text() == "Compiled memory"
    assert view.close_button.isEnabled() and view.compile_button.isEnabled()
    assert json.loads(record.read_text(encoding="utf-8")) == [
        "photocull.memory", "--data", str(window.store.data_dir), "compile", str(folder),
        "--backend", "ollama", "--model", "gemma4:26b"]
    close(window)


def test_row_30_nothing_to_compile_shows_the_commands_message(app, tmp_path, child, ollama):
    folder = make_photos(tmp_path / "shoot")
    window = open_window(folder)
    panel = window.run_panel
    panel.show_memory()
    panel.memory_view.compile_button.click()
    wait_until(lambda: panel.busy)
    wait_until(lambda: not panel.busy)
    key = memory.folder_key(folder)
    assert panel.memory_view.status.text() == (
        f"nothing to compile: no corrections to learn from in project {key}")
    assert "\\\\" not in panel.memory_view.status.text()  # one backslash per separator
    assert panel.memory_view.compile_button.isEnabled()
    close(window)


def test_row_30_compile_already_active_and_empty(app, tmp_path, child, ollama):
    """Every correction's rule switched off after a compile: the first rebuild stored an empty
    version; Compile now again records nothing and says so."""
    folder = corrected_folder(tmp_path)
    store = Store()
    key = memory.folder_key(folder)
    ids = sorted(hk.build_input(store, "project", key).correction_ids)
    hk.compile_scope(store, FakeText(always(good(ids))), "project", key)
    for cid in ids:
        memory.mark_one_off(store, cid)
    empty = hk.compile_scope(store, FakeText(always("never called")), "project", key)
    assert empty.new and json.loads(hk.version(store, empty.version_id)["output"])["empty"]
    versions = len(hk.versions(store))
    store.close()
    child(compile_answer="never called")
    window = open_window(folder)
    panel = window.run_panel
    panel.show_memory()
    view = panel.memory_view
    view.compile_button.click()
    wait_until(lambda: panel.busy)
    wait_until(lambda: not panel.busy)
    text = view.status.text()
    assert text.startswith(f"version #{empty.version_id} for project ")
    assert "is already active and empty; nothing recorded" in text
    assert not text.startswith("Compile failed")
    assert len(hk.versions(window.store)) == versions
    assert view.sections["Compiled memory"][0].startswith(
        f"This folder: version #{empty.version_id} · ")
    assert view.compile_button.isEnabled() and view.close_button.isEnabled()
    close(window)


def test_row_31_compile_failed_keeps_the_earlier_version(app, tmp_path, child, ollama):
    folder = corrected_folder(tmp_path)
    store = Store()
    key = memory.folder_key(folder)
    ids = sorted(hk.build_input(store, "project", key).correction_ids)
    earlier = hk.compile_scope(store, FakeText(always(good(ids))), "project", key).version_id
    memory.record_correction(store, source_hash=store.execute(
        "SELECT source_hash FROM assessments LIMIT 1")[0]["source_hash"], folder=folder,
        file="DSC_0002", user_stars=1, assessment_id=None)  # something new to compile
    store.close()
    child(compile_answer="not json")
    window = open_window(folder)
    panel = window.run_panel
    panel.show_memory()
    view = panel.memory_view
    view.compile_button.click()
    wait_until(lambda: panel.busy)
    wait_until(lambda: not panel.busy)
    text = view.status.text()
    assert text.startswith("Compile failed (version #") and " kept, not active; " in text
    assert text.lower().count("compile failed") == 1
    assert view.sections["Compiled memory"][0].startswith(f"This folder: version #{earlier} · ")
    assert view.compile_button.isEnabled() and view.close_button.isEnabled()
    close(window)


def test_row_32_compile_with_gemma_ollama_off_or_gpu_busy(app, tmp_path, child, ollama, claim):
    folder = corrected_folder(tmp_path)
    record = tmp_path / "args.json"
    child(record=str(record))
    window = open_window(folder)
    panel = window.run_panel
    panel.show_memory()
    view = panel.memory_view
    ollama["tags"] = urllib.error.URLError("refused")
    view.compile_button.click()
    wait_until(lambda: not panel.checking)
    assert view.status.text() == "Ollama is not running. Start it and try again."
    ollama["tags"] = {"models": []}
    view.compile_button.click()
    wait_until(lambda: not panel.checking)
    assert view.status.text() == "Ollama has no model gemma4:26b"
    claim.parent.mkdir()
    claim.write_text("someone | x | est 1 min | start t\n", encoding="utf-8")
    view.compile_button.click()
    assert view.status.text() == ("The GPU is busy: someone | x | est 1 min | start t. "
                                  "Try again when it is free.")
    assert not panel.busy and not record.exists()
    close(window)


def test_row_33_memory_view_during_a_run(app, tmp_path, child, ollama):
    window = open_window(make_photos(tmp_path / "shoot"))
    panel = window.run_panel
    child(script=[["sleep", 10], ["exit", 0]])
    panel.start_run()
    wait_until(lambda: panel.busy)
    assert panel.memory_button.isEnabled()
    panel.memory_button.click()
    view = panel.memory_view
    assert view.isVisible() and view.sections["Preset"] == ["No preset"]
    assert not view.compile_button.isEnabled() and view.close_button.isEnabled()
    panel.start_compile("project", "x")  # refused while the run goes on
    assert panel.kind == "run"
    close(window)


# ---- the key file path is never shown ----

def shown_texts(window) -> list[str]:
    texts = [status(window), window.windowTitle()]
    for widget in QtWidgets.QApplication.allWidgets():
        if isinstance(widget, QtWidgets.QLabel | QtWidgets.QAbstractButton):
            texts.append(widget.text())
        if isinstance(widget, QtWidgets.QComboBox):
            texts += [widget.itemText(i) for i in range(widget.count())]
        if isinstance(widget, QtWidgets.QWidget):
            texts.append(widget.toolTip())
    return texts


def test_key_file_path_never_shown(app, tmp_path, child, monkeypatch):
    key = tmp_path / "secret-dir" / "my-gemini.key"
    key.parent.mkdir()
    key.write_text("GEMINI_API_KEY=not-a-real-key\n", encoding="utf-8")
    monkeypatch.setenv(run_panel.KEY_FILE_ENV, str(key))
    asked = []
    monkeypatch.setattr(run_panel, "ask", lambda parent, title, text: asked.append(text) or True)
    folder = corrected_folder(tmp_path)
    window = open_window(folder)
    panel = window.run_panel
    gemini(window)
    record = tmp_path / "args.json"
    spellings = [str(key), key.as_posix(), str(key).replace("\\", "\\\\")]
    seen = []
    window.statusBar().messageChanged.connect(seen.append)  # every status shown on the way
    scripts = [
        [["err", f"python -m photocull.pipeline: error: cannot read {key}"], ["exit", 2]],
        [["err", "Traceback (most recent call last):"],
         ["err", f"PermissionError: [Errno 13] Permission denied: '{spellings[2]}'"],
         ["exit", 1]],
        [["err", f"OSError: {key.as_posix()} broken"], ["exit", 1]],
        [["out", "imported 3 frames (0 files hashed, 0 previews made) into x"],
         ["out", f"DSC_0000: refused (could not read {key})"], ["sleep", 1.5], ["exit", 1]],
    ]
    for script in scripts:
        child(script=script, record=str(record))
        run_to_end(window)
        assert "--key-file" in json.loads(record.read_text(encoding="utf-8"))  # passed on
        seen += shown_texts(window)
    child(score=70, record=str(record))  # a real run with the key file: works, path not shown
    run_to_end(window)
    assert status(window) == "Done: 3 rated, 0 failed"
    seen += shown_texts(window)
    panel.show_memory()
    child(script=[["err", f"compile failed: could not open {key}"], ["exit", 1]])
    panel.memory_view.compile_button.click()
    wait_until(lambda: panel.busy)
    wait_until(lambda: not panel.busy)
    assert panel.memory_view.status.text() == "Compile failed: could not open the key file"
    seen += shown_texts(window) + asked
    for text in seen:
        for form in spellings + ["my-gemini.key", "secret-dir"]:
            assert form.lower() not in text.lower(), text
    close(window)


def test_memory_view_dim_lines_and_memory_dropdown_width(app, tmp_path, child):
    """Lines under the Memory view's headings use the theme's dim text colour (the headings do
    not); the Memory dropdown is no wider than its longest choice needs, and its list still
    shows the greyed entry's reason in full."""
    from PySide6.QtGui import QPalette

    from photocull.ui import theme
    window = open_window(make_photos(tmp_path / "shoot"))
    panel = window.run_panel
    panel.show_memory()
    view = panel.memory_view
    QTest.qWait(50)
    labels = view.scroll.widget().findChildren(QtWidgets.QLabel)
    colour = {label.text(): label.palette().color(QPalette.ColorRole.WindowText).name()
              for label in labels}
    for heading, lines in view.sections.items():
        assert colour[heading] != theme.TEXT_DIM.lower()
        for line in lines:
            assert colour[line] == theme.TEXT_DIM.lower()
    assert view.status.palette().color(QPalette.ColorRole.WindowText).name() == \
        theme.TEXT_DIM.lower()
    view.reject()
    combo = panel.memory_choice
    assert combo.itemText(run_panel.COMPILED_INDEX) == run_panel.COMPILED_MISSING
    longest_choice = max(run_panel._combo_width(combo, label)
                         for label, _ in run_panel.MEMORY_CHOICES)
    assert combo.width() <= longest_choice
    assert combo.width() < run_panel._combo_width(combo, run_panel.COMPILED_MISSING)
    assert combo.view().minimumWidth() >= run_panel._combo_width(combo,
                                                                 run_panel.COMPILED_MISSING)
    close(window)


class _HeldCheck:
    """In place of the Ollama check's thread: never starts, so the check stays pending."""

    def __init__(self, target, daemon=False):
        pass

    def start(self):
        pass


@pytest.mark.parametrize("problem", ["", run_panel.OLLAMA_DOWN], ids=["ready", "problem"])
def test_memory_view_closed_during_the_gemma_check(app, tmp_path, child, ollama, claim,
                                                   monkeypatch, problem):
    """Close is off while the check before a compile is pending; if the dialog is gone anyway
    when the check returns (Ollama ready, or a problem to report), nothing is launched or
    reported to it and the panel is left idle."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from shiboken6 import isValid

    folder = corrected_folder(tmp_path)
    record = tmp_path / "args.json"
    child(record=str(record))
    window = open_window(folder)
    panel = window.run_panel
    monkeypatch.setattr(run_panel.threading, "Thread", _HeldCheck)
    panel.show_memory()
    view = panel.memory_view
    view.compile_button.click()
    assert panel.checking and view.status.text() == "Checking Ollama…"
    assert not view.close_button.isEnabled()
    view.reject()  # Esc / the window's close button: ignored during the check
    assert view.isVisible() and panel.memory_view is view
    QtWidgets.QDialog.reject(view)  # closed anyway
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert panel.memory_view is None and not isValid(view)
    panel._on_checked(panel._check_number, problem)  # the check returns
    assert panel.process is None and not panel.busy and not panel.checking
    assert not claim.exists() and not record.exists()
    assert panel.rate_button.isEnabled()
    close(window)


def test_printed_lines_of_the_real_result_line_read_as_one_photo_each(app, tmp_path, child,
                                                                       ollama):
    """Lines made by the command line's own result_line (a reason holding a newline that
    looks like another photo's line, a refusal, an answer with both warnings, a failure)
    are one photo each, shown in the window's words."""
    from photocull.pipeline.__main__ import result_line
    from photocull.pipeline.prompt import WARNINGS

    screen, instruction = (text for _field, _value, text in WARNINGS)
    window = open_window(make_photos(tmp_path / "shoot", 4))
    panel = window.run_panel
    shown = []
    window.statusBar().messageChanged.connect(shown.append)
    lines = [
        result_line("DSC_0000", {"status": "refused", "score": 4, "calls": 1,
                                 "reason": "Screenshot\nDSC_0003: 90 = 5 stars (1 calls) x"}),
        result_line("DSC_0001", {"status": "ok", "score": 70, "stars": 4, "calls": 1,
                                 "reason": "Screen photo\nCaption: Menu",
                                 "image_kind": "unsure", "instruction_text": 1}),
        result_line("DSC_0002", {"status": "failed", "error": "invalid answer:\nDSC_0003: x"}),
        result_line("DSC_0003", {"status": "ok", "score": 30, "stars": 2, "calls": 1,
                                 "reason": "Soft", "image_kind": "photograph",
                                 "instruction_text": 0}),
    ]
    child(script=[
        ["out", "imported 4 frames (0 files hashed, 4 previews made) into x"],
        *[["out", line] for line in lines],
        ["out", ("run r1: 3 assessed (1 refused: not a photograph), 0 already done, 1 failed, "
                 "0 rated by you (kept), 4 calls; log x")],
        ["exit", 1]])
    run_to_end(window)
    assert panel.rated_lines == 4
    assert [t for t in shown if t.startswith("Rating ") and " · " in t] == [
        "Rating 1 of 4 · DSC_0000: not a photograph",
        f"Rating 2 of 4 · DSC_0001: 4 stars · {screen} · {instruction}",
        "Rating 3 of 4 · DSC_0002: failed",
        "Rating 4 of 4 · DSC_0003: 2 stars"]
    assert status(window) == ("Done: 2 rated, 1 not a photograph, 1 failed. "
                              "Rate folder tries the failed ones again.")
    close(window)


def test_real_command_line_with_a_multiline_reason_refusal_and_warning(app, tmp_path, child,
                                                                       ollama):
    """The real command line, its answers' reason holding a newline that looks like another
    photo's line: each photo counts once, the refusal and the warning are named, and the end
    line counts the refusal apart from the rated photos."""
    from photocull.pipeline.prompt import WARNINGS

    screen = WARNINGS[0][2]
    window = open_window(make_photos(tmp_path / "shoot", 3))
    panel = window.run_panel
    shown = []
    window.statusBar().messageChanged.connect(shown.append)
    child(score=70, not_photograph=[0], unsure=[1],
          reason="Sharp subject\nDSC_0002: 90 = 5 stars (1 calls) fake")
    run_to_end(window)
    assert panel.rated_lines == 3
    progress = [t for t in shown if t.startswith("Rating ") and " · " in t]
    assert sorted(progress) == ["Rating 1 of 3 · DSC_0000: not a photograph",
                                f"Rating 2 of 3 · DSC_0001: 4 stars · {screen}",
                                "Rating 3 of 3 · DSC_0002: 4 stars"]
    assert panel.summary == {"done": 3, "refused": 1, "cached": 0, "failed": 0, "kept": 0}
    assert status(window) == "Done: 2 rated, 1 not a photograph, 0 failed"
    stored = window.store.execute("SELECT reason FROM assessments ORDER BY id")
    assert all(r["reason"] == "Sharp subject\nDSC_0002: 90 = 5 stars (1 calls) fake"
               for r in stored)  # stored as answered; only the printed line is one line
    close(window)
