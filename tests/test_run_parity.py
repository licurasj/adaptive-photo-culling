"""The command line the window builds sends exactly what the hand-written command line sends:
byte-identical request bodies and the same cache keys, for each model and memory choice, and
for each model and zoom choice (auto compared with the command line given no zoom option)."""
import json
import re
import shutil

import pytest

pytest.importorskip("PySide6.QtWidgets")

from photocull.memory import housekeeping as hk
from photocull.memory import rules as memory
from photocull.pipeline import __main__ as pipeline_main
from photocull.pipeline import backends
from photocull.pipeline.prompt import ZOOM_TEXT
from photocull.store.db import Store
from photocull.ui.run_panel import MEMORY_CHOICES, MODELS, ZOOM_CHOICES, pipeline_args
from test_housekeeping import FakeText, a_rule, always, answer, good, history
from test_run_panel import make_photos

ZOOM_MARK = ZOOM_TEXT.splitlines()[0]  # only the zoom's first look carries the zoom text
AREA = {"region": [200, 200, 700, 700], "why": "check the subject's focus"}


def fake_http(sent):
    def send(url, body, headers, timeout=300):
        data = json.dumps(body)  # what http_json puts on the wire
        sent.append((url, data.encode()))
        image_id = re.findall(r"Image ID: ([A-Za-z0-9_-]+)", data)[-1]
        area = AREA if ZOOM_MARK in body_text(body) else None
        text = json.dumps({"image_id": image_id, "image_kind": "photograph",
                           "instruction_text": False, "score": 70, "reason": "sharp subject",
                           "uncertain": False, "detail_request": area})
        if "11434" in url:
            return 200, json.dumps({"message": {"content": text}, "done_reason": "stop"}), {}
        return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]},
                                                "finishReason": "STOP"}]}), {}
    return send


def body_text(body) -> str:
    """Every string in a request body, joined (the system text is one of them)."""
    if isinstance(body, dict):
        return "\n".join(body_text(v) for v in body.values())
    if isinstance(body, list):
        return "\n".join(body_text(v) for v in body)
    return body if isinstance(body, str) else ""


def set_up(data_dir, folder):
    """Preset, rules of both scopes and an active compiled version of each."""
    store = Store(data_dir)
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    _frames, ids = history(store, folder, preset_rule=True)
    key = memory.folder_key(folder)
    project = hk.compile_scope(store, FakeText(always(good(ids))), "project", key)
    hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [ids[4]], "Wires across the sky lower a photo.", image_types=["landscape"],
        elements=["sky"], applies_when="Landscapes with wires crossing the sky.")]))),
        "preset", "landscape")
    rendered = hk.version(store, project.version_id)["rendered"]
    rule = memory.active_rules(store, key, "landscape")[0]["text"]
    store.close()
    return rendered, rule


@pytest.mark.parametrize("memory_choice", [value for _label, value in MEMORY_CHOICES])
@pytest.mark.parametrize("model_choice", MODELS, ids=[m[1] for m in MODELS])
def test_window_command_line_sends_what_the_hand_written_one_sends(
        tmp_path, monkeypatch, model_choice, memory_choice):
    _label, backend, model = model_choice
    folder = make_photos(tmp_path / "shoot", 3)
    template = tmp_path / "template"
    rendered, rule = set_up(template, folder)
    key_file = tmp_path / "key.txt"
    key_file.write_text("GEMINI_API_KEY=not-a-real-key\n", encoding="utf-8")
    window_data, hand_data = tmp_path / "window", tmp_path / "hand"
    shutil.copytree(template, window_data)
    shutil.copytree(template, hand_data)

    def run(argv, data_dir):
        sent = []
        monkeypatch.setattr(backends, "http_json", fake_http(sent))
        assert pipeline_main.main(argv) == 0
        store = Store(data_dir)
        keys = [r["cache_key"] for r in store.execute(
            "SELECT cache_key FROM assessments WHERE backend=? ORDER BY id", (backend,))]
        store.close()
        return sent, keys

    window = run(pipeline_args(folder, window_data, backend, model, memory_choice, "off",
                               str(key_file)), window_data)
    monkeypatch.setenv("PHOTOCULL_DATA", str(hand_data))
    hand_written = [str(folder), "--backend", backend, "--model", model, "--memory",
                    memory_choice, "--require-detail", "off"] + (
                        ["--key-file", str(key_file)] if backend == "gemini" else [])
    hand = run(hand_written, hand_data)

    assert len(window[0]) == 3 and len(window[1]) == 3
    assert window[0] == hand[0]  # same URLs, byte-identical bodies, same order
    assert window[1] == hand[1]  # same cache keys
    bodies = b"".join(body for _url, body in window[0]).decode()
    assert (rendered.splitlines()[0] in bodies) == (memory_choice == "compiled")
    assert (rule in bodies) == (memory_choice == "on")
    assert "Prefer wide views." in bodies  # the folder's preset, saved, not passed


@pytest.mark.parametrize("zoom_choice", [value for _label, value in ZOOM_CHOICES])
@pytest.mark.parametrize("model_choice", MODELS, ids=[m[1] for m in MODELS])
def test_window_zoom_choice_sends_what_the_command_line_sends(
        tmp_path, monkeypatch, model_choice, zoom_choice):
    """The window always passes its zoom choice. Auto must behave as the command line with no
    zoom option (on for Gemini, off for Gemma); on and off as the same option by hand."""
    _label, backend, model = model_choice
    folder = make_photos(tmp_path / "shoot", 3)
    template = tmp_path / "template"
    set_up(template, folder)
    key_file = tmp_path / "key.txt"
    key_file.write_text("GEMINI_API_KEY=not-a-real-key\n", encoding="utf-8")
    window_data, hand_data = tmp_path / "window", tmp_path / "hand"
    shutil.copytree(template, window_data)
    shutil.copytree(template, hand_data)

    def run(argv, data_dir):
        sent = []
        monkeypatch.setattr(backends, "http_json", fake_http(sent))
        assert pipeline_main.main(argv) == 0
        store = Store(data_dir)
        keys = [r["cache_key"] for r in store.execute(
            "SELECT cache_key FROM assessments WHERE backend=? ORDER BY id", (backend,))]
        store.close()
        return sent, keys

    window_args = pipeline_args(folder, window_data, backend, model, "on", zoom_choice,
                                str(key_file))
    assert window_args[window_args.index("--require-detail") + 1] == zoom_choice
    window = run(window_args, window_data)
    monkeypatch.setenv("PHOTOCULL_DATA", str(hand_data))
    hand_written = [str(folder), "--backend", backend, "--model", model, "--memory", "on"]
    if zoom_choice != "auto":
        hand_written += ["--require-detail", zoom_choice]
    if backend == "gemini":
        hand_written += ["--key-file", str(key_file)]
    hand = run(hand_written, hand_data)

    zoom_on = zoom_choice == "on" or (zoom_choice == "auto" and backend == "gemini")
    assert len(window[0]) == (6 if zoom_on else 3)  # first look and zoomed look per photo
    assert len(window[1]) == 3
    assert window[0] == hand[0]  # same URLs, byte-identical bodies, same order
    assert window[1] == hand[1]  # same cache keys
    bodies = b"".join(body for _url, body in window[0]).decode()
    assert (json.dumps(ZOOM_MARK)[1:-1] in bodies) == zoom_on
