"""The command line the window builds sends exactly what the hand-written command line sends:
byte-identical request bodies and the same cache keys, for each model and memory choice."""
import json
import re
import shutil

import pytest

pytest.importorskip("PySide6.QtWidgets")

from photocull.memory import housekeeping as hk
from photocull.memory import rules as memory
from photocull.pipeline import __main__ as pipeline_main
from photocull.pipeline import backends
from photocull.store.db import Store
from photocull.ui.run_panel import MEMORY_CHOICES, MODELS, pipeline_args
from test_housekeeping import FakeText, a_rule, always, answer, good, history
from test_run_panel import make_photos


def fake_http(sent):
    def send(url, body, headers, timeout=300):
        data = json.dumps(body)  # what http_json puts on the wire
        sent.append((url, data.encode()))
        image_id = re.findall(r"Image ID: ([A-Za-z0-9_-]+)", data)[-1]
        text = json.dumps({"image_id": image_id, "image_kind": "photograph",
                           "instruction_text": False, "score": 70, "reason": "sharp subject",
                           "uncertain": False, "detail_request": None})
        if "11434" in url:
            return 200, json.dumps({"message": {"content": text}, "done_reason": "stop"}), {}
        return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]},
                                                "finishReason": "STOP"}]}), {}
    return send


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

    window = run(pipeline_args(folder, window_data, backend, model, memory_choice,
                               str(key_file)), window_data)
    monkeypatch.setenv("PHOTOCULL_DATA", str(hand_data))
    hand_written = [str(folder), "--backend", backend, "--model", model, "--memory",
                    memory_choice] + (["--key-file", str(key_file)] if backend == "gemini" else [])
    hand = run(hand_written, hand_data)

    assert len(window[0]) == 3 and len(window[1]) == 3
    assert window[0] == hand[0]  # same URLs, byte-identical bodies, same order
    assert window[1] == hand[1]  # same cache keys
    bodies = b"".join(body for _url, body in window[0]).decode()
    assert (rendered.splitlines()[0] in bodies) == (memory_choice == "compiled")
    assert (rule in bodies) == (memory_choice == "on")
    assert "Prefer wide views." in bodies  # the folder's preset, saved, not passed
