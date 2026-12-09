"""Memory housekeeping (T-19): a text-only role compiles a scope's corrections into rules.

Fake backend only: no network and no model calls.
"""
import hashlib
import json

import pytest

from conftest import make_jpeg
from photocull.imaging.prepare import PREVIEW_SETTINGS, settings_key
from photocull.memory import housekeeping as hk
from photocull.memory import rules as memory
from photocull.memory.__main__ import main as memory_cli
from photocull.pipeline import __main__ as pipeline_main
from photocull.pipeline import backends
from photocull.pipeline.backends import Gemini, Ollama, Reply
from photocull.pipeline.prompt import CRITERIA_TEXT, PROMPT_SHA
from test_memory import correct, make_folder, run
from test_pipeline import FakeBackend, ok


@pytest.fixture
def store(tmp_path):
    from photocull.store.db import Store
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


@pytest.fixture
def folder(tmp_path):
    return make_folder(tmp_path, "shoot")


class FakeText(Ollama):
    """Ollama request format, scripted text answers; records every body sent."""
    name = "fake"

    def __init__(self, answers):
        super().__init__("fake-model")
        # callable(body, n) -> (status, answer text) or (status, answer text, extra), extra
        # holding "stop" (the stop reason) and/or "usage"
        self.answers = answers
        self.sent = []
        self.timeouts = []

    def send(self, body, timeout=300):
        self.sent.append(json.loads(json.dumps(body)))
        self.timeouts.append(timeout)
        status, answer, *extra = self.answers(body, len(self.sent))
        extra = extra[0] if extra else {}
        reply = Reply(body, status, json.dumps({"message": {"content": answer}}), {}, answer,
                      extra.get("usage", {"eval_count": 1}), served_model=self.model)
        reply.stop = extra.get("stop", "stop")
        return reply


class FakeGeminiText(Gemini):
    """Gemini request format (no key), scripted text answers."""
    name = "fake"

    def __init__(self, answers):
        self.model, self.settings = "fake-model", {"temperature": 0}
        self.answers, self.sent = answers, []

    def send(self, body, timeout=300):
        self.sent.append(json.loads(json.dumps(body)))
        status, answer = self.answers(body, len(self.sent))
        reply = Reply(body, status, "{}", {}, answer, {}, served_model=self.model)
        reply.stop = "STOP"
        return reply


def answer(rules=None, notes=None, changes=None):
    return json.dumps({"rules": rules or [], "notes": notes or [], "changes": changes or []})


def a_rule(ids, statement="Shadows that are too dark to read lower a photo.", kind="penalty",
           image_types=("landscape",), elements=("exposure", "fog or haze"),
           applies_when="Foggy landscapes whose shadows are too dark to read."):
    return {"statement": statement, "kind": kind, "image_types": list(image_types),
            "elements": list(elements), "applies_when": applies_when,
            "correction_ids": list(ids)}


def good(ids):
    return answer(
        rules=[a_rule(ids[:3]),
               a_rule([ids[1]], "Soft light in fog raises a photo.", "preference", ["any"],
                      ["light"], "Scenes with soft fog light.")],
        notes=[{"correction_ids": [ids[0]], "text": "NOTE-ONLY the left tree is too dark"}],
        changes=[{"action": "conflict", "correction_ids": ids[:3],
                  "why": "3 to 4 to 3: settled on too dark"}])


def always(text, status=200):
    return lambda body, n: (status, text)


def history(store, folder, preset_rule=False):
    """Model 70 (4 stars). Photo 0 moves 3 -> 4 -> 3 with reasons; photo 1 changed without a
    reason; photo 2 (optional) has a preset rule."""
    frames, _, _ = run(store, folder)
    a, _ = correct(store, folder, frames[0], 3, "Too dark in the shadows")
    b, _ = correct(store, folder, frames[0], 4, "The dark mood suits the fog")
    c, _ = correct(store, folder, frames[0], 3, "Still too dark; the mood does not save it")
    d, _ = correct(store, folder, frames[1], 2)
    ids = [a, b, c, d]
    if preset_rule:
        e, _ = correct(store, folder, frames[2], 1, "Wires across the sky spoil it",
                       scope="preset")
        ids.append(e)
    return frames, ids


def user_of(body):
    return body["messages"][1]["content"]


def calls_log(store):
    path = store.memory_log_dir / hk.CALLS_LOG
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


# ---- input ----

def test_input_groups_each_photo_in_time_order(store, folder):
    frames, ids = history(store, folder)
    memory.add_reason(store, ids[0], "Too dark in the deep shadows")  # a second wording
    data = hk.build_input(store, "project", memory.folder_key(folder))
    assert data.correction_ids == ids
    assert [p["file"] for p in data.photos] == [frames[0].frame.stem, frames[1].frame.stem]
    steps = data.photos[0]["corrections"]
    assert [s["id"] for s in steps] == ids[:3]
    assert [s["user_stars"] for s in steps] == [3, 4, 3]
    assert [s["stars_before"] for s in steps] == ["model's stars", 3, 4]
    assert steps[0]["model"] == {"score": 70, "stars": 4, "reason": "sharp subject"}
    assert [w["text"] for w in steps[0]["reason_wordings"]] == [
        "Too dark in the shadows", "Too dark in the deep shadows"]
    assert steps[0]["reason_now"] == "Too dark in the deep shadows"
    assert steps[0]["rule"] == "active"
    lone = data.photos[1]["corrections"][0]
    assert lone["reason_now"] is None and lone["rule"] == "none" and lone["user_stars"] == 2
    # the text sent holds the whole JSON of the photos
    assert json.loads(data.text.split("\n", 2)[2]) == {"scope": data.scope_info,
                                                        "photos": data.photos}


def test_switched_off_and_deleted_rules_are_left_out(store, folder):
    _frames, ids = history(store, folder)
    memory.mark_one_off(store, ids[1])  # switched off
    memory.mark_one_off(store, ids[2])
    memory.delete_rule(store, ids[2])  # deleted
    data = hk.build_input(store, "project", memory.folder_key(folder))
    assert data.correction_ids == [ids[0], ids[3]]
    assert data.excluded_ids == [ids[1], ids[2]]
    assert "dark mood" not in data.text and "Still too dark" not in data.text


def test_folder_and_preset_scopes_both_hold_every_correction(store, folder):
    """U6 (Lucas's model): the folder's corrections teach its preset (was: one scope per
    correction). U8 (Lucas 2026-12-08): a reason ticked preset only no longer teaches the
    folder (was: every correction in both)."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    _, ids = history(store, folder, preset_rule=True)
    project = hk.build_input(store, "project", memory.folder_key(folder))
    preset = hk.build_input(store, "preset", "landscape")
    assert project.correction_ids == ids[:4]  # ids[4] is preset only
    assert preset.correction_ids == ids
    assert preset.scope_info == {"kind": "preset", "name": "landscape",
                                 "preset_text": "Prefer wide views."}


# ---- validation ----

def test_valid_answer_passes(store, folder):
    _, ids = history(store, folder)
    out, errors = hk.validate_output(good(ids), ids)
    assert errors == [] and len(out["rules"]) == 2


@pytest.mark.parametrize("bad,expect", [
    ("not json", "not JSON"),
    ("[]", "not a JSON object"),
    (answer(rules=[a_rule([999])]), "999"),
    (answer(rules=[a_rule([1], kind="liking")]), "kind"),
    (answer(rules=[a_rule([1], image_types=["selfie"])]), "selfie"),
    (answer(rules=[a_rule([1], elements=[])]), "elements"),
    (answer(rules=[a_rule([1], statement="")]), "statement"),
    (answer(rules=[a_rule([])]), "correction_ids"),
    (answer(rules=[a_rule([True])]), "correction_ids"),
    (answer(notes=[{"correction_ids": [999], "text": "x"}]), "999"),
    (answer(changes=[{"action": "kept", "correction_ids": [1], "why": "x"}]), "action"),
    (json.dumps({"rules": []}), "notes"),
])
def test_invalid_answers_are_rejected(bad, expect):
    out, errors = hk.validate_output(bad, [1, 2])
    assert out is None and any(expect in e for e in errors), errors


def test_ids_left_out_of_the_input_are_rejected(store, folder):
    _, ids = history(store, folder)
    memory.mark_one_off(store, ids[1])
    data = hk.build_input(store, "project", memory.folder_key(folder))
    _, errors = hk.validate_output(answer(rules=[a_rule([ids[1]])]), data.correction_ids)
    assert any(str(ids[1]) in e for e in errors)


# ---- rendering ----

def test_rendered_text_is_app_made_with_the_two_sentences(store, folder):
    frames, ids = history(store, folder)
    out, _ = hk.validate_output(good(ids), ids)
    text = hk.render(out)
    assert hk.PREFERENCE_SENTENCE in text and hk.PENALTY_SENTENCE in text
    assert "Shadows that are too dark to read lower a photo." in text
    assert "Soft light in fog raises a photo." in text
    assert "NOTE-ONLY" not in text  # notes are never sent
    assert all(f.frame.stem not in text for f in frames)
    assert text.index("Soft light") < text.index("Shadows")  # preferences, then penalties
    assert hk.render({"rules": [], "notes": [], "changes": []}) == ""


# ---- compile, versions, restore ----

def test_compile_stores_and_activates_a_version(store, folder):
    _, ids = history(store, folder)
    backend = FakeText(always(good(ids)))
    key = memory.folder_key(folder)
    result = hk.compile_scope(store, backend, "project", key)
    assert result.status == "ok" and result.calls == 1
    body = backend.sent[0]
    assert body["messages"][0]["content"] == hk.SYSTEM_TEXT
    assert body["format"] == hk.ANSWER_SCHEMAS["json"]
    assert body["options"]["num_ctx"] == hk.OLLAMA_OPTIONS["num_ctx"]
    assert "images" not in body["messages"][1]
    v = hk.version(store, result.version_id)
    assert v["input"] == user_of(body) and json.loads(v["correction_ids"]) == ids
    assert json.loads(v["raw_answers"]) == [good(ids)]
    assert json.loads(v["output"])["rules"][0]["correction_ids"] == ids[:3]
    assert v["rendered"] == hk.render(json.loads(v["output"]), "project", key)
    assert v["rendered"].startswith("The photographer's rules for this project, compiled")
    assert (v["backend"], v["model"], v["prompt_sha"], v["status"]) == (
        "fake", "fake-model", hk.PROMPT_SHA, "ok")
    assert hk.active_version(store, "project", key)["id"] == result.version_id
    log = calls_log(store)
    assert [x["kind"] for x in log] == ["housekeeping_call", "housekeeping_result"]
    assert log[0]["request"]["messages"][1]["content"] == v["input"]
    assert log[0]["answer_text"] == good(ids) and log[1]["version_id"] == result.version_id


def test_bad_then_good_answer_retries_once(store, folder):
    _, ids = history(store, folder)
    backend = FakeText(lambda b, n: (200, "not json") if n == 1 else (200, good(ids)))
    result = hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert result.status == "ok" and result.calls == 2
    retry = backend.sent[1]["messages"][-1]["content"]
    assert retry.startswith("Your memory answer was invalid: not JSON")
    assert json.loads(hk.version(store, result.version_id)["raw_answers"]) == [
        "not json", good(ids)]


def test_bad_twice_records_a_failure_and_activates_nothing(store, folder):
    _, ids = history(store, folder)
    key = memory.folder_key(folder)
    first = hk.compile_scope(store, FakeText(always(good(ids))), "project", key)
    backend = FakeText(always(answer(rules=[a_rule([999])])))
    result = hk.compile_scope(store, backend, "project", key)
    assert result.status == "failed" and result.calls == 2 and "999" in result.error
    failed = hk.version(store, result.version_id)
    assert failed["status"] == "failed" and failed["output"] is None and failed["rendered"] is None
    assert hk.active_version(store, "project", key)["id"] == first.version_id
    assert calls_log(store)[-1]["status"] == "failed"


def test_http_error_is_a_failure_without_retry(store, folder):
    _, _ids = history(store, folder)
    result = hk.compile_scope(store, FakeText(always("", status=500)), "project",
                              memory.folder_key(folder))
    assert result.status == "failed" and result.calls == 1 and "HTTP 500" in result.error


def test_nothing_to_compile_makes_no_call(store, folder):
    run(store, folder)
    backend = FakeText(always(answer()))
    with pytest.raises(hk.NothingToCompile):
        hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert backend.sent == []


def test_restore_makes_an_older_version_active_and_is_recorded(store, folder):
    _, ids = history(store, folder)
    key = memory.folder_key(folder)
    v1 = hk.compile_scope(store, FakeText(always(good(ids))), "project", key).version_id
    v2 = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(ids[:1])]))),
                          "project", key).version_id
    bad = hk.compile_scope(store, FakeText(always("x")), "project", key).version_id
    assert hk.active_version(store, "project", key)["id"] == v2
    assert hk.restore(store, v1) is True
    assert hk.active_version(store, "project", key)["id"] == v1
    assert hk.restore(store, bad) is False  # a failed compile cannot be made active
    assert [v["id"] for v in hk.versions(store, "project", key)] == [v1, v2, bad]
    kinds = [(e["kind"], e["version_id"], e["previous_id"]) for e in hk.events(store)]
    assert kinds == [("compiled", v1, None), ("compiled", v2, v1), ("restored", v1, v2)]


def test_versions_and_events_are_append_only(store, folder):
    _, ids = history(store, folder)
    v1 = hk.compile_scope(store, FakeText(always(good(ids))), "project",
                          memory.folder_key(folder)).version_id
    assert len(hk.events(store)) == 1
    for sql in (f"UPDATE compiled_memory SET rendered='x' WHERE id={v1}",
                "DELETE FROM compiled_memory", "UPDATE compiled_memory_events SET version_id=0",
                "DELETE FROM compiled_memory_events"):
        with pytest.raises(Exception, match="append-only"):
            store.execute(sql)


# ---- pipeline ----

def compiled_setup(store, folder):
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, ids = history(store, folder, preset_rule=True)
    key = memory.folder_key(folder)
    project = hk.compile_scope(store, FakeText(always(good(ids))), "project", key)
    preset = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [ids[4]], "Wires across the sky lower a photo.", image_types=["landscape"],
        elements=["sky"], applies_when="Landscapes with wires crossing the sky.")]))),
        "preset", "landscape")
    return frames, ids, project.version_id, preset.version_id


def main_run(monkeypatch, store, folder, *flags):
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    before = set(store.log_dir.glob("*.jsonl"))
    code = pipeline_main.main([str(folder), "--data", str(store.data_dir), *flags])
    # this run's log (a run that assesses nothing records no assessment to take the id from)
    (path,) = set(store.log_dir.glob("*.jsonl")) - before
    log = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    run_id = log[0]["run_id"]
    keys = [r["cache_key"] for r in store.execute(
        "SELECT cache_key FROM assessments WHERE run_id=? ORDER BY id", (run_id,))]
    return code, [b["messages"][1]["content"] for b in backend.sent], log, keys


def cv(preset=None, project=None):
    """compiled_versions as recorded since U8 (W2): labelled, a level with no version left out."""
    return ([{"scope": "preset", "id": preset}] if preset is not None else []) + (
        [{"scope": "project", "id": project}] if project is not None else [])


def old_cache_key(source_hash, memory_key):
    """The cache key formula before T-19, with the prompt hash (pinned in test_memory)."""
    parts = [source_hash, settings_key(PREVIEW_SETTINGS), PROMPT_SHA, "fake",
             "fake-model", "pipeline2"] + ([f"memory{memory_key}"] if memory_key else [])
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def test_compiled_mode_sends_the_compiled_texts(store, folder, monkeypatch):
    frames, _ids, project_v, preset_v = compiled_setup(store, folder)
    code, texts, log, keys = main_run(monkeypatch, store, folder, "--memory", "compiled")
    assert code == 0 and len(texts) == 3
    project_text = hk.version(store, project_v)["rendered"]
    preset_text = hk.version(store, preset_v)["rendered"]
    added = f"Preset (landscape): Prefer wide views.\n\n{preset_text}\n\n{project_text}"
    image_id = texts[0].rsplit("Image ID: ", 1)[1]
    assert texts[0] == f"{CRITERIA_TEXT}\n\n{added}\n\nImage ID: {image_id}"
    assert all("Too dark in the shadows" not in t and memory.RULES_HEADER not in t
               for t in texts)  # no raw rules
    header = log[0]
    assert header["memory_mode"] == "compiled" and header["memory_on"] is False
    assert header["compiled_versions"] == cv(preset_v, project_v)
    reads = [x for x in log if x["kind"] == "memory"]
    assert len(reads) == 3
    assert all(x["mode"] == "compiled" and x["compiled_versions"] == cv(preset_v, project_v)
               and x["rules_read"] == [] for x in reads)
    memory_key = hashlib.sha256(("compiled\n" + added).encode()).hexdigest()[:12]
    assert keys == [old_cache_key(f.source_hash, memory_key) for f in frames]
    row = store.latest_assessment([frames[2].source_hash])
    assert json.loads(row["memory"])["compiled_versions"] == cv(preset_v, project_v)


def test_compiled_mode_cache_key_follows_the_active_version(store, folder, monkeypatch):
    _frames, ids, project_v, _ = compiled_setup(store, folder)
    main_run(monkeypatch, store, folder, "--memory", "compiled")
    hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(ids[:1])]))), "project",
                     memory.folder_key(folder))
    _, texts, _, _ = main_run(monkeypatch, store, folder, "--memory", "compiled")
    assert len(texts) == 3  # new compiled text: new cache keys, all reassessed
    hk.restore(store, project_v)
    _, texts, log, _ = main_run(monkeypatch, store, folder, "--memory", "compiled")
    skipped = [x for x in log if x["kind"] == "skipped"]
    assert texts == [] and len(skipped) == 3 and all(x["why"] == "cached" for x in skipped)


def test_compiled_mode_without_any_version_stops(store, folder, monkeypatch, capsys):
    """U7 (V5): only when neither the folder nor its preset has an active version."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    _, _ids = history(store, folder, preset_rule=True)
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    with pytest.raises(SystemExit) as exc:
        pipeline_main.main([str(folder), "--data", str(store.data_dir), "--memory", "compiled"])
    assert exc.value.code == 2 and backend.sent == []
    assert "no active compiled memory for this project" in capsys.readouterr().err


# Run header values before T-19 for the fake backend (long texts by their sha256; prompt
# hash and system text as changed by the refuse-and-warn prompt).
HEADER_VALUES = {
    "kind": "run", "backend": "fake", "model": "fake-model", "settings": {"temperature": 0},
    "prompt_sha": "52840767da43fbfb",
    "system_text": "54b9d470b91011e1f0f9f04f44a901d563c0e82b30443b7b76628f31bfb101af",
    "criteria_text": "d4ab7b7d5167bc69c68ffb5728ad001f8b5656575de507d732de9a46c6470dc5",
    "frames": 3, "preview_settings": {"version": 1, "long_edge": 1024, "quality": 85,
                                      "resample": "lanczos", "exif_transpose": True,
                                      "metadata": "stripped"},
    # the command line's default required zoom: auto, so off on this Ollama-type backend
    "require_detail": "auto", "require_detail_effective": "off"}


def fixed(record):
    """A log record without the values that change per run (run id, time, image id), long
    texts as their sha256."""
    out = {k: v for k, v in record.items() if k not in ("run_id", "time", "image_id")}
    for k in ("system_text", "criteria_text"):
        if k in out:
            out[k] = hashlib.sha256(out[k].encode()).hexdigest()
    return out


def stored_memory(store, frames):
    return [json.loads(store.latest_assessment([f.source_hash])["memory"]) for f in frames]


def preview_shas(store, frames):
    return [store.preview(f.source_hash, settings_key(PREVIEW_SETTINGS))["sha256"]
            for f in frames]


HEADER_BEFORE_T19 = {"kind", "run_id", "time", "backend", "model", "settings", "prompt_sha",
                     "system_text", "criteria_text", "frames", "preview_settings", "memory_on",
                     "preset", "preset_text",
                     # the required zoom's chosen and effective value, in every run header
                     "require_detail", "require_detail_effective"}


def test_memory_off_and_on_are_unchanged(store, folder, monkeypatch):
    """Regression: with compiled versions present, off and on send what they sent before T-19,
    under the same cache keys (fixed literals, not the live constants, apart from the prompt hash
    that test_memory pins)."""
    frames, _ids, _, _ = compiled_setup(store, folder)
    day = memory.now()[:10]
    off = "Preset (landscape): Prefer wide views."
    ctx = memory.context_for(store, folder, on=False)  # what --memory off sends
    assert ctx.text == off and ctx.key == hashlib.sha256(off.encode()).hexdigest()[:12]
    code, texts, log, keys = main_run(monkeypatch, store, folder, "--memory", "off",
                                      "--no-preset")
    assert code == 0 and [t.rsplit("Image ID: ", 1)[0] for t in texts] == [
        CRITERIA_TEXT + "\n\n"] * 3
    assert keys == [old_cache_key(f.source_hash, "") for f in frames]
    assert set(log[0]) == HEADER_BEFORE_T19  # byte-for-byte as before: no memory_mode
    assert fixed(log[0]) == HEADER_VALUES | {"memory_on": False, "preset": None,
                                             "preset_text": None}
    assert [fixed(x) for x in log if x["kind"] == "memory"] == [
        {"kind": "memory", "file": f.frame.stem, "on": False, "preset": None,
         "preset_text": None, "rules_read": [], "key": ""} for f in frames]
    assert stored_memory(store, frames) == [
        {"on": False, "preset": None, "preset_text": None, "key": "", "rule_ids": [],
         "preview_sha": sha} for sha in preview_shas(store, frames)]
    code, texts, log, keys = main_run(monkeypatch, store, folder, "--memory", "on")
    on = (off + "\n\nThe photographer's rules from earlier corrections, oldest first. "
          "If two rules disagree, follow the newer one.\n"
          f"- {day}: Too dark in the shadows\n- {day}: The dark mood suits the fog\n"
          f"- {day}: Still too dark; the mood does not save it\n"
          f"- {day}: Wires across the sky spoil it")
    assert code == 0 and [t.rsplit("Image ID: ", 1)[0] for t in texts] == [
        CRITERIA_TEXT + "\n\n" + on + "\n\n"] * 3
    assert keys == [old_cache_key(f.source_hash, hashlib.sha256(on.encode()).hexdigest()[:12])
                    for f in frames]
    assert set(log[0]) == HEADER_BEFORE_T19
    assert fixed(log[0]) == HEADER_VALUES | {"memory_on": True, "preset": "landscape",
                                             "preset_text": "Prefer wide views."}
    on_key = hashlib.sha256(on.encode()).hexdigest()[:12]
    texts_read = ["Too dark in the shadows", "The dark mood suits the fog",
                  "Still too dark; the mood does not save it", "Wires across the sky spoil it"]
    reads = [fixed(x) for x in log if x["kind"] == "memory"]
    assert len(reads) == 3
    for read, f in zip(reads, frames, strict=True):
        assert [r.pop("created_at")[:10] for r in read["rules_read"]] == [day] * 4
        assert read == {"kind": "memory", "file": f.frame.stem, "on": True,
                        "preset": "landscape", "preset_text": "Prefer wide views.",
                        "rules_read": [{"id": i, "text": t, "scope": scope, "version": 1}
                                       for i, t, scope in zip(
                                           [1, 2, 3, 4], texts_read,
                                           ["project"] * 3 + ["preset"], strict=True)],
                        "key": on_key}
    assert stored_memory(store, frames) == [
        {"on": True, "preset": "landscape", "preset_text": "Prefer wide views.", "key": on_key,
         "rule_ids": [1, 2, 3, 4], "preview_sha": sha} for sha in preview_shas(store, frames)]


# ---- command line ----

def test_cli_compile_list_show_restore(store, folder, monkeypatch, capsys):
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    _, ids = history(store, folder, preset_rule=True)
    import photocull.memory.__main__ as cli
    replies = iter([good(ids), answer(rules=[a_rule([ids[4]])]), answer(rules=[a_rule(ids[:1])])])
    monkeypatch.setattr(cli, "Ollama", lambda model: FakeText(lambda b, n: (200, next(replies))))
    data = ["--data", str(store.data_dir)]
    ollama = ["--backend", "ollama"]
    assert memory_cli(data + ["compile", str(folder)] + ollama) == 0
    assert memory_cli(data + ["compile", "--preset", "landscape"] + ollama) == 0
    assert memory_cli(data + ["compile", str(folder)] + ollama) == 0
    out = capsys.readouterr().out
    assert "version #1 active" in out and "version #3 active" in out
    assert memory_cli(data + ["compiled", "list"]) == 0
    out = capsys.readouterr().out
    assert "#1 [ok] project" in out and "#2 [ok] preset: landscape (active)" in out
    assert "#3 [ok] project" in out and out.count("(active)") == 2
    assert memory_cli(data + ["compiled", "show", "1"]) == 0
    out = capsys.readouterr().out
    assert hk.PENALTY_SENTENCE in out and "NOTE-ONLY" in out and "conflict" in out
    assert memory_cli(data + ["compiled", "restore", "1"]) == 0
    assert hk.active_version(store, "project", memory.folder_key(folder))["id"] == 1
    assert "version #1 is active" in capsys.readouterr().out
    assert memory_cli(data + ["list"]) == 0  # the existing commands still work
    assert "Wires across the sky spoil it" in capsys.readouterr().out


def test_cli_compile_failure_and_empty_scope(store, folder, monkeypatch, capsys):
    import photocull.memory.__main__ as cli
    monkeypatch.setattr(cli, "Ollama", lambda model: FakeText(always("bad")))
    data = ["--data", str(store.data_dir)]
    frames, _, _ = run(store, folder)
    assert memory_cli(data + ["compile", str(folder), "--backend", "ollama"]) == 1
    assert "nothing to compile" in capsys.readouterr().err
    correct(store, folder, frames[0], 1, "too dark")
    assert memory_cli(data + ["compile", str(folder), "--backend", "ollama"]) == 1
    err = capsys.readouterr().err
    assert "compile failed" in err and "not JSON" in err
    assert hk.active_version(store, "project", memory.folder_key(folder)) is None


# ---- review fixes (U4) ----

def test_length_stop_is_its_own_error_and_not_retried(store, folder, monkeypatch, capsys):
    """M1: a length stop is reported as such, with the token counts, and the retry is not
    spent on it (I-24: it was reported as 'not JSON')."""
    _, _ids = history(store, folder)
    usage = {"prompt_eval_count": 2534, "eval_count": 13850}
    backend = FakeText(lambda b, n: (200, "", {"stop": "length", "usage": usage}))
    key = memory.folder_key(folder)
    result = hk.compile_scope(store, backend, "project", key)
    assert result.status == "failed" and result.calls == 1
    assert "not JSON" not in result.error
    assert "length" in result.error and "2534" in result.error and "13850" in result.error
    assert hk.version(store, result.version_id)["error"] == result.error
    assert hk.active_version(store, "project", key) is None
    assert calls_log(store)[0]["stop_reason"] == "length"
    assert memory_cli(["--data", str(store.data_dir), "compiled", "show",
                       str(result.version_id)]) == 0
    assert "length" in capsys.readouterr().out


def test_gemini_max_tokens_is_a_length_stop(store, folder):
    _, ids = history(store, folder)
    backend = FakeText(lambda b, n: (200, good(ids)[:50], {"stop": "MAX_TOKENS", "usage": {
        "promptTokenCount": 900, "candidatesTokenCount": 8192}}))
    result = hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert result.status == "failed" and result.calls == 1
    assert "MAX_TOKENS" in result.error and "900" in result.error and "8192" in result.error


def test_backends_report_the_stop_reason(monkeypatch, tmp_path):
    seen = {}

    def fake_http(url, body, headers, timeout=300):
        seen["timeout"] = timeout
        if "11434" in url:
            return 200, json.dumps({"message": {"content": "{}"}, "done_reason": "length",
                                    "prompt_eval_count": 5}), {}
        return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": "{}"}]},
                                                "finishReason": "MAX_TOKENS"}]}), {}

    monkeypatch.setattr(backends, "http_json", fake_http)
    ollama = Ollama("m")
    reply = ollama.send({})
    assert reply.stop == "length" and seen["timeout"] == 300  # photo calls keep 300 s
    assert "done_reason" not in reply.usage  # the photo call log stays as it was
    ollama.send({}, timeout=900)
    assert seen["timeout"] == 900
    key = tmp_path / "k.txt"
    key.write_text("not-a-real-key", encoding="utf-8")
    assert Gemini("g", key).send({}).stop == "MAX_TOKENS"


def test_housekeeping_call_has_its_own_longer_timeout(store, folder):
    """M3: the text call waits TEXT_TIMEOUT (longer than the photo calls' 300 s)."""
    _, ids = history(store, folder)
    backend = FakeText(always(good(ids)))
    hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert backend.timeouts == [hk.TEXT_TIMEOUT] and hk.TEXT_TIMEOUT > 300


@pytest.mark.parametrize("prompt_tokens", [hk.OLLAMA_OPTIONS["num_ctx"],
                                           hk.OLLAMA_OPTIONS["num_ctx"] - 100])
def test_input_that_fills_the_context_fails_even_with_a_valid_answer(store, folder,
                                                                      prompt_tokens):
    """M2: Ollama cuts an input longer than num_ctx without saying so; a prompt that used
    (nearly) all of it fails the compile instead of activating a version."""
    _, ids = history(store, folder)
    backend = FakeText(lambda b, n: (200, good(ids), {"usage": {
        "prompt_eval_count": prompt_tokens, "eval_count": 900}}))
    key = memory.folder_key(folder)
    result = hk.compile_scope(store, backend, "project", key)
    assert result.status == "failed" and result.calls == 1
    assert "num_ctx" in result.error and str(prompt_tokens) in result.error
    assert hk.active_version(store, "project", key) is None


def test_input_with_room_left_passes(store, folder):
    _, ids = history(store, folder)
    backend = FakeText(lambda b, n: (200, good(ids), {"usage": {
        "prompt_eval_count": 2534, "eval_count": 4000}}))
    assert hk.compile_scope(store, backend, "project",
                            memory.folder_key(folder)).status == "ok"


def test_compiled_mode_header_keeps_the_mode(store, folder, monkeypatch):
    _frames, _ids, project_v, preset_v = compiled_setup(store, folder)
    _, _, log, _ = main_run(monkeypatch, store, folder, "--memory", "compiled")
    assert log[0]["compiled_versions"] == cv(preset_v, project_v)
    assert set(log[0]) == HEADER_BEFORE_T19 | {"memory_mode", "compiled_versions"}


def test_replaced_rules_are_left_out(store, folder):
    """m2: rules marked 'replaced' (stores from before 2026-12-07) are never sent by --memory on,
    so their corrections are not learned from either."""
    _, ids = history(store, folder)
    rule = store.execute("SELECT id FROM rules WHERE correction_id=?", (ids[1],))[0]["id"]
    store.execute("UPDATE rules SET state='replaced' WHERE id=?", (rule,))
    data = hk.build_input(store, "project", memory.folder_key(folder))
    assert ids[1] not in data.correction_ids and ids[1] in data.excluded_ids
    assert "dark mood" not in data.text


def test_excluded_preset_corrections_are_listed_under_both_scopes(store, folder):
    """m3, revised in U6: a deleted preset rule's correction belongs to the folder and to the
    preset, and is left out of both."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    _, ids = history(store, folder, preset_rule=True)
    memory.mark_one_off(store, ids[4])
    assert memory.delete_rule(store, ids[4])
    project = hk.build_input(store, "project", memory.folder_key(folder))
    preset = hk.build_input(store, "preset", "landscape")
    assert project.excluded_ids == [ids[4]] and ids[4] not in project.correction_ids
    assert preset.excluded_ids == [ids[4]] and preset.correction_ids == ids[:4]


def test_gemini_retry_after_an_empty_answer_has_no_empty_turn(store, folder):
    """m6: Gemini refuses a model turn with empty text (HTTP 400)."""
    _, ids = history(store, folder)
    backend = FakeGeminiText(lambda b, n: (200, "") if n == 1 else (200, good(ids)))
    result = hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert result.status == "ok" and result.calls == 2
    model_turn = backend.sent[1]["contents"][1]
    assert model_turn["role"] == "model" and model_turn["parts"][0]["text"].strip()


def test_cli_list_shows_restore_events(store, folder, monkeypatch, capsys):
    _, ids = history(store, folder)
    key = memory.folder_key(folder)
    v1 = hk.compile_scope(store, FakeText(always(good(ids))), "project", key).version_id
    hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(ids[:1])]))), "project", key)
    hk.restore(store, v1)
    assert memory_cli(["--data", str(store.data_dir), "compiled", "list"]) == 0
    out = capsys.readouterr().out
    assert f"restored #{v1}" in out and "compiled #2" in out


def test_no_compiled_memory_message_names_the_data_folder(store, folder, monkeypatch, capsys):
    _, _ids = history(store, folder)
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    with pytest.raises(SystemExit):
        pipeline_main.main([str(folder), "--data", str(store.data_dir), "--memory", "compiled"])
    err = " ".join(capsys.readouterr().err.split())
    assert f'--data "{store.data_dir}" compile' in err


def test_http_error_message_is_kept(store, folder):
    """Ollama 0.40.21 refuses a prompt longer than num_ctx with HTTP 400 and says why (U4 live
    probe); the compile error keeps that message."""
    _, _ids = history(store, folder)
    body = {"error": "the prompt is longer than the context length currently available"}

    class Refusing(FakeText):
        def send(self, body_, timeout=300):
            self.sent.append(body_)
            return Reply(body_, 400, json.dumps(body), {}, None)

    result = hk.compile_scope(store, Refusing(None), "project", memory.folder_key(folder))
    assert result.status == "failed" and result.calls == 1
    assert result.error == f"HTTP 400: {body['error']}"
    gemini = {"error": {"code": 400, "message": "Request contains an invalid argument."}}
    assert hk._http_error(400, json.dumps(gemini)) == (
        "HTTP 400: Request contains an invalid argument.")
    assert hk._http_error(500, "<html>") == "HTTP 500"


# ---- merged review fixes (U5: G1-G10) ----

@pytest.mark.parametrize("name", ["image_types", "elements"])
def test_non_string_list_entries_are_invalid_not_a_crash(name):
    """G1: an entry such as {} in a list field is a validation error, not a TypeError."""
    rule = a_rule([1]) | {name: [{}, "any"]}
    out, errors = hk.validate_output(answer(rules=[rule]), [1])
    assert out is None and any(name in e and "strings" in e for e in errors), errors


def test_non_string_entry_then_good_answer_retries_once(store, folder):
    _, ids = history(store, folder)
    bad = answer(rules=[a_rule(ids[:1], image_types=[{}])])
    backend = FakeText(lambda body, n: (200, bad if n == 1 else good(ids)))
    result = hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert result.status == "ok" and result.calls == 2
    assert "strings" in json.dumps(backend.sent[1]["messages"][-1])


def test_non_string_entry_twice_is_stored_as_failed_with_log_lines(store, folder):
    _, ids = history(store, folder)
    bad = answer(rules=[a_rule(ids[:1], elements=[{}])])
    key = memory.folder_key(folder)
    result = hk.compile_scope(store, FakeText(always(bad)), "project", key)
    assert result.status == "failed" and result.calls == 2 and "strings" in result.error
    assert hk.version(store, result.version_id)["status"] == "failed"
    assert hk.active_version(store, "project", key) is None
    log = calls_log(store)
    assert [x["kind"] for x in log] == ["housekeeping_call", "housekeeping_call",
                                        "housekeeping_result"]
    assert log[-1]["status"] == "failed"


def test_rebuild_with_every_correction_withdrawn_clears_the_scope(store, folder, monkeypatch):
    """G2: when the last eligible correction is withdrawn, a rebuild stores and activates an
    empty version (no model call), so the withdrawn rule is no longer sent; history kept."""
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Withdraw this preference")
    key = memory.folder_key(folder)
    first = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [cid], statement="Withdraw this preference")]))), "project", key)
    memory.mark_one_off(store, cid)
    backend = FakeText(always("never called"))
    empty = hk.compile_scope(store, backend, "project", key)
    assert backend.sent == [] and empty.calls == 0
    assert empty.status == "ok" and empty.rendered == "" and empty.version_id != first.version_id
    assert empty.output["rules"] == [] and empty.output["empty"]
    v = hk.version(store, empty.version_id)
    assert json.loads(v["correction_ids"]) == [] and json.loads(v["excluded_ids"]) == [cid]
    assert hk.active_version(store, "project", key)["id"] == empty.version_id
    assert hk.version(store, first.version_id) is not None  # history kept
    assert calls_log(store)[-1]["kind"] == "housekeeping_result"
    assert calls_log(store)[-1]["calls"] == 0
    ctx = hk.compiled_context(store, folder)
    assert "Withdraw this preference" not in ctx.text and ctx.text == ""
    code, texts, log, _ = main_run(monkeypatch, store, folder, "--memory", "compiled")
    assert code == 0 and len(texts) == 3  # not an error: no project text is sent
    image_id = texts[0].rsplit("Image ID: ", 1)[1]
    assert texts[0] == f"{CRITERIA_TEXT}\n\nImage ID: {image_id}"
    assert log[0]["compiled_versions"] == cv(project=empty.version_id)
    assert hk.restore(store, first.version_id) is True  # the old text can still come back


def test_cli_rebuild_reports_the_empty_version(store, folder, monkeypatch, capsys):
    import photocull.memory.__main__ as cli
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Withdraw this preference")
    monkeypatch.setattr(cli, "Ollama", lambda model: FakeText(always(answer(rules=[a_rule(
        [cid])]))))
    data = ["--data", str(store.data_dir)]
    assert memory_cli(data + ["compile", str(folder), "--backend", "ollama"]) == 0
    memory.mark_one_off(store, cid)
    capsys.readouterr()
    assert memory_cli(data + ["compile", str(folder), "--backend", "ollama"]) == 0
    out = capsys.readouterr().out
    assert "version #2 active" in out and "nothing to learn from" in out
    assert memory_cli(data + ["compiled", "show", "2"]) == 0
    assert "nothing to learn from" in capsys.readouterr().out


def test_input_carries_what_the_model_was_given(store, folder):
    """G3: each correction carries the preset sent with that assessment and the rules in
    effect, a rule's text only when the rule is still active (probe C)."""
    key = memory.folder_key(folder)
    store.set_preset("landscape", "Original brief")
    store.use_preset(key, "landscape")
    frames, _, _ = run(store, folder)
    first, rule = correct(store, folder, frames[0], 1, "Tilted horizons are a reject")
    other, _ = correct(store, folder, frames[1], 2, "Soft edges are fine")
    frames, _, _ = run(store, folder, settings=PREVIEW_SETTINGS | {"long_edge": 512})
    cid, _ = correct(store, folder, frames[2], 1)
    memory.mark_one_off(store, other)  # its rule is off now: id only, no text
    store.set_preset("landscape", "New brief")
    data = hk.build_input(store, "project", key)
    packed = next(c for p in data.photos for c in p["corrections"] if c["id"] == cid)
    other_rule = store.execute("SELECT id FROM rules WHERE correction_id=?", (other,))[0]["id"]
    assert packed["assessed_with"] == {
        "preset": "landscape", "preset_text": "Original brief",
        "rules": [{"rule": rule, "scope": "this scope", "text": "Tilted horizons are a reject"},
                  {"rule": other_rule, "scope": "this scope", "text": None}]}
    assert "Soft edges are fine" not in json.dumps(packed)
    early = next(c for p in data.photos for c in p["corrections"] if c["id"] == first)
    assert early["assessed_with"] == {"preset": "landscape", "preset_text": "Original brief",
                                      "rules": []}
    assert "assessed_with" in hk.SYSTEM_TEXT


def test_refused_compiled_run_changes_no_preset(store, folder, monkeypatch, capsys):
    """G4: a --memory compiled run that is refused saves no preset and assigns none."""
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: FakeBackend(ok(score=70)))
    with pytest.raises(SystemExit) as exc:
        pipeline_main.main([str(folder), "--data", str(store.data_dir), "--memory", "compiled",
                            "--preset", "new", "--preset-text", "new text"])
    assert exc.value.code == 2
    assert store.preset_text("new") is None
    assert store.folder_preset(memory.folder_key(folder)) is None


def test_refused_compiled_run_creates_no_store(tmp_path, folder, monkeypatch, capsys):
    """G4: in a data folder without a store, the refused run leaves nothing behind."""
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: FakeBackend(ok(score=70)))
    data = tmp_path / "fresh-data"
    with pytest.raises(SystemExit) as exc:
        pipeline_main.main([str(folder), "--data", str(data), "--memory", "compiled"])
    assert exc.value.code == 2 and not data.exists()
    assert "no active compiled memory for this project" in capsys.readouterr().err


def test_compiled_context_is_taken_once_per_run(store, folder, monkeypatch):
    """G5: restoring a version during a run does not change what later photos get; header and
    every photo name the same versions (probe A)."""
    _frames, ids, project_v, preset_v = compiled_setup(store, folder)
    newer = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(ids[:1])]))),
                             "project", memory.folder_key(folder)).version_id

    class DuringRun(FakeBackend):
        def send(self, body):
            if not self.sent:
                hk.restore(store, project_v)
            return super().send(body)

    backend = DuringRun(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    pipeline_main.main([str(folder), "--data", str(store.data_dir), "--memory", "compiled"])
    run_id = store.execute("SELECT run_id FROM assessments ORDER BY id DESC LIMIT 1")[0][0]
    log = [json.loads(x) for x in (store.log_dir / f"{run_id}.jsonl").read_text(
        encoding="utf-8").splitlines()]
    reads = [x["compiled_versions"] for x in log if x["kind"] == "memory"]
    assert log[0]["compiled_versions"] == cv(preset_v, newer)
    assert len(reads) == 3 and reads == [cv(preset_v, newer)] * 3
    texts = {b["messages"][1]["content"].rsplit("Image ID: ", 1)[0] for b in backend.sent}
    assert len(texts) == 1


def test_gemini_length_stop_names_no_num_ctx(store, folder):
    """G7: num_ctx is an Ollama setting; a Gemini MAX_TOKENS error does not report it."""
    _, _ids = history(store, folder)
    backend = FakeText(lambda b, n: (200, "", {"stop": "MAX_TOKENS", "usage": {
        "promptTokenCount": 900, "candidatesTokenCount": 8192}}))
    error = hk.compile_scope(store, backend, "project", memory.folder_key(folder)).error
    assert "MAX_TOKENS" in error and "8192" in error and "num_ctx" not in error
    backend = FakeText(lambda b, n: (200, "", {"stop": "length", "usage": {
        "prompt_eval_count": 900, "eval_count": 8192}}))
    error = hk.compile_scope(store, backend, "project", memory.folder_key(folder)).error
    assert "num_ctx 16384" in error


def test_gemini_retry_after_a_blank_answer_has_no_blank_turn(store, folder):
    """G9: a whitespace-only answer is replaced by the placeholder on the retry too."""
    _, ids = history(store, folder)
    backend = FakeGeminiText(lambda b, n: (200, "   \n") if n == 1 else (200, good(ids)))
    result = hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert result.status == "ok" and result.calls == 2
    assert backend.sent[1]["contents"][1]["parts"][0]["text"] == hk.EMPTY_ANSWER


# ---- U6: two-level learning, Gemini default, no name check, wording ----

def two_folders(store, tmp_path, folder):
    """'shoot' and 'other' both use preset landscape; 'plain' has no preset. shoot: a project
    rule and a preset rule; other: a project rule and a correction without a reason; plain: one
    project rule."""
    store.set_preset("landscape", "Prefer wide views.")
    other, plain = make_folder(tmp_path, "other"), make_folder(tmp_path, "plain")
    for f in (folder, other):
        store.use_preset(memory.folder_key(f), "landscape")
    ids = {}
    frames, _, _ = run(store, folder)
    ids["shoot_project"], _ = correct(store, folder, frames[0], 2, "Tilted horizons lower it")
    ids["shoot_preset"], _ = correct(store, folder, frames[1], 1, "Wires spoil the sky",
                                     scope="preset")
    frames, _, _ = run(store, other)
    ids["other_project"], _ = correct(store, other, frames[0], 5, "Mist over water is lovely")
    ids["other_plain"], _ = correct(store, other, frames[1], 2)
    frames, _, _ = run(store, plain)
    ids["plain"], _ = correct(store, plain, frames[0], 1, "Never this busy")
    return other, plain, ids


def test_one_correction_teaches_its_folder_and_its_preset(store, tmp_path, folder):
    """Lucas's model: a correction in a folder that uses a preset is input to the folder's
    compile and to the preset's; the preset learns from every folder that uses it. U8: one
    ticked preset only is input to the preset's compile alone."""
    other, _plain, ids = two_folders(store, tmp_path, folder)
    shoot = hk.build_input(store, "project", memory.folder_key(folder))
    assert shoot.correction_ids == [ids["shoot_project"]]  # shoot_preset: preset only
    assert all("project" not in p for p in shoot.photos)
    assert hk.build_input(store, "project", memory.folder_key(other)).correction_ids == [
        ids["other_project"], ids["other_plain"]]
    preset = hk.build_input(store, "preset", "landscape")
    assert preset.correction_ids == [ids["shoot_project"], ids["shoot_preset"],
                                     ids["other_project"], ids["other_plain"]]
    assert [p["project"] for p in preset.photos] == ["shoot", "shoot", "other", "other"]
    assert "Never this busy" not in preset.text  # 'plain' has no preset


def test_preset_of_a_correction_is_the_one_recorded_with_it(store, tmp_path, folder):
    """Proposed: the preset recorded with the correction (the folder's preset when it was
    made); a correction recorded without one counts for the folder's current preset."""
    key = memory.folder_key(folder)
    store.set_preset("landscape", "Prefer wide views.")
    store.set_preset("city", "Prefer streets.")
    frames, _, _ = run(store, folder)
    before, _ = correct(store, folder, frames[0], 2, "No preset yet")  # recorded: none
    store.use_preset(key, "landscape")
    under, _ = correct(store, folder, frames[1], 1, "Made under landscape")
    store.use_preset(key, "city")
    assert hk.build_input(store, "preset", "landscape").correction_ids == [under]
    assert hk.build_input(store, "preset", "city").correction_ids == [before]
    assert hk.build_input(store, "project", key).correction_ids == [before, under]


def test_left_out_corrections_are_left_out_of_both_levels(store, tmp_path, folder):
    other, _plain, ids = two_folders(store, tmp_path, folder)
    memory.mark_one_off(store, ids["other_project"])
    memory.mark_one_off(store, ids["shoot_preset"])
    assert memory.delete_rule(store, ids["shoot_preset"])
    preset = hk.build_input(store, "preset", "landscape")
    assert preset.correction_ids == [ids["shoot_project"], ids["other_plain"]]
    assert preset.excluded_ids == [ids["shoot_preset"], ids["other_project"]]
    assert "Mist over water" not in preset.text and "Wires spoil" not in preset.text
    shoot = hk.build_input(store, "project", memory.folder_key(folder))
    assert shoot.excluded_ids == [ids["shoot_preset"]]
    assert hk.build_input(store, "project", memory.folder_key(other)).excluded_ids == [
        ids["other_project"]]


def test_assessed_with_gives_rule_text_only_for_the_scope_compiled(store, folder):
    """r1: rules of the other level appear by number and level only, so the model cannot copy
    them into this scope."""
    key = memory.folder_key(folder)
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(key, "landscape")
    frames, _, _ = run(store, folder)
    _, project_rule = correct(store, folder, frames[0], 1, "Tilted horizons are a reject")
    _, preset_rule = correct(store, folder, frames[1], 2, "Wires spoil the sky", scope="preset")
    frames, _, _ = run(store, folder, settings=PREVIEW_SETTINGS | {"long_edge": 512})
    cid, _ = correct(store, folder, frames[2], 1)

    def seen(scope, scope_key):
        data = hk.build_input(store, scope, scope_key)
        return next(c for p in data.photos for c in p["corrections"] if c["id"] == cid), data

    packed, data = seen("project", key)
    assert packed["assessed_with"]["rules"] == [
        {"rule": project_rule, "scope": "this scope", "text": "Tilted horizons are a reject"},
        {"rule": preset_rule, "scope": "preset"}]
    assert "Wires spoil" not in json.dumps([c["assessed_with"] for p in data.photos
                                            for c in p["corrections"]])
    packed, data = seen("preset", "landscape")
    assert packed["assessed_with"]["rules"] == [
        {"rule": project_rule, "scope": "project folder"},
        {"rule": preset_rule, "scope": "this scope", "text": "Wires spoil the sky"}]
    assert "Tilted horizons" not in json.dumps([c["assessed_with"] for p in data.photos
                                                for c in p["corrections"]])
    assert "also teach" in hk.SYSTEM_TEXT and "this scope" in hk.SYSTEM_TEXT


def test_cli_compile_defaults_to_gemini(store, folder, monkeypatch, capsys, tmp_path):
    import photocull.memory.__main__ as cli
    _, ids = history(store, folder)
    made = []

    def fake_gemini(model, key_file):
        made.append((model, key_file))
        return FakeText(always(good(ids)))

    monkeypatch.setattr(cli, "Gemini", fake_gemini)
    monkeypatch.setattr(cli, "Ollama", lambda model: made.append((model,)) or FakeText(
        always(good(ids))))
    data = ["--data", str(store.data_dir)]
    with pytest.raises(SystemExit) as exc:  # a model call needs the key file
        memory_cli(data + ["compile", str(folder)])
    assert exc.value.code == 2 and "--key-file" in capsys.readouterr().err and made == []
    key = tmp_path / "key.txt"
    assert memory_cli(data + ["compile", str(folder), "--key-file", str(key)]) == 0
    assert made == [(cli.DEFAULT_MODELS["gemini"], key)]
    assert cli.DEFAULT_MODELS == {"gemini": "gemini-3.8-flash", "ollama": "gemma4:26b"}
    assert memory_cli(data + ["compile", str(folder), "--backend", "ollama"]) == 0
    assert made[-1] == ("gemma4:26b",)
    assert memory_cli(data + ["compile", str(folder), "--backend", "ollama",
                              "--model", "other"]) == 0
    assert made[-1] == ("other",)


def test_empty_rebuild_needs_no_key_and_records_no_backend(store, folder, monkeypatch,
                                                           capsys):
    """Nits: an empty rebuild makes no call, so it needs no Gemini key and records backend and
    model as none; a second empty rebuild records nothing new."""
    import photocull.memory.__main__ as cli
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Withdraw this preference")
    key = memory.folder_key(folder)
    first = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule([cid])]))),
                             "project", key)
    memory.mark_one_off(store, cid)
    monkeypatch.setattr(cli, "Gemini", lambda *a: pytest.fail("no backend for an empty rebuild"))
    data = ["--data", str(store.data_dir)]
    capsys.readouterr()
    assert memory_cli(data + ["compile", str(folder)]) == 0
    assert "nothing to learn from" in capsys.readouterr().out
    empty = hk.active_version(store, "project", key)
    assert empty["id"] != first.version_id
    assert (empty["backend"], empty["model"], empty["calls"]) == ("none", "none", 0)
    log_lines = len(calls_log(store))
    events_before = len(hk.events(store))
    assert memory_cli(data + ["compile", str(folder)]) == 0
    assert "already active" in capsys.readouterr().out
    assert [v["id"] for v in hk.versions(store)] == [first.version_id, empty["id"]]
    assert len(hk.events(store)) == events_before and len(calls_log(store)) == log_lines
    again = hk.compile_scope(store, FakeText(always("never called")), "project", key)
    assert again.version_id == empty["id"] and again.calls == 0 and not again.new
    hk.restore(store, first.version_id)  # an older version active: a rebuild empties again
    newer = hk.compile_scope(store, FakeText(always("never called")), "project", key)
    assert newer.new and newer.version_id not in (first.version_id, empty["id"])


def test_rules_naming_a_file_are_neither_flagged_nor_rejected(store, folder):
    """Lucas, 2026-12-08: the name check is gone (0 real file names in 9 compiles); only the
    prompt's instruction stays."""
    _, ids = history(store, folder)
    naming = answer(rules=[a_rule(ids[:1], applies_when=f"Photos like {folder.name}0.")])
    out, errors = hk.validate_output(naming, ids)
    assert errors == [] and "named" not in out
    result = hk.compile_scope(store, FakeText(always(naming)), "project",
                              memory.folder_key(folder))
    assert result.status == "ok" and "named" not in result.output
    assert "named" not in calls_log(store)[-1]
    assert "Never name a file, a photo number or a project" in hk.SYSTEM_TEXT
    assert not hasattr(hk, "FILE_NAME_MIN") and not hasattr(hk.ScopeInput, "names")


def test_old_versions_with_named_rules_still_display(store, folder, capsys):
    _, ids = history(store, folder)
    key = memory.folder_key(folder)
    v = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(ids[:1])]))), "project",
                         key).version_id
    row = hk.version(store, v)
    out = json.loads(row["output"]) | {"named": [{"rule": 1, "names": ["shoot0"]}]}
    fields = {k: row[k] for k in row if k != "id"} | {"output": json.dumps(out)}
    store.execute(f"INSERT INTO compiled_memory ({', '.join(fields)}) VALUES "
                  f"({', '.join('?' for _ in fields)})", tuple(fields.values()))
    assert memory_cli(["--data", str(store.data_dir), "compiled", "show", str(v + 1)]) == 0
    assert "rule 1: shoot0" in capsys.readouterr().out


def test_wording_names_every_kind_of_left_out_rule():
    from pathlib import Path
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("### Compiled memory", 1)[1].split("\n## ", 1)[0]
    for text in (hk.SYSTEM_TEXT, section):
        flat = " ".join(text.split())
        assert "switched off, deleted, replaced or removed" in flat, text[:80]


def test_a_shoot_only_reason_dropped_from_the_preset_is_a_valid_answer(store, tmp_path,
                                                                        folder):
    """U6 addition (Lucas, 2026-12-08): the model judges from the wording whether a reason is
    limited to one shoot; the app does no keyword matching. A reason that limits itself to one
    shoot, ticked both (so it reaches the preset's compile), may be dropped there as
    "specific to one shoot"; that answer is valid and stored, and the folder's compile still
    gets the reason (review W4: the earlier example was not shoot-only)."""
    flat = " ".join(hk.SYSTEM_TEXT.split())
    assert "does not become a preset rule" in flat
    assert '"specific to one shoot"' in flat
    assert "names the preset or the kind of shoot in general" in flat
    assert "more than one folder" not in flat  # U7, V1 (I-28)
    other, _plain, ids = two_folders(store, tmp_path, folder)
    frames, _, _ = run(store, other)
    shoot_only = "Just in this harbour shoot the cranes clutter every frame"
    only, _ = correct(store, other, frames[2], 2, shoot_only)
    data = hk.build_input(store, "preset", "landscape")
    assert only in data.correction_ids and shoot_only in data.text
    reply = answer(rules=[a_rule([ids["shoot_project"]])], changes=[
        {"action": "dropped", "correction_ids": [only], "why": "specific to one shoot"}])
    out, errors = hk.validate_output(reply, data.correction_ids)
    assert errors == [] and out["changes"][0]["why"] == "specific to one shoot"
    result = hk.compile_scope(store, FakeText(always(reply)), "preset", "landscape")
    assert result.status == "ok" and result.output["changes"][0]["action"] == "dropped"
    assert result.output["changes"][0]["correction_ids"] == [only]
    assert only in hk.build_input(store, "project", memory.folder_key(other)).correction_ids


# ---- U7: fix round after the U6 review ----

def test_one_correction_may_make_a_preset_rule(store, tmp_path, folder):
    """V1 (I-28, Lucas 2026-12-08): no 'more than one folder' threshold; one correction is
    enough evidence, with a narrower condition."""
    flat = " ".join(hk.SYSTEM_TEXT.split())
    assert "more than one folder" not in flat and "one folder only" not in flat
    assert "A single correction is enough to make a rule" in flat
    assert "does not become a preset rule" in flat  # shoot-only reasons still stay out
    assert "may become a preset rule" in flat
    _other, _plain, ids = two_folders(store, tmp_path, folder)
    reply = answer(rules=[a_rule([ids["shoot_project"]])])  # one correction, one folder
    result = hk.compile_scope(store, FakeText(always(reply)), "preset", "landscape")
    assert result.status == "ok" and len(result.output["rules"]) == 1


def applies_setup(store, tmp_path, folder):
    """'shoot' uses preset landscape: reasons ticked both, folder only and preset only, one
    without a reason, and one saved before U8 under each old name ('project', 'preset')."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, _, _ = run(store, folder)
    more = make_folder(tmp_path, "more", 3)
    ids = {}
    ids["both"], _ = correct(store, folder, frames[0], 2, "Tilted horizons lower it")
    ids["folder"], _ = correct(store, folder, frames[1], 1, "Wires in this harbour",
                               scope="folder")
    ids["preset"], _ = correct(store, folder, frames[2], 5, "Mist over water is lovely",
                               scope="preset")
    store.use_preset(memory.folder_key(more), "landscape")
    frames, _, _ = run(store, more)
    ids["plain"], _ = correct(store, more, frames[0], 2)
    for name, scope, item in (("old_project", "project", frames[1]),
                              ("old_preset", "preset", frames[2])):
        cid, _ = correct(store, more, item, 1)
        with store.transaction():  # what add_reason stored before U8
            rule = memory._set_rule(store, memory.correction(store, cid), name, scope, [])
            memory._event(store, cid, "reason", name, scope, rule)
        ids[name] = cid
    return more, ids


def test_a_correction_is_input_only_to_the_levels_it_is_ticked_for(store, tmp_path, folder):
    """U8 (Lucas 2026-12-08, Confirmed): both = the folder and the preset (the model decides
    for the preset from the wording); folder only = never the preset; preset only = always the
    preset and not the folder. A reason saved before U8 as 'project' reads as both, as
    'preset' as preset only. Each correction carries applies_to; null without a reason."""
    more, ids = applies_setup(store, tmp_path, folder)
    shoot = hk.build_input(store, "project", memory.folder_key(folder))
    assert shoot.correction_ids == [ids["both"], ids["folder"]] and shoot.excluded_ids == []
    other = hk.build_input(store, "project", memory.folder_key(more))
    assert other.correction_ids == [ids["plain"], ids["old_project"]]
    preset = hk.build_input(store, "preset", "landscape")
    assert preset.correction_ids == [ids["both"], ids["preset"], ids["plain"],
                                     ids["old_project"], ids["old_preset"]]
    assert preset.excluded_ids == []

    def labels(data):
        return {c["id"]: c["applies_to"] for p in data.photos for c in p["corrections"]}
    assert labels(shoot) == {ids["both"]: "both", ids["folder"]: "this folder only"}
    assert labels(preset) == {ids["both"]: "both", ids["preset"]: "the preset only",
                              ids["plain"]: None, ids["old_project"]: "both",
                              ids["old_preset"]: "the preset only"}
    assert all("scope_chosen" not in c for p in preset.photos for c in p["corrections"])
    backend = FakeText(always(answer(rules=[a_rule([ids["preset"]])])))
    hk.compile_scope(store, backend, "preset", "landscape")
    sent = json.loads(user_of(backend.sent[0]).split("\n\n", 1)[1])
    assert [c["applies_to"] for p in sent["photos"] for c in p["corrections"]] == [
        "both", "the preset only", None, "both", "the preset only"]
    folder_backend = FakeText(always(answer(rules=[a_rule([ids["folder"]])])))
    hk.compile_scope(store, folder_backend, "project", memory.folder_key(folder))
    assert "Mist over water" not in user_of(folder_backend.sent[0])  # preset only
    assert "Wires in this harbour" not in user_of(backend.sent[0])  # folder only


def test_a_ticked_off_level_cannot_cite_the_correction(store, tmp_path, folder):
    """Left out of a level's input, a correction's id is unknown there: citing it is invalid."""
    _more, ids = applies_setup(store, tmp_path, folder)
    data = hk.build_input(store, "preset", "landscape")
    _, errors = hk.validate_output(answer(rules=[a_rule([ids["folder"]])]), data.correction_ids)
    assert errors


def test_a_tick_only_change_is_one_wording_with_the_current_tick(store, tmp_path, folder):
    """U9 (review X3, Lucas: "don't send repeat but edit the one in already"): re-saving the
    reason only to change a tick adds no wording; the input shows it once, with the new tick,
    and the levels follow the new tick."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1, "Wires in this harbour")
    memory.add_reason(store, cid, "Wires in this harbour", scope="folder")  # Enter again
    memory.set_applies_to(store, cid, "preset")  # a tick click
    memory.set_applies_to(store, cid, "both")

    def entry(scope, key):
        data = hk.build_input(store, scope, key)
        return [c for p in data.photos for c in p["corrections"]]
    for scope, key in (("project", memory.folder_key(folder)), ("preset", "landscape")):
        [c] = entry(scope, key)
        assert [w["text"] for w in c["reason_wordings"]] == ["Wires in this harbour"]
        assert (c["reason_now"], c["applies_to"]) == ("Wires in this harbour", "both")
    memory.set_applies_to(store, cid, "folder")
    assert entry("preset", "landscape") == []
    [c] = entry("project", memory.folder_key(folder))
    assert c["applies_to"] == "this folder only" and len(c["reason_wordings"]) == 1


def test_prompt_says_in_one_clause_which_inputs_hold_a_correction():
    """U8 review nit: the level paragraph no longer says every correction of a folder with a
    preset is in both inputs before the one-level exception."""
    flat = " ".join(hk.SYSTEM_TEXT.split())
    assert "is in the input of both, so a correction you read may also teach" not in flat
    assert ("A correction made in a folder that uses a preset is in the input of both levels "
            "unless its reason is ticked for one level only, so a correction you read may also "
            "teach the other level") in flat


def test_prompt_explains_the_three_applies_to_values():
    """U8: both = the model decides for the preset from the wording; folder only never reaches
    a preset compile; preset only is never dropped from the preset. Replaces scope_chosen (V2)
    and W1."""
    flat = " ".join(hk.SYSTEM_TEXT.split())
    assert "scope_chosen" not in flat and '"the preset" or "this folder"' not in flat
    assert ('applies_to is where the photographer said the reason applies, with two ticks in '
            'the app (this folder, the preset): "both" (the default), "this folder only" or '
            '"the preset only"') in flat
    assert "A reason ticked for one level only is in the input of that level only" in flat
    assert ('"the preset only": the reason belongs to the preset. It is never dropped from a '
            'preset compile as specific to one shoot, whatever its wording') in flat
    assert ('"both" or null: the folder\'s compile learns from it; for the preset, judge it '
            'from its wording') in flat
    assert '"specific to one shoot"' in flat and "may become a preset rule" in flat
    assert "does not become a preset rule" in flat


def preset_only_setup(store, tmp_path, folder):
    """'shoot' and 'other' use preset landscape; only 'shoot' has corrections. The preset has
    an active version; 'other' has none of its own."""
    other = make_folder(tmp_path, "other")
    store.set_preset("landscape", "Prefer wide views.")
    for f in (folder, other):
        store.use_preset(memory.folder_key(f), "landscape")
    _, ids = history(store, folder, preset_rule=True)
    preset_v = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [ids[4]], "Wires across the sky lower a photo.", image_types=["landscape"],
        elements=["sky"], applies_when="Landscapes with wires crossing the sky.")]))),
        "preset", "landscape").version_id
    return other, ids, preset_v


def test_compiled_mode_with_only_a_preset_version(store, tmp_path, folder, monkeypatch):
    """V5 (Lucas): a folder with no version of its own is rated with its preset's active
    version; its own rules stay empty and nothing is copied; the header records it as none."""
    other, _ids, preset_v = preset_only_setup(store, tmp_path, folder)
    versions_before = hk.versions(store)
    code, texts, log, _keys = main_run(monkeypatch, store, other, "--memory", "compiled")
    assert code == 0 and len(texts) == 3
    preset_text = hk.version(store, preset_v)["rendered"]
    added = f"Preset (landscape): Prefer wide views.\n\n{preset_text}"
    image_id = texts[0].rsplit("Image ID: ", 1)[1]
    assert texts[0] == f"{CRITERIA_TEXT}\n\n{added}\n\nImage ID: {image_id}"
    assert log[0]["memory_mode"] == "compiled"
    assert log[0]["compiled_versions"] == cv(preset_v)
    reads = [x for x in log if x["kind"] == "memory"]
    assert all(x["compiled_versions"] == cv(preset_v) for x in reads)
    assert hk.versions(store) == versions_before  # nothing compiled or copied
    assert hk.active_version(store, "project", memory.folder_key(other)) is None


def test_compiled_mode_with_only_a_folder_version(store, folder, monkeypatch):
    _, ids = history(store, folder)
    project_v = hk.compile_scope(store, FakeText(always(good(ids))), "project",
                                 memory.folder_key(folder)).version_id
    code, texts, log, _ = main_run(monkeypatch, store, folder, "--memory", "compiled")
    assert code == 0 and len(texts) == 3
    assert log[0]["compiled_versions"] == cv(project=project_v)
    assert hk.version(store, project_v)["rendered"] in texts[0]


def test_compiled_mode_preset_version_needs_the_preset_in_use(store, tmp_path, folder,
                                                             monkeypatch, capsys):
    """Neither version: --no-preset drops the preset's version, so a folder with none of its
    own stops (exit 2), with no fallback to raw rules; --preset NAME finds that preset's."""
    other, _ids, preset_v = preset_only_setup(store, tmp_path, folder)
    store.use_preset(memory.folder_key(other), None)
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    for flags in (["--no-preset"], []):
        with pytest.raises(SystemExit) as exc:
            pipeline_main.main([str(other), "--data", str(store.data_dir), "--memory",
                                "compiled", *flags])
        assert exc.value.code == 2 and backend.sent == []
        assert "no active compiled memory for this project" in capsys.readouterr().err
    code, _texts, log, _ = main_run(monkeypatch, store, other, "--memory", "compiled",
                                    "--preset", "landscape")
    assert code == 0 and log[0]["compiled_versions"] == cv(preset_v)


def test_housekeeping_sampling_is_the_same_on_both_backends(store, folder):
    """Gemini nit (Lucas, 'Yes, include both'): temperature 1.0, top_p 0.95, top_k 64 on both
    text backends; the photo calls keep temperature 0; PROMPT_SHA covers both."""
    _, ids = history(store, folder)
    gemini = FakeGeminiText(always(good(ids)))
    hk.compile_scope(store, gemini, "project", memory.folder_key(folder))
    config = gemini.sent[0]["generationConfig"]
    assert (config["temperature"], config["topP"], config["topK"]) == (1.0, 0.95, 64)
    assert config["responseSchema"] == hk.ANSWER_SCHEMAS["gemini"]
    o = hk.OLLAMA_OPTIONS
    assert (o["temperature"], o["top_p"], o["top_k"]) == (1.0, 0.95, 64)
    assert hk.GEMINI_OPTIONS == {"temperature": 1.0, "topP": 0.95, "topK": 64}
    assert gemini.settings == {"temperature": 0}  # the backend's own (photo) settings untouched
    assert gemini.build([])["generationConfig"]["temperature"] == 0
    expected = hashlib.sha256(json.dumps(
        [hk.SYSTEM_TEXT, hk.INPUT_INTRO, hk.retry_text(["X"]), hk.ANSWER_SCHEMAS,
         hk.OLLAMA_OPTIONS, hk.GEMINI_OPTIONS]).encode()).hexdigest()[:16]
    assert hk.PROMPT_SHA == expected


# ---- U8: labelled compiled_versions (W2) ----

def _answer_with(store, item, memory_json):
    return store.record_assessment(
        source_hash=item.source_hash, cache_key="k-u8", run_id="r-u8", backend="fake",
        model="fake-model", prompt_sha="p", preview_key="v", preview_source="jpeg",
        status="ok", score=70, stars=4, reason="Sharp", uncertain=0, calls=1,
        log_path="x.jsonl", memory=json.dumps(memory_json))


@pytest.mark.parametrize("stored, labelled", [
    ([7, 9], [{"scope": "preset", "id": 7}, {"scope": "project", "id": 9}]),  # preset, project
    ([9], [{"scope": "project", "id": 9}]),  # project only
    ([7, None], [{"scope": "preset", "id": 7}]),  # U7: preset only, folder recorded as null
    ([{"scope": "preset", "id": 7}], [{"scope": "preset", "id": 7}]),  # since U8
])
def test_assessed_with_reads_old_positional_compiled_versions(store, folder, stored, labelled):
    """W2: compiled_versions is a list of {"scope", "id"}; rows recorded before U8 hold the
    positional form ([preset, project], [project], [preset, null]) and are read as labelled."""
    assert hk.labelled_versions(stored) == labelled
    frames, _, _ = run(store, folder)
    aid = _answer_with(store, frames[0], {"on": False, "preset": None, "preset_text": None,
                                          "key": "x", "rule_ids": [], "mode": "compiled",
                                          "compiled_versions": stored})
    cid, _ = correct(store, folder, frames[0], 1, assessment_id=aid)
    data = hk.build_input(store, "project", memory.folder_key(folder))
    packed = next(c for p in data.photos for c in p["corrections"] if c["id"] == cid)
    assert packed["assessed_with"]["compiled_versions"] == labelled


def test_compiled_versions_are_labelled_in_every_record(store, folder, monkeypatch):
    """Run header, memory lines, stored assessment JSON and a later correction's assessed_with
    all carry the labelled list; the folder with no version of its own is left out."""
    frames, _ids, project_v, preset_v = compiled_setup(store, folder)
    code, _texts, log, _ = main_run(monkeypatch, store, folder, "--memory", "compiled")
    assert code == 0 and log[0]["compiled_versions"] == cv(preset_v, project_v)
    row = store.execute("SELECT id, memory FROM assessments WHERE run_id=? ORDER BY id",
                        (log[0]["run_id"],))[0]
    assert json.loads(row["memory"])["compiled_versions"] == cv(preset_v, project_v)
    cid, _ = correct(store, folder, frames[0], 2, assessment_id=row["id"])
    data = hk.build_input(store, "project", memory.folder_key(folder))
    packed = next(c for p in data.photos for c in p["corrections"] if c["id"] == cid)
    assert packed["assessed_with"]["compiled_versions"] == cv(preset_v, project_v)


# ---- U8: W6, an unknown preset is named first ----

def test_compiled_mode_names_an_unknown_preset_first(store, folder, tmp_path, monkeypatch,
                                                     capsys):
    """W6: --memory compiled --preset NAME for a preset that does not exist (no
    --preset-text) and no folder version: the preset error comes first, nothing is saved."""
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    run(store, folder)  # the store exists; no compiled version anywhere
    fresh = tmp_path / "fresh-data"  # no store at all
    for data in (store.data_dir, fresh):
        with pytest.raises(SystemExit) as exc:
            pipeline_main.main([str(folder), "--data", str(data), "--memory", "compiled",
                                "--preset", "nosuch"])
        err = capsys.readouterr().err
        assert exc.value.code == 2 and backend.sent == []
        assert "no preset named 'nosuch'; give --preset-text" in err
        assert "no active compiled memory" not in err
    assert store.preset_text("nosuch") is None and not fresh.exists()
    assert store.folder_preset(memory.folder_key(folder)) is None


# ---- U11: fixes from the final review (K2-K5) ----

WITHDRAWN = "Withdraw this preference"


def _withdrawn_answer(cid):
    return answer(rules=[a_rule([cid], statement=WITHDRAWN)])


def test_a_slow_compile_after_a_newer_rebuild_is_kept_as_superseded(store, folder):
    """K2 (final review Major 2): #1 is compiled; a second compile starts; while its
    backend answers, the correction is switched off and the folder rebuilt (#2, empty). The
    slow answer (#3) is kept in history as superseded, not made active, and says so in its
    log line; it cannot be restored; the withdrawn guidance is not sent."""
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, WITHDRAWN)
    key = memory.folder_key(folder)
    first = hk.compile_scope(store, FakeText(always(_withdrawn_answer(cid))), "project", key)
    rebuilt = {}

    def slow(body, n):  # the newer rebuild happens while this call is answered
        memory.mark_one_off(store, cid)
        rebuilt["result"] = hk.compile_scope(store, FakeText(always("never called")),
                                             "project", key)
        return 200, _withdrawn_answer(cid)

    stale = hk.compile_scope(store, FakeText(slow), "project", key)
    empty = rebuilt["result"]
    assert (first.version_id, empty.version_id, stale.version_id) == (1, 2, 3)
    assert empty.status == "ok" and empty.output["empty"]
    assert stale.status == "superseded" and "superseded" in stale.error
    assert hk.active_version(store, "project", key)["id"] == empty.version_id
    assert hk.version(store, stale.version_id)["status"] == "superseded"
    assert [e["version_id"] for e in hk.events(store)] == [1, 2]
    assert WITHDRAWN not in hk.compiled_context(store, folder).text
    last = calls_log(store)[-1]
    assert (last["kind"], last["status"], last["version_id"]) == (
        "housekeeping_result", "superseded", 3)
    assert "superseded" in last["error"]
    assert hk.restore(store, stale.version_id) is False


def test_a_compile_whose_input_changed_meanwhile_is_kept_as_superseded(store, folder):
    """K2: the active version is unchanged but the input changed while the model answered (a
    new correction): the answer does not cover it, so it is not made active."""
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Too dark in the shadows")
    key = memory.folder_key(folder)
    first = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule([cid])]))),
                             "project", key)

    def slow(body, n):
        correct(store, folder, frames[1], 1, "Wires across the sky")
        return 200, answer(rules=[a_rule([cid])])

    stale = hk.compile_scope(store, FakeText(slow), "project", key)
    assert stale.status == "superseded"
    assert hk.active_version(store, "project", key)["id"] == first.version_id
    again = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule([cid])]))),
                             "project", key)  # a rebuild with the current input activates
    assert again.status == "ok"
    assert hk.active_version(store, "project", key)["id"] == again.version_id


def test_a_compile_after_a_restore_meanwhile_is_kept_as_superseded(store, folder):
    """K2: same input, but the active version changed while the model answered (a restore)."""
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Too dark in the shadows")
    key = memory.folder_key(folder)
    good_answer = always(answer(rules=[a_rule([cid])]))
    first = hk.compile_scope(store, FakeText(good_answer), "project", key)
    second = hk.compile_scope(store, FakeText(good_answer), "project", key)

    def slow(body, n):
        hk.restore(store, first.version_id)
        return 200, answer(rules=[a_rule([cid])])

    stale = hk.compile_scope(store, FakeText(slow), "project", key)
    assert stale.status == "superseded" and second.status == "ok"
    assert hk.active_version(store, "project", key)["id"] == first.version_id


def test_cli_compile_says_when_its_result_was_superseded(store, folder, monkeypatch, capsys):
    """K2: the CLI says the version was kept but not made active, and why."""
    import photocull.memory.__main__ as cli
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, WITHDRAWN)
    key = memory.folder_key(folder)
    hk.compile_scope(store, FakeText(always(_withdrawn_answer(cid))), "project", key)

    def slow(body, n):
        memory.mark_one_off(store, cid)
        hk.compile_scope(store, FakeText(always("never called")), "project", key)
        return 200, _withdrawn_answer(cid)

    monkeypatch.setattr(cli, "Ollama", lambda model: FakeText(slow))
    capsys.readouterr()
    code = memory_cli(["--data", str(store.data_dir), "compile", str(folder), "--backend",
                       "ollama"])
    err = capsys.readouterr().err
    assert code == 1
    assert "superseded" in err and "#3" in err and "not active" in err and "#2" in err
    assert err.count("superseded") == 1  # said once, not "compile superseded: ...; superseded:"


def test_show_of_a_superseded_version_does_not_say_its_text_was_sent(store, folder, capsys):
    """U11 review: a superseded version was never sent, so `compiled show` must not head its
    text "Text sent to the assessing model"."""
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, WITHDRAWN)
    key = memory.folder_key(folder)
    hk.compile_scope(store, FakeText(always(_withdrawn_answer(cid))), "project", key)

    def slow(body, n):
        memory.mark_one_off(store, cid)
        hk.compile_scope(store, FakeText(always("never called")), "project", key)
        return 200, _withdrawn_answer(cid)

    stale = hk.compile_scope(store, FakeText(slow), "project", key)
    assert stale.status == "superseded"
    capsys.readouterr()
    memory_cli(["--data", str(store.data_dir), "compiled", "show", str(stale.version_id)])
    out = capsys.readouterr().out
    assert "Text sent to the assessing model" not in out
    assert "never sent" in out and "superseded" in out


def test_show_full_prints_a_raw_answer_with_a_lone_surrogate_escaped(store, folder, capsys):
    """U11 review 2: raw answers are kept as received, so `compiled show --full` escapes what
    cannot be printed instead of failing on a console or pipe."""
    history(store, folder)
    result = hk.compile_scope(store, FakeText(always("not json \ud800")), "project",
                              memory.folder_key(folder))
    assert result.status == "failed"
    capsys.readouterr()
    memory_cli(["--data", str(store.data_dir), "compiled", "show", str(result.version_id),
                "--full"])
    out = capsys.readouterr().out
    assert "not json \\ud800" in out
    out.encode("utf-8")  # printable: raises if a lone surrogate is left


def test_read_only_store_leaves_a_crash_left_journal_untouched(tmp_path):
    """U11 review 2: the read-only open writes nothing, not even SQLite's crash recovery (a hot
    journal rolled back into the file); such a store reads as unusable instead. The folder names
    have a space, # and % to check the hand-built URI."""
    import shutil
    import sqlite3

    from photocull.store.db import Store
    src, data = tmp_path / "src", tmp_path / "a b#c%d"
    Store(src).close()
    writer = sqlite3.connect(src / "photocull.sqlite3", isolation_level=None)
    writer.execute("PRAGMA cache_size = 1")  # spill to the file mid-transaction
    writer.execute("BEGIN")
    writer.executemany("INSERT INTO presets VALUES (?, ?, ?)",
                       [(f"p{i}", "x" * 2000, "n") for i in range(200)])
    data.mkdir()
    for path in src.iterdir():  # the files as a crash at this moment would leave them
        if path.is_file():
            shutil.copy2(path, data / path.name)
    writer.execute("ROLLBACK")
    writer.close()
    assert (data / "photocull.sqlite3-journal").exists()
    before = _files(data)
    with pytest.raises(sqlite3.OperationalError):
        ro = Store(data, read_only=True)
        try:
            ro.execute("SELECT count(*) FROM presets")
        finally:
            ro.close()
    assert _files(data) == before
    clean = tmp_path / "clean #1"
    Store(clean).close()
    before = _files(clean)
    ro = Store(clean, read_only=True)
    assert ro.execute("SELECT count(*) AS n FROM presets")[0]["n"] == 0
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO presets VALUES ('a', 'b', 'c')")
    ro.close()
    assert _files(clean) == before


def test_an_http_error_message_that_cannot_be_stored_still_gives_a_failed_version(store, folder):
    """U11 review (K4 class): a server error whose message holds a lone surrogate is stored
    escaped, so the compile ends in a failed version and a result log line, not a crash."""
    class ServerError(Ollama):
        name = "fake"

        def send(self, body, timeout=300):
            return Reply(body, 500, '{"error": "bad \\ud800 thing"}', {}, None,
                         served_model=self.model)

    history(store, folder)
    result = hk.compile_scope(store, ServerError("fake-model"), "project",
                              memory.folder_key(folder))
    assert result.status == "failed"
    assert result.error == "HTTP 500: bad \\ud800 thing"
    stored = store.execute("SELECT status, error FROM compiled_memory")
    assert [(r["status"], r["error"]) for r in stored] == [("failed", result.error)]
    assert [x["kind"] for x in calls_log(store)][-1] == "housekeeping_result"


def test_a_different_photo_under_the_same_name_is_a_separate_photo(store, tmp_path):
    """K3 (final review Major 3): a photo replaced by a different one under the same file
    name (another content hash) is another photo in the input, so a later rating of it cannot
    settle the earlier photo's story."""
    import os
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "IMG_1.JPG", size=(1200, 800), color=(200, 30, 30))
    make_jpeg(folder / "IMG_2.JPG", size=(1200, 800), color=(30, 200, 30))
    frames, _, _ = run(store, folder)
    first, _ = correct(store, folder, frames[0], 2, "Too red")
    make_jpeg(folder / "IMG_1.JPG", size=(1000, 700), color=(30, 30, 200))  # another photo
    os.utime(folder / "IMG_1.JPG", ns=(1_000_000_000, 1_000_000_000))
    frames2, _, _ = run(store, folder)
    replaced = next(f for f in frames2 if f.frame.stem == "IMG_1")
    assert replaced.source_hash != frames[0].source_hash
    second, _ = correct(store, folder, replaced, 5, "Lovely blue")
    data = hk.build_input(store, "project", memory.folder_key(folder))
    assert [[c["id"] for c in p["corrections"]] for p in data.photos] == [[first], [second]]
    assert [p["photo"] for p in data.photos] == [1, 2]
    second_story = data.photos[1]["corrections"][0]
    assert second_story["stars_before"] == "model's stars"  # not the other photo's 2 stars


def test_raw_and_jpeg_of_one_frame_stay_one_photo(store, tmp_path):
    """K3 guard: a RAW rated before its JPEG appeared keeps its story with the JPEG's later
    rating (the app pairs a frame's files by name in one folder; the store's files table holds
    both)."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    key = memory.folder_key(folder)
    raw_hash, jpeg_hash = "r" * 64, "j" * 64
    for name, kind, digest in (("IMG_3.CR2", "raw", raw_hash), ("IMG_3.JPG", "jpeg", jpeg_hash)):
        store.record_file(key, name, 10, 1, kind, digest)
    ids = {}
    for digest in (raw_hash, jpeg_hash):
        ids[digest] = store.record_assessment(
            source_hash=digest, cache_key=f"k-{digest[0]}", run_id="r", backend="ollama",
            model="m", prompt_sha="p", preview_key="v", preview_source="jpeg", status="ok",
            score=72, stars=4, reason="Sharp", uncertain=0, calls=1, log_path="x.jsonl")
    a = memory.record_correction(store, source_hash=raw_hash, folder=folder, file="IMG_3",
                                 user_stars=2, assessment_id=ids[raw_hash], previous=0)
    b = memory.record_correction(store, source_hash=jpeg_hash, folder=folder, file="IMG_3",
                                 user_stars=4, assessment_id=ids[jpeg_hash], previous=2,
                                 frame_hashes=[jpeg_hash, raw_hash])
    assert a is not None and b is not None and a != b
    data = hk.build_input(store, "project", key)
    assert [[c["id"] for c in p["corrections"]] for p in data.photos] == [[a, b]]


LONE = "\ud800"  # a lone surrogate: valid in a Python str, cannot be encoded as UTF-8


@pytest.mark.parametrize("escaped", [True, False], ids=["json-escaped", "raw-in-answer"])
def test_text_that_cannot_be_stored_is_invalid_and_retried(store, folder, escaped):
    """K4 (final review Minor 1): a statement holding a lone surrogate (JSON-escaped in
    the answer, or already in the answer text) is invalid, so the retry handles it."""
    _frames, ids = history(store, folder)
    bad = json.dumps(json.loads(answer(rules=[a_rule(ids[:1],
                                                     statement=f"Dark {LONE} shadows")])),
                     ensure_ascii=escaped)
    output, errors = hk.validate_output(bad, ids)
    assert output is None and any("rule 1: statement" in e for e in errors)
    backend = FakeText(lambda body, n: (200, bad) if n == 1 else (200, good(ids)))
    result = hk.compile_scope(store, backend, "project", memory.folder_key(folder))
    assert (result.status, result.calls) == ("ok", 2)
    assert "cannot be stored" in backend.sent[1]["messages"][-1]["content"]  # the retry says why


@pytest.mark.parametrize("escaped", [True, False], ids=["json-escaped", "raw-in-answer"])
def test_text_that_cannot_be_stored_twice_is_a_failed_version(store, folder, escaped):
    """K4: bad twice: a failed version is stored (not active) with both raw answers, and the
    calls and the result are logged; nothing crashes."""
    _frames, ids = history(store, folder)
    bad = json.dumps({"rules": [], "notes": [{"correction_ids": ids[:1],
                                              "text": f"note {LONE}"}],
                      "changes": []}, ensure_ascii=escaped)
    result = hk.compile_scope(store, FakeText(always(bad)), "project",
                              memory.folder_key(folder))
    assert (result.status, result.calls) == ("failed", 2)
    v = hk.version(store, result.version_id)
    assert v["status"] == "failed" and len(json.loads(v["raw_answers"])) == 2
    assert json.loads(v["raw_answers"])[0] == bad  # kept exactly (escaped where needed)
    assert hk.active_version(store, "project", memory.folder_key(folder)) is None
    log = calls_log(store)
    assert [x["kind"] for x in log[-3:]] == ["housekeeping_call", "housekeeping_call",
                                             "housekeeping_result"]
    assert log[-1]["status"] == "failed" and log[-2]["answer_text"] == bad


def _main_like_store(data, folder):
    """A store as main makes it: the T-19 tables (compiled memory, correction frames) are dropped (with their triggers and
    index); everything else as the app writes it."""
    from photocull.store.db import Store
    s = Store(data)
    run(s, folder)
    s.execute("DROP TABLE compiled_memory_events")
    s.execute("DROP TABLE compiled_memory")
    s.execute("DROP TABLE correction_frames")
    s.close()


def _files(data):
    return {p.name: p.read_bytes() for p in data.rglob("*") if p.is_file()}


@pytest.mark.parametrize("flags", [[], ["--preset", "nosuch"],
                                   ["--preset", "new", "--preset-text", "new text"]],
                         ids=["no-version", "unknown-preset", "new-preset"])
def test_refused_compiled_run_leaves_an_existing_store_unchanged(tmp_path, folder, monkeypatch,
                                                                 capsys, flags):
    """K5 (final review Minor 2): on a store made by main (no compiled tables), a refused
    --memory compiled run changes no byte of the data folder: no schema step first."""
    import sqlite3
    from urllib.parse import quote
    data = tmp_path / "main-data"
    _main_like_store(data, folder)
    before = _files(data)
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    with pytest.raises(SystemExit) as exc:
        pipeline_main.main([str(folder), "--data", str(data), "--memory", "compiled", *flags])
    assert exc.value.code == 2 and backend.sent == []
    assert _files(data) == before
    posix = (data / "photocull.sqlite3").resolve().as_posix()  # the URI built as Store does
    uri = ("file:" + ("//" if posix.startswith("//") else "/") + quote(posix, safe="/:")
           + "?mode=ro")
    with sqlite3.connect(uri, uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
    assert "assessments" in tables  # the store itself was read, not a new empty file
    assert "compiled_memory" not in tables and "compiled_memory_events" not in tables


@pytest.mark.parametrize("flags", [[], ["--preset", "landscape"]], ids=["own", "named"])
def test_compiled_run_on_a_store_with_a_version_still_runs(store, folder, monkeypatch, flags):
    """K5 guard: the read-only check lets an eligible run through (the folder's preset, or the
    same preset named), and it sends both versions as before."""
    _frames, _ids, project_v, preset_v = compiled_setup(store, folder)
    code, texts, log, _keys = main_run(monkeypatch, store, folder, "--memory", "compiled",
                                       *flags)
    assert code == 0 and log[0]["compiled_versions"] == cv(preset=preset_v, project=project_v)
    assert texts and all("Wires across the sky lower a photo." in t for t in texts)


# ---- final review 3 (L2, L3, L4, L8) ----

def test_a_restore_back_to_the_starting_version_during_a_compile_wins(store, folder):
    """L2: #1 active; a compile starts; on another connection #2 is compiled and #1 restored
    while the model answers. Input and active id match the start again, but the restore is a
    newer decision: the slow answer is kept as superseded and #1 stays active."""
    from photocull.store.db import Store
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Too dark in the shadows")
    key = memory.folder_key(folder)
    good_answer = always(answer(rules=[a_rule([cid])]))
    first = hk.compile_scope(store, FakeText(good_answer), "project", key)
    other = Store(store.data_dir)
    try:
        def slow(body, n):
            second = hk.compile_scope(other, FakeText(good_answer), "project", key)
            assert second.status == "ok" and hk.restore(other, first.version_id)
            return 200, answer(rules=[a_rule([cid])])

        stale = hk.compile_scope(store, FakeText(slow), "project", key)
    finally:
        other.close()
    assert stale.status == "superseded" and "restored" in stale.error
    assert hk.active_version(store, "project", key)["id"] == first.version_id
    assert [e["kind"] for e in hk.events(store)] == ["compiled", "compiled", "restored"]


def _correct_frame(store, folder, item, stars, previous=None):
    """A correction as the viewer records it: with all files of the photo's frame."""
    return memory.record_correction(store, source_hash=item.source_hash, folder=folder,
                                    file=item.frame.stem, user_stars=stars,
                                    assessment_id=store.latest_assessment(
                                        [item.source_hash])["id"],
                                    previous=previous, frame_hashes=item.lookup_hashes)


def _groups(store, folder):
    data = hk.build_input(store, "project", memory.folder_key(folder))
    return [[c["id"] for c in p["corrections"]] for p in data.photos]


def test_a_removed_photo_and_a_different_one_with_the_same_stem_stay_apart(store, tmp_path):
    """L3 (final review 3, first scenario): IMG.JPG corrected, removed; a different IMG.jpeg
    imported and corrected in the same folder. Both file rows stay in the store, but each
    correction recorded its own photo's files, so they are two photos."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "IMG.JPG", size=(1200, 800), color=(220, 30, 30))
    frames, _, _ = run(store, folder)
    first = _correct_frame(store, folder, frames[0], 2)
    (folder / "IMG.JPG").unlink()
    make_jpeg(folder / "IMG.jpeg", size=(1000, 700), color=(30, 30, 220))
    frames2, _, _ = run(store, folder)
    assert frames2[0].source_hash != frames[0].source_hash
    second = _correct_frame(store, folder, frames2[0], 5)
    assert _groups(store, folder) == [[first], [second]]


def test_two_contents_of_one_name_are_not_joined_through_another_folder(store, tmp_path):
    """L3 (second scenario): IMG_1.JPG corrected, replaced by a different photo and corrected
    again; another folder holds both contents as the JPEG and RAW of one frame. The two
    corrections recorded different files, so they stay two photos."""
    import os
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "IMG_1.JPG", size=(1200, 800), color=(200, 30, 30))
    frames, _, _ = run(store, folder)
    first = _correct_frame(store, folder, frames[0], 2)
    make_jpeg(folder / "IMG_1.JPG", size=(1000, 700), color=(30, 30, 200))
    os.utime(folder / "IMG_1.JPG", ns=(1_000_000_000, 1_000_000_000))
    frames2, _, _ = run(store, folder)
    second = _correct_frame(store, folder, frames2[0], 5)
    other = memory.folder_key(tmp_path / "other")
    store.record_file(other, "X.JPG", 10, 1, "jpeg", frames[0].source_hash)
    store.record_file(other, "X.CR2", 10, 1, "raw", frames2[0].source_hash)
    assert _groups(store, folder) == [[first], [second]]


def test_a_raw_and_jpeg_story_stays_one_photo_after_the_raw_slot_changes(store, tmp_path):
    """L3 (third scenario): a RAW correction, then a correction of its paired JPEG (recorded
    with both files); the RAW's files-table row is then overwritten by other content. The two
    corrections still share the RAW recorded with them: one photo."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    key = memory.folder_key(folder)
    raw_hash, jpeg_hash = "r" * 64, "j" * 64
    for name, kind, digest in (("IMG_3.CR2", "raw", raw_hash), ("IMG_3.JPG", "jpeg", jpeg_hash)):
        store.record_file(key, name, 10, 1, kind, digest)
    ids = {}
    for digest in (raw_hash, jpeg_hash):
        ids[digest] = store.record_assessment(
            source_hash=digest, cache_key=f"k-{digest[0]}", run_id="r", backend="ollama",
            model="m", prompt_sha="p", preview_key="v", preview_source="jpeg", status="ok",
            score=72, stars=4, reason="Sharp", uncertain=0, calls=1, log_path="x.jsonl")
    a = memory.record_correction(store, source_hash=raw_hash, folder=folder, file="IMG_3",
                                 user_stars=2, assessment_id=ids[raw_hash], previous=0,
                                 frame_hashes=[raw_hash])
    b = memory.record_correction(store, source_hash=jpeg_hash, folder=folder, file="IMG_3",
                                 user_stars=4, assessment_id=ids[jpeg_hash], previous=2,
                                 frame_hashes=[jpeg_hash, raw_hash])
    store.record_file(key, "IMG_3.CR2", 11, 2, "raw", "x" * 64)  # the RAW slot overwritten
    assert _groups(store, folder) == [[a, b]]


def test_corrections_from_before_the_photo_record_join_only_on_the_same_content(store,
                                                                                tmp_path):
    """L3 fallback (Lucas, 2026-12-08): corrections saved before photo identities were
    recorded are joined only when their source hash is the same; a RAW and its JPEG among
    them stay apart (not guessed from the files table)."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    key = memory.folder_key(folder)
    raw_hash, jpeg_hash = "r" * 64, "j" * 64
    for name, kind, digest in (("IMG_3.CR2", "raw", raw_hash), ("IMG_3.JPG", "jpeg", jpeg_hash)):
        store.record_file(key, name, 10, 1, kind, digest)
    ids = []
    for digest, stars in ((raw_hash, 2), (raw_hash, 3), (jpeg_hash, 4)):
        ids.append(store.execute(
            "INSERT INTO corrections (created_at, source_hash, folder, file, user_stars) "
            "VALUES (?,?,?,?,?) RETURNING id",
            ("2026-12-07T10:00:00+00:00", digest, key, "IMG_3", stars))[0]["id"])
    assert _groups(store, folder) == [[ids[0], ids[1]], [ids[2]]]


def _raw_correction(store, key, digest, stars, frame=None):
    """A correction row as stored; frame None is a correction from before photo records."""
    cid = store.execute(
        "INSERT INTO corrections (created_at, source_hash, folder, file, user_stars) "
        "VALUES (?,?,?,?,?) RETURNING id",
        ("2026-12-07T10:00:00+00:00", digest, key, "IMG_3", stars))[0]["id"]
    if frame is not None:
        store.execute("INSERT INTO correction_frames (correction_id, hashes) VALUES (?, ?)",
                      (cid, json.dumps(frame)))
    return cid


def test_older_corrections_of_two_contents_are_not_joined_through_newer_ones(store, tmp_path):
    """L3 (review 4, M1): older corrections of the RAW and of the JPEG, then newer ones of each
    recording the frame's two files. The newer two are one photo; neither older one joins a
    photo whose corrections came from another content, so the older two stay apart."""
    key = memory.folder_key(tmp_path / "shoot")
    raw_hash, jpeg_hash = "r" * 64, "j" * 64
    old_raw = _raw_correction(store, key, raw_hash, 2)
    old_jpeg = _raw_correction(store, key, jpeg_hash, 3)
    new_raw = _raw_correction(store, key, raw_hash, 4, [raw_hash, jpeg_hash])
    new_jpeg = _raw_correction(store, key, jpeg_hash, 5, [jpeg_hash, raw_hash])
    assert _groups(store, tmp_path / "shoot") == [[old_raw], [old_jpeg], [new_raw, new_jpeg]]


def test_an_older_correction_joins_newer_ones_of_the_same_content_only(store, tmp_path):
    """L3: an older correction joins a newer photo whose corrections all came from its
    content; the other content's older correction stays apart."""
    key = memory.folder_key(tmp_path / "shoot")
    raw_hash, jpeg_hash = "r" * 64, "j" * 64
    old_raw = _raw_correction(store, key, raw_hash, 2)
    old_jpeg = _raw_correction(store, key, jpeg_hash, 3)
    new_raw = _raw_correction(store, key, raw_hash, 4, [raw_hash])
    assert _groups(store, tmp_path / "shoot") == [[old_raw, new_raw], [old_jpeg]]


def test_a_correction_records_its_photos_files_and_nothing_else_changes(store, folder):
    """L3: the photo's files are recorded in their own table when the correction is made;
    the correction row and its memory-write record are as before (plain memory unchanged)."""
    frames, _, _ = run(store, folder)
    cid = _correct_frame(store, folder, frames[0], 2)
    rows = store.execute("SELECT correction_id, hashes FROM correction_frames")
    assert [(r["correction_id"], json.loads(r["hashes"])) for r in rows] == [
        (cid, frames[0].lookup_hashes)]
    columns = [r[1] for r in store.execute("PRAGMA table_info(corrections)")]
    assert "hashes" not in columns and "frame" not in " ".join(columns)
    written = [json.loads(x) for x in (store.memory_log_dir / memory.WRITES_LOG)
               .read_text(encoding="utf-8").splitlines()]
    assert [w["action"] for w in written] == ["correction"]


def _preset_only_setup(store, folder):
    """A folder with no compiled version of its own whose preset has an active version."""
    store.set_preset("landscape", "Prefer wide views.")
    key = memory.folder_key(folder)
    store.use_preset(key, "landscape")
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1, "Wires spoil it", scope="preset")
    preset = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [cid], "Wires across the sky lower a photo.")]))), "preset", "landscape")
    assert preset.status == "ok" and hk.active_version(store, "project", key) is None
    return key, preset.version_id


@pytest.mark.parametrize("after", range(1, 9))
def test_compiled_context_is_one_consistent_read(store, folder, after):
    """L4 (second interleaving): the folder's preset assignment is cleared on another
    connection after the n-th read compiled_context makes. Whatever n, the context is either
    refused (NoCompiledMemory) or complete: never empty text with compiled_versions []."""
    from photocull.store.db import Store
    key, preset_v = _preset_only_setup(store, folder)
    other = Store(store.data_dir)
    real = store.execute
    count = [0]

    def execute(sql, params=()):
        rows = real(sql, params)
        count[0] += 1
        if count[0] == after:
            other.use_preset(key, None)
        return rows

    store.execute = execute
    try:
        ctx = hk.compiled_context(store, folder)
    except hk.NoCompiledMemory:
        return
    finally:
        store.execute = real
        other.close()
    assert ctx.compiled_info()["compiled_versions"] == cv(preset=preset_v)
    assert "Wires across the sky lower a photo." in ctx.text


def test_compiled_run_losing_its_preset_after_the_check_refuses(store, folder, monkeypatch,
                                                                capsys):
    """L4 (first interleaving): the read-only check passes, then another process clears the
    folder's preset before the run opens the store: the run refuses as documented (exit 2,
    the same message), sends nothing and saves no preset given on the command line."""
    from photocull.store.db import Store
    key, _ = _preset_only_setup(store, folder)
    real = pipeline_main._compiled_preflight

    def preflight(data_dir, args):
        result = real(data_dir, args)
        other = Store(data_dir)
        other.use_preset(key, None)
        other.close()
        return result

    monkeypatch.setattr(pipeline_main, "_compiled_preflight", preflight)
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        pipeline_main.main([str(folder), "--data", str(store.data_dir), "--memory",
                            "compiled"])
    assert exc.value.code == 2 and backend.sent == []
    assert "no active compiled memory for this project" in capsys.readouterr().err


def _cp1252_stdout(monkeypatch):
    import io
    import sys
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    return stream


def _read(stream) -> str:
    stream.flush()
    return stream.buffer.getvalue().decode("cp1252")


def test_compile_prints_safely_on_a_console_that_cannot_show_the_text(store, folder,
                                                                     monkeypatch):
    """L8: a statement the console encoding cannot show (cp1252, strict): the version is saved
    and active once, the command exits 0 and prints the text escaped; the stored text keeps
    the characters."""
    import photocull.memory.__main__ as cli
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Too dark in the shadows")
    monkeypatch.setattr(cli, "Ollama", lambda model: FakeText(always(answer(rules=[a_rule(
        [cid], "A grey 天空 lowers a photo.")]))))
    out = _cp1252_stdout(monkeypatch)
    code = memory_cli(["--data", str(store.data_dir), "compile", str(folder), "--backend",
                       "ollama"])
    assert code == 0
    text = _read(out)
    assert "\\u5929\\u7a7a" in text
    stored = hk.versions(store)
    assert len(stored) == 1 and "天空" in stored[0]["rendered"]
    out = _cp1252_stdout(monkeypatch)
    assert memory_cli(["--data", str(store.data_dir), "compiled", "show",
                       str(stored[0]["id"]), "--full"]) == 0
    assert "\\u5929\\u7a7a" in _read(out)


def test_compiled_show_runs_under_a_strict_cp1252_console(store, folder, tmp_path):
    """L8, as a real process with PYTHONIOENCODING=cp1252:strict."""
    import os
    import subprocess
    import sys
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 3, "Too dark in the shadows")
    v = hk.compile_scope(store, FakeText(always(answer(rules=[a_rule(
        [cid], "A grey 天空 lowers a photo.")]))), "project", memory.folder_key(folder))
    from pathlib import Path
    src = str(Path(hk.__file__).resolve().parents[2])
    env = os.environ | {"PYTHONIOENCODING": "cp1252:strict", "PYTHONPATH": src}
    done = subprocess.run([sys.executable, "-m", "photocull.memory", "--data",
                           str(store.data_dir), "compiled", "show", str(v.version_id), "--full"],
                          check=False, env=env, capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode("cp1252", "replace")
    assert b"\\u5929\\u7a7a" in done.stdout
