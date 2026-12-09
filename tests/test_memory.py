"""T-8 memory on made-up photos: corrections, rules per change, one-off, presets, switches."""
import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from conftest import make_jpeg
from photocull.imaging.prepare import PREVIEW_SETTINGS, settings_key
from photocull.memory import rules as memory
from photocull.memory.__main__ import main as memory_cli
from photocull.metadata.ratings import write_jpeg_rating
from photocull.pipeline import __main__ as pipeline_main
from photocull.pipeline.assess import assess_frames, cache_key
from photocull.pipeline.prompt import CRITERIA_TEXT, PROMPT_SHA, user_text
from photocull.store.db import Store
from photocull.store.importer import import_folder
from test_pipeline import FakeBackend, ok

_spec = importlib.util.spec_from_file_location(
    "eval_score_t8", Path(__file__).parents[1] / "tools" / "eval" / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


def make_folder(root, name, n=3):
    folder = root / name
    folder.mkdir()
    for i in range(n):
        make_jpeg(folder / f"{name}{i}.JPG", size=(1200, 800), color=(40 * i, 90, 200 - 40 * i))
    return folder


@pytest.fixture
def folder(tmp_path):
    return make_folder(tmp_path, "shoot")


def run(store, folder, on=True, score_=70, preset=None, **kw):
    frames = import_folder(store, folder, settings=kw.get("settings", PREVIEW_SETTINGS)).frames
    backend = FakeBackend(ok(score=score_))
    summary = assess_frames(store, frames, backend,
                            memory=lambda: memory.context_for(store, folder, on=on, preset=preset),
                            **kw)
    return frames, backend, summary


def lines(summary):
    return [json.loads(x) for x in summary.log_path.read_text(encoding="utf-8").splitlines()]


def user_texts(backend):
    return [b["messages"][1]["content"] for b in backend.sent]


def writes(store):
    path = store.memory_log_dir / memory.WRITES_LOG
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def correct(store, folder, item, stars, reason=None, assessment_id=None, **kw):
    cid = memory.record_correction(store, source_hash=item.source_hash, folder=folder,
                                   file=item.frame.stem, user_stars=stars,
                                   assessment_id=assessment_id)
    rule = memory.add_reason(store, cid, reason, **kw) if reason else None
    return cid, rule


# ---- baseline unchanged ----

def test_no_memory_sends_the_baseline_text_and_key(store, folder):
    frames, backend, _ = run(store, folder, on=True)  # memory on, but nothing stored yet
    image_id = backend.sent[0]["messages"][1]["content"].rsplit("Image ID: ", 1)[1]
    assert user_texts(backend)[0] == f"{CRITERIA_TEXT}\n\nImage ID: {image_id}"
    # the T-6 cache key formula, so baseline answers stay valid
    old = hashlib.sha256("|".join([frames[0].source_hash, settings_key(PREVIEW_SETTINGS),
                                   PROMPT_SHA, "fake", "fake-model", "pipeline2"])
                         .encode()).hexdigest()[:20]
    assert cache_key(frames[0].source_hash, backend) == old
    assert store.assessment_for_cache_key(old) is not None


# ---- corrections ----

def test_correction_only_when_user_differs(store, folder):
    frames, _, _ = run(store, folder, score_=70)  # 4 stars
    assert correct(store, folder, frames[0], 4)[0] is None  # agrees
    cid, _ = correct(store, folder, frames[0], 2)
    rec = memory.correction(store, cid)
    preview = store.preview(frames[0].source_hash, settings_key(PREVIEW_SETTINGS))
    assert (rec["model_stars"], rec["model_score"], rec["user_stars"]) == (4, 70, 2)
    assert rec["preview_sha"] == preview["sha256"]
    assert rec["model_reason"] == "sharp subject" and rec["run_id"] and rec["prompt_sha"]
    assert json.loads(rec["memory"])["rule_ids"] == []
    assert rec["reason"] is None and rec["rule_id"] is None and rec["one_off"] == 0
    assert writes(store)[-1]["action"] == "correction"


def test_photo_without_answer_gives_no_correction(store, folder):
    frames = import_folder(store, folder).frames
    assert correct(store, folder, frames[0], 2)[0] is None


# ---- rules reach later photos ----

def test_reason_becomes_rule_sent_with_later_photos(store, folder, tmp_path):
    frames, _, _ = run(store, folder)
    cid, rule_id = correct(store, folder, frames[0], 1, "Tilted horizons are a reject for me")
    assert memory.correction(store, cid)["reason"] == "Tilted horizons are a reject for me"
    later = make_folder(folder, "more")  # new photos; the project is still the shoot folder
    for p in later.iterdir():
        p.rename(folder / p.name)
    frames2, backend2, summary2 = run(store, folder)
    texts = user_texts(backend2)
    assert len(texts) == 3  # only the new photos (the first three are cached)
    assert all("- " + memory.now()[:10] + ": Tilted horizons are a reject for me" in t
               for t in texts)
    assert all(memory.RULES_HEADER in t for t in texts)
    log = lines(summary2)
    reads = [x for x in log if x["kind"] == "memory"]
    assert len(reads) == 3 and all(x["on"] and [r["id"] for r in x["rules_read"]] == [rule_id]
                                   for x in reads)
    row = store.latest_assessment([frames2[-1].source_hash])
    assert json.loads(row["memory"])["rule_ids"] == [rule_id]
    # a later correction records the rules that were in effect
    cid2, _ = correct(store, folder, frames2[-1], 1)
    assert json.loads(memory.correction(store, cid2)["memory"])["rule_ids"] == [rule_id]


def test_rules_oldest_first(store, folder):
    frames, _, _ = run(store, folder)
    _, a = correct(store, folder, frames[0], 1, "first rule")
    _, b = correct(store, folder, frames[1], 2, "second rule")
    ctx = memory.context_for(store, folder, on=True)
    assert [r["id"] for r in ctx.rules] == [a, b]
    assert ctx.text.index("first rule") < ctx.text.index("second rule")


def test_project_rule_stays_in_its_folder(store, folder, tmp_path):
    frames, _, _ = run(store, folder)
    correct(store, folder, frames[0], 1, "only for this shoot")
    other = make_folder(tmp_path, "other")
    assert memory.context_for(store, other, on=True).rules == []


# ---- one-off ----

def test_one_off_keeps_rating_and_stores_no_rule_or_reason(store, folder):
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1)
    memory.mark_one_off(store, cid)
    rec = memory.correction(store, cid)
    assert (rec["one_off"], rec["reason"], rec["rule_id"], rec["user_stars"]) == (1, None, None, 1)
    assert [e["kind"] for e in rec["events"]] == ["one_off"]
    assert store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 0
    assert memory.context_for(store, folder, on=True).text == ""
    assert writes(store)[-1] == writes(store)[-1] | {"action": "one_off", "correction_id": cid}


def test_one_off_after_a_reason_withdraws_the_rule(store, folder):
    frames, _, _ = run(store, folder)
    cid, rule_id = correct(store, folder, frames[0], 1, "too dark")
    memory.mark_one_off(store, cid)
    assert memory.correction(store, cid)["reason"] is None
    assert store.execute("SELECT state FROM rules WHERE id=?", (rule_id,))[0]["state"] == "withdrawn"
    assert memory.context_for(store, folder, on=True).rules == []


# ---- one rule per correction (Lucas, 2026-12-07) ----

def active_texts(store, folder):
    return [r["text"] for r in memory.context_for(store, folder, on=True).rules]


@pytest.mark.parametrize("second", [5, 3])  # 2 -> 4 -> 5, and 2 -> 4 -> 3 (back down)
def test_two_changes_on_one_photo_give_two_active_rules(store, folder, second):
    frames, _, _ = run(store, folder, score_=30)  # the model gives 2 stars
    first_cid, first = correct(store, folder, frames[0], 4, "the faces are sharp")
    second_cid, other = correct(store, folder, frames[0], second, "but the horizon tilts")
    assert first_cid != second_cid and first != other
    assert active_texts(store, folder) == ["the faces are sharp", "but the horizon tilts"]
    rows = store.execute("SELECT correction_id, state, version FROM rules ORDER BY id")
    assert [tuple(r) for r in rows] == [(first_cid, "active", 1), (second_cid, "active", 1)]
    history = memory.correction(store, second_cid)["history"]  # newest first
    assert [(c["id"], c["user_stars"], c["state"]) for c in history] == [
        (second_cid, second, "active"), (first_cid, 4, "active")]


def test_editing_a_reason_twice_keeps_one_rule(store, folder):
    frames, _, _ = run(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "too dark")
    assert memory.add_reason(store, cid, "too dark and tilted") == rule
    assert memory.add_reason(store, cid, "tilted only") == rule
    rows = store.execute("SELECT * FROM rules")
    assert len(rows) == 1 and (rows[0]["id"], rows[0]["version"], rows[0]["state"],
                               rows[0]["text"]) == (rule, 3, "active", "tilted only")
    reasons = [e for e in memory.correction(store, cid)["events"] if e["kind"] == "reason"]
    assert [(e["text"], e["rule_id"]) for e in reasons] == [
        ("too dark", rule), ("too dark and tilted", rule), ("tilted only", rule)]
    assert active_texts(store, folder) == ["tilted only"]
    assert [w["action"] for w in writes(store)][-2:] == ["rule_updated", "rule_updated"]


def test_one_off_off_then_on_keeps_the_same_rule(store, folder):
    frames, _, _ = run(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.mark_one_off(store, cid)
    state = memory.correction(store, cid)
    assert (state["rule_id"], state["rule_state"], state["state"]) == (rule, "withdrawn", "off")
    assert active_texts(store, folder) == []
    assert memory.clear_one_off(store, cid) == rule
    memory.mark_one_off(store, cid)
    assert memory.clear_one_off(store, cid) == rule
    rows = store.execute("SELECT * FROM rules")
    assert len(rows) == 1 and (rows[0]["state"], rows[0]["version"]) == ("active", 1)
    assert active_texts(store, folder) == ["wires in the sky"]


def test_draft_then_one_off_then_undo_gives_one_rule_with_the_draft(store, folder):
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1)
    memory.mark_one_off(store, cid, draft="only the left edge is soft")
    assert store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 0
    rule = memory.clear_one_off(store, cid)
    rows = store.execute("SELECT * FROM rules")
    assert len(rows) == 1 and (rows[0]["id"], rows[0]["text"], rows[0]["version"]) == (
        rule, "only the left edge is soft", 1)
    memory.mark_one_off(store, cid)  # off and on again: still the same single rule
    assert memory.clear_one_off(store, cid) == rule
    assert store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 1


def test_one_off_toggled_without_text_makes_no_rule(store, folder):
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1)
    memory.mark_one_off(store, cid)
    assert memory.clear_one_off(store, cid) is None
    assert store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 0


def test_draft_on_a_saved_rule_becomes_its_text_after_undo(store, folder):
    frames, _, _ = run(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "too dark")
    memory.mark_one_off(store, cid, draft="too dark on the left")
    assert memory.clear_one_off(store, cid) == rule
    row = store.execute("SELECT * FROM rules")[0]
    assert (row["text"], row["version"], row["state"]) == ("too dark on the left", 2, "active")


def test_old_replaced_rules_stay_and_are_not_sent(store, folder):
    frames, _, _ = run(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "old wording")
    store.execute("UPDATE rules SET state='replaced' WHERE id=?", (rule,))  # an older store
    assert active_texts(store, folder) == []
    assert memory.correction(store, cid)["rule_id"] is None
    new = memory.add_reason(store, cid, "new wording")
    assert new != rule
    assert store.execute("SELECT state FROM rules WHERE id=?", (rule,))[0]["state"] == "replaced"
    assert active_texts(store, folder) == ["new wording"]


# ---- presets and the switch ----

def test_preset_text_sent_and_preset_rule_shared(store, folder, tmp_path):
    store.set_preset("landscape", "Landscapes: sharp foreground matters most.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, backend, summary = run(store, folder)
    assert all("Preset (landscape): Landscapes: sharp foreground matters most." in t
               for t in user_texts(backend))
    assert lines(summary)[0]["preset"] == "landscape"
    _, rule = correct(store, folder, frames[0], 1, "people in frame spoil it", scope="preset")
    other = make_folder(tmp_path, "trip2")
    store.use_preset(memory.folder_key(other), "landscape")
    assert [r["id"] for r in memory.context_for(store, other, on=True).rules] == [rule]
    assert memory.correction(store, 1)["preset_name"] == "landscape"


def test_memory_off_sends_no_rules_but_the_preset(store, folder):
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, _, _ = run(store, folder)
    correct(store, folder, frames[0], 1, "a rule")
    ctx = memory.context_for(store, folder, on=False)
    assert ctx.rules == [] and "a rule" not in ctx.text and "Prefer wide views." in ctx.text
    assert memory.context_for(store, folder, on=False, preset="").text == ""


def test_no_preset_flag_sends_the_baseline_and_keeps_the_folder_preset(store, folder,
                                                                        monkeypatch):
    """Reviews C-m2 / CL-m3: --memory off --no-preset reproduces the no-context baseline."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    backend = FakeBackend(ok(score=70))
    monkeypatch.setattr(pipeline_main, "Ollama", lambda model: backend)
    assert pipeline_main.main([str(folder), "--data", str(store.data_dir), "--memory", "off",
                               "--no-preset"]) == 0
    assert all(t == f"{CRITERIA_TEXT}\n\nImage ID: {t.rsplit(' ', 1)[1]}"
               for t in user_texts(backend))
    header = json.loads(next(store.log_dir.glob("*.jsonl")).read_text(
        encoding="utf-8").splitlines()[0])
    assert header["preset"] is None and header["memory_on"] is False
    assert store.folder_preset(memory.folder_key(folder)) == "landscape"


# ---- reviewed photos and preview size ----

def test_rated_answered_photo_is_not_reassessed(store, folder):
    frames, _, _ = run(store, folder)
    kept_id = store.latest_assessment([frames[0].source_hash])["id"]
    correct(store, folder, frames[1], 1, "new rule")
    write_jpeg_rating(frames[0].frame.jpeg, 3)  # rated by the user, read back by the import
    frames = import_folder(store, folder).frames
    assert [f.rating for f in frames] == [3, 0, 0]
    backend = FakeBackend(ok(score=10))
    summary = assess_frames(store, frames, backend,
                            memory=lambda: memory.context_for(store, folder, on=True))
    assert summary.kept_rated == 1 and summary.done == 2  # new rule: the others are asked again
    assert store.latest_assessment([frames[0].source_hash])["score"] == 70
    skipped = [x for x in lines(summary) if x["kind"] == "skipped"]
    assert skipped == [skipped[0] | {"file": "shoot0", "why": "kept_rated",
                                     "assessment_id": kept_id}]


def test_rated_photo_is_assessed_for_another_model_or_preview_size(store, folder):
    """Reviews C-m1 / CL-M3: the rated photo is kept only for the same backend, model and
    preview size."""
    frames, _, _ = run(store, folder)
    for item in frames:
        item.rating = 3
    other = FakeBackend(ok(score=10))
    other.model = "other-model"
    summary = assess_frames(store, frames, other)
    assert summary.kept_rated == 0 and summary.done == 3
    settings = PREVIEW_SETTINGS | {"long_edge": 512}
    frames = import_folder(store, folder, settings=settings).frames
    for item in frames:
        item.rating = 3
    summary = assess_frames(store, frames, FakeBackend(ok(score=10)), settings=settings)
    assert summary.kept_rated == 0 and summary.done == 3


def test_cached_and_failed_preview_photos_are_logged(store, folder):
    """Review C-m1: every photo has a line in the run log."""
    run(store, folder)
    make_jpeg(folder / "shoot9.JPG", size=(1200, 800), color=(5, 5, 5))
    frames = import_folder(store, folder, make_previews=False).frames  # shoot9: no preview
    summary = assess_frames(store, frames, FakeBackend(ok(score=10)),
                            memory=lambda: memory.context_for(store, folder, on=True))
    log = lines(summary)
    assert [(x["file"], x["why"]) for x in log if x["kind"] == "skipped"] == [
        ("shoot0", "cached"), ("shoot1", "cached"), ("shoot2", "cached")]
    assert [x["file"] for x in log if x["kind"] == "memory"] == ["shoot9"]
    loaded = score.load_run(summary.log_path)  # the scorer ignores the new kind of line
    assert list(loaded["results"]) == ["shoot9"] and summary.failed == 1


def test_preview_size_is_a_run_setting(store, folder):
    settings = PREVIEW_SETTINGS | {"long_edge": 512}
    frames, _, summary = run(store, folder, settings=settings)
    log = lines(summary)
    assert log[0]["preview_settings"]["long_edge"] == 512
    call = next(x for x in log if x["kind"] == "call")
    assert max(call["preview"]["size"]) == 512
    with Image.open(frames[0].preview_path) as im:
        assert max(im.size) == 512
    row = store.latest_assessment([frames[0].source_hash])
    assert row["preview_key"] == settings_key(settings) != settings_key(PREVIEW_SETTINGS)


# ---- the scoring script still reads the log ----

def test_score_script_reads_a_memory_log(store, folder):
    frames, _, _ = run(store, folder)
    correct(store, folder, frames[0], 1, "a rule")
    for p in make_folder(folder, "x").iterdir():
        p.rename(folder / p.name)
    _, _, summary = run(store, folder)
    loaded = score.load_run(summary.log_path)
    assert len(loaded["results"]) == 3 and loaded["header"]["memory_on"] is True
    assert all(r["status"] == "ok" for r in loaded["results"].values())


# ---- command line ----

def test_cli_lists_rules_with_their_record(store, folder, capsys):
    frames, _, _ = run(store, folder)
    correct(store, folder, frames[0], 1, "first")
    correct(store, folder, frames[0], 2, "second")
    assert memory_cli(["--data", str(store.data_dir), "list", "--all"]) == 0
    out = capsys.readouterr().out
    assert out.count("[active] project") == 2 and "2 rule(s)" in out
    assert "| v1 | correction #2 | created 20" in out and "| changed -" in out
    memory.add_reason(store, 2, "second, edited")
    assert memory_cli(["--data", str(store.data_dir), "list"]) == 0
    out = capsys.readouterr().out
    assert "| v2 | correction #2 |" in out and "| changed -" in out.split("#2 [")[0]
    assert "second, edited" in out and "changed 20" in out.split("#2 [")[1]


# ---- append-only history (Lucas, 2026-12-07) ----

def table(store, name):
    return [tuple(r) for r in store.execute(f"SELECT * FROM {name} ORDER BY id")]


def test_photo_corrected_twice_keeps_both_records_in_order(store, folder):
    frames, _, _ = run(store, folder)
    first, _ = correct(store, folder, frames[0], 1, "  The sky is blown out, reject  ")
    second, _ = correct(store, folder, frames[0], 3, "Actually the blown sky is fine here")
    rows = store.execute("SELECT * FROM corrections WHERE source_hash=? ORDER BY id",
                         (frames[0].source_hash,))
    assert [r["id"] for r in rows] == [first, second] and [r["user_stars"] for r in rows] == [1, 3]
    texts = [memory.correction(store, c)["events"][0]["text"] for c in (first, second)]
    assert texts == ["  The sky is blown out, reject  ", "Actually the blown sky is fine here"]
    # each change keeps its own rule; both are sent, oldest first
    assert [r["text"] for r in memory.context_for(store, folder, on=True).rules] == [
        "  The sky is blown out, reject  ", "Actually the blown sky is fine here"]


def test_reasons_and_one_off_are_appended_never_overwritten(store, folder):
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1, "too dark")
    corrections_before = table(store, "corrections")
    memory.add_reason(store, cid, "too dark and tilted")
    memory.mark_one_off(store, cid)
    memory.clear_one_off(store, cid)
    assert table(store, "corrections") == corrections_before  # the record itself never changes
    ev = memory.correction(store, cid)["events"]
    assert [(e["kind"], e["text"]) for e in ev] == [
        ("reason", "too dark"), ("reason", "too dark and tilted"),
        ("one_off", None), ("one_off_cleared", None)]
    events_before = table(store, "correction_events")
    memory.add_reason(store, cid, "tilted only")
    assert table(store, "correction_events")[:4] == events_before  # earlier events untouched
    state = memory.correction(store, cid)
    assert state["reason"] == "tilted only" and state["one_off"] == 0


def test_one_off_keeps_typed_reason_as_withdrawn_history(store, folder):
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.mark_one_off(store, cid)
    state = memory.correction(store, cid)
    assert state["one_off"] == 1 and state["reason"] is None and state["rule_state"] == "withdrawn"
    assert state["events"][0]["text"] == "wires in the sky"  # kept, withdrawn by the one-off
    assert memory.context_for(store, folder, on=True).text == ""  # nothing learned or sent


def test_database_refuses_changes_to_the_history(store, folder):
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1, "too dark")
    for sql in ("UPDATE corrections SET user_stars=5", "DELETE FROM corrections",
                "UPDATE correction_events SET text='x'", "DELETE FROM correction_events"):
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.execute(sql)
    assert memory.correction(store, cid)["reason"] == "too dark"


# ---- fix round after the T-8/T-9 reviews ----

def test_baseline_prompt_is_fixed():
    """Review C-n1: fixed literals, not the live constants, so a change cannot pass unseen."""
    assert PROMPT_SHA == "52840767da43fbfb"
    assert user_text("img-0000000000") == (
        "Criteria:\n"
        "1. Technical: focus on the main subject, exposure, motion blur that was not intended.\n"
        "2. Composition: framing, horizon, distracting elements at the edges.\n"
        "3. Moment and content: expression, gesture, light, what the picture shows.\n"
        "Intentional softness, fog or blur that serves the picture is not a fault.\n"
        "What the score means to this photographer:\n"
        "- 0 to 19: cannot be used and cannot be improved. A straight cut.\n"
        "- 20 to 39: just better than that. May be usable after heavy edits or where the whole"
        " frame is not\n"
        "  needed. May have a large defect such as a reflection or something blocking the view,"
        " but is not useless.\n"
        "- 40 to 59: an OK image, not bad, nothing stands out. May need fixes, and even fixed it"
        " is unlikely\n"
        "  to be stunning.\n"
        "- 60 to 79: good. Worth posting on social media after editing, but not a representative"
        " piece.\n"
        "- 80 to 100: amazing. Good enough to send to a top magazine or to represent the"
        " photographer.\n"
        "Out of focus or camera shake: a photo that is out of focus or blurred by camera shake"
        " scores 0 to\n"
        "19 for the most part, even when composition and everything else are perfect, because"
        " blur cannot\n"
        "be recovered. The exception is blur that is intentional: for example movement used to"
        " keep one\n"
        "thing sharp while the rest blurs, or to make interesting shapes and blurs.\n"
        "Easy edits: judge the photo with small edits in mind (a simple crop, straightening,"
        " small colour and\n"
        "curve changes), not only on how the file looks now.\n"
        "\n"
        "Image ID: img-0000000000")


def test_tuned_prompt_keeps_old_criteria_and_order():
    """Experiment 1: the old five lines lead unchanged; criteria, then memory, then image ID."""
    old = ("Criteria:\n"
           "1. Technical: focus on the main subject, exposure, motion blur that was not intended.\n"
           "2. Composition: framing, horizon, distracting elements at the edges.\n"
           "3. Moment and content: expression, gesture, light, what the picture shows.\n"
           "Intentional softness, fog or blur that serves the picture is not a fault.\n")
    assert CRITERIA_TEXT.startswith(old)
    assert user_text("img-1", "Preset (x): y") == (
        f"{CRITERIA_TEXT}\n\nPreset (x): y\n\nImage ID: img-1")
    assert PROMPT_SHA != "ddd482e9d757a4a2"
    assert len(PROMPT_SHA) == 16 and all(c in "0123456789abcdef" for c in PROMPT_SHA)


def test_rule_change_is_one_transaction(store, folder, monkeypatch):
    """Reviews C-M9 / CL-m6: a failure part way leaves the old rule active and logs nothing."""
    frames, _, _ = run(store, folder)
    _, old = correct(store, folder, frames[0], 1, "first reason")
    cid, _ = correct(store, folder, frames[0], 2)
    logged = len(writes(store))

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("made-up failure")
    monkeypatch.setattr(memory, "_event", broken)
    with pytest.raises(sqlite3.OperationalError):
        memory.add_reason(store, cid, "second reason")
    assert [r["id"] for r in memory.context_for(store, folder, on=True).rules] == [old]
    assert store.execute("SELECT COUNT(*) AS n FROM rules")[0]["n"] == 1
    assert len(writes(store)) == logged


def test_audit_log_is_not_in_the_run_log_folder(store, folder):
    """Reviews C-m9 / CL-m7: score.py logs/*.jsonl must not pick it up."""
    frames, _, _ = run(store, folder)
    correct(store, folder, frames[0], 1, "a rule")
    assert (store.data_dir / "memory-log" / memory.WRITES_LOG).is_file()
    assert [p.name for p in store.log_dir.glob("*.jsonl") if "memory" in p.name] == []
    for path in store.log_dir.glob("*.jsonl"):
        score.load_run(path)


def test_undoing_a_one_off_makes_the_reason_a_rule_again(store, folder):
    """I-12 part 1."""
    frames, _, _ = run(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky", scope="project")
    memory.mark_one_off(store, cid)
    assert memory.context_for(store, folder, on=True).rules == []
    again = memory.clear_one_off(store, cid)
    state = memory.correction(store, cid)
    assert again == rule and state["rule_id"] == rule  # the same rule, switched on again
    assert (state["reason"], state["scope"], state["one_off"]) == ("wires in the sky", "project", 0)
    assert [e["kind"] for e in state["events"]] == ["reason", "one_off", "one_off_cleared"]
    assert [r["text"] for r in memory.context_for(store, folder, on=True).rules] == [
        "wires in the sky"]


def test_one_off_keeps_an_unsaved_draft_and_undo_uses_it(store, folder):
    """Review C-m5: text typed but not saved survives "Not this time" as withdrawn history."""
    frames, _, _ = run(store, folder)
    cid, _ = correct(store, folder, frames[0], 1)
    memory.mark_one_off(store, cid, draft="only the left edge is soft")
    state = memory.correction(store, cid)
    assert state["events"][-1]["text"] == "only the left edge is soft" and state["rule_id"] is None
    assert memory.context_for(store, folder, on=True).rules == []
    memory.clear_one_off(store, cid)
    assert memory.correction(store, cid)["reason"] == "only the left edge is soft"


def test_same_rating_again_is_the_same_correction(store, folder):
    """I-12 / C-m6 / CL-m2: pressing the same differing rating again adds no record."""
    frames, _, _ = run(store, folder)
    first, _ = correct(store, folder, frames[0], 2, "too dark")
    second, _ = correct(store, folder, frames[0], 2)
    assert first == second
    assert store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 1
    assert memory.correction(store, first)["reason"] == "too dark"
    third, _ = correct(store, folder, frames[0], 1)  # a different rating is a new record
    assert third != first


def test_one_off_on_a_later_change_leaves_the_earlier_rule_active(store, folder):
    """Review CL-m1, under one rule per correction."""
    frames, _, _ = run(store, folder)
    first, rule = correct(store, folder, frames[0], 1, "too dark")
    cid, _ = correct(store, folder, frames[0], 2)
    memory.mark_one_off(store, cid)
    state = memory.correction(store, cid)
    assert state["rule_id"] is None and state["state"] == "off"
    assert [(c["id"], c["text"], c["state"]) for c in state["history"]] == [
        (cid, None, "off"), (first, "too dark", "active")]
    assert [r["id"] for r in memory.context_for(store, folder, on=True).rules] == [rule]


def test_correction_cites_the_answer_shown(store, folder):
    """Reviews C-M8 / CL-m8: the viewer passes the answer it displays."""
    frames, _, _ = run(store, folder, score_=70)  # 4 stars
    shown = store.latest_assessment([frames[0].source_hash])["id"]
    newer = FakeBackend(ok(score=30))
    newer.model = "newer-model"
    assess_frames(store, frames[:1], newer)  # a newer answer the user has not seen: 2 stars
    cid, _ = correct(store, folder, frames[0], 2, assessment_id=shown)
    rec = memory.correction(store, cid)
    assert (rec["assessment_id"], rec["model_stars"]) == (shown, 4)


def test_correction_keeps_what_was_sent_not_the_current_state(store, folder):
    """Review C-m3: preset text and preview hash as sent, from the assessment."""
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, _, _ = run(store, folder)
    row = store.latest_assessment([frames[0].source_hash])
    sent = json.loads(row["memory"])
    assert sent["preset_text"] == "Prefer wide views." and len(sent["preview_sha"]) == 64
    store.set_preset("landscape", "Changed later.")
    store.record_preview(frames[0].source_hash, row["preview_key"], "{}", "jpeg", "x.jpg",
                         "f" * 64, 1, 1)  # the preview was made again since
    cid, _ = correct(store, folder, frames[0], 1)
    rec = memory.correction(store, cid)
    assert rec["preview_sha"] == sent["preview_sha"]
    assert json.loads(rec["memory"])["preset_text"] == "Prefer wide views."
    assert (rec["preset_name"], rec["preset_text"]) == ("landscape", "Changed later.")


def test_change_back_to_the_model_stars_is_a_correction(store, folder):
    """Lucas, 2026-12-07: 4 -> 2 -> 4 (the model's stars) is a change and gets a reason field."""
    frames, _, _ = run(store, folder, score_=70)  # 4 stars
    first, _ = correct(store, folder, frames[0], 2, "too dark")
    back, _ = correct(store, folder, frames[0], 4, "fine after all")
    assert back is not None and back != first
    rec = memory.correction(store, back)
    assert (rec["model_stars"], rec["user_stars"], rec["state"]) == (4, 4, "active")
    assert [(c["id"], c["user_stars"]) for c in rec["history"]] == [(back, 4), (first, 2)]
    assert correct(store, folder, frames[0], 4)[0] == back  # the same rating again: same record
    assert store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 2
    assert correct(store, folder, frames[1], 4)[0] is None  # a first rating that agrees: nothing
    assert active_texts(store, folder) == ["too dark", "fine after all"]


def test_clearing_is_a_change_with_its_own_rule(store, folder):
    """Lucas, 2026-12-07: clearing (0) is a correction; it switches off no earlier rule."""
    frames, _, _ = run(store, folder, score_=70)  # 4 stars
    first, rule = correct(store, folder, frames[0], 2, "too dark")
    cleared, cleared_rule = correct(store, folder, frames[0], 0, "decide later")
    assert cleared not in (None, first) and cleared_rule not in (None, rule)
    rec = memory.correction(store, cleared)
    assert (rec["model_stars"], rec["user_stars"], rec["state"]) == (4, 0, "active")
    assert [(c["id"], c["user_stars"], c["state"]) for c in rec["history"]] == [
        (cleared, 0, "active"), (first, 2, "active")]
    assert active_texts(store, folder) == ["too dark", "decide later"]
    assert correct(store, folder, frames[0], 0)[0] == cleared  # cleared again: no new record
    assert store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 2
    # without an earlier change, clearing still differs from the model's 1-5 stars
    alone, _ = correct(store, folder, frames[1], 0)
    assert memory.correction(store, alone)["user_stars"] == 0
    assert correct(store, folder, frames[2], 4)[0] is None  # a first rating that agrees: nothing


# ---- Clear and deleting rules (Lucas, final spec 2026-12-08) ----

def history(store, item):
    return [(c["user_stars"], c["previous_stars"], c["state"])
            for c in memory.photo_history(store, item.source_hash)]


def test_previous_is_the_real_previous_rating_even_without_a_reason(store, folder):
    frames, _, _ = run(store, folder, score_=70)  # 4 stars
    correct(store, folder, frames[0], 1, "too dark")
    correct(store, folder, frames[0], 2)  # no reason: not listed in the bar, still the previous
    correct(store, folder, frames[0], 5, "great after all")
    correct(store, folder, frames[0], 0, "decide later")  # cleared
    assert [(u, p) for u, p, _ in history(store, frames[0])] == [(0, 5), (5, 2), (2, 1), (1, None)]
    cid = memory.latest_correction(store, [frames[0].source_hash])["id"]
    assert [c["user_stars"] for c in memory.correction(store, cid)["history"]] == [0, 5, 2, 1]


def test_clear_switches_the_earlier_rules_off(store, folder):
    frames, _, _ = run(store, folder, score_=70)
    first, _ = correct(store, folder, frames[0], 1, "too dark")
    correct(store, folder, frames[1], 2, "other photo")
    cleared, _ = correct(store, folder, frames[0], 0)
    assert memory.switch_off_rules(store, frames[0].source_hash, keep=cleared) == [first]
    assert active_texts(store, folder) == ["other photo"]
    memory.add_reason(store, cleared, "decide later")
    assert active_texts(store, folder) == ["other photo", "decide later"]
    assert [e["kind"] for e in memory.events(store, first)] == ["reason", "one_off"]
    assert memory.clear_one_off(store, first) is not None  # each can be switched on again
    assert active_texts(store, folder) == ["too dark", "other photo", "decide later"]


def test_a_rule_is_deleted_only_while_off_and_its_text_stays(store, folder):
    frames, _, _ = run(store, folder, score_=70)
    cid, rule = correct(store, folder, frames[0], 1, "too dark")
    assert memory.delete_rule(store, cid) is False  # active: no delete
    memory.mark_one_off(store, cid)
    assert memory.delete_rule(store, cid) is True
    assert active_texts(store, folder) == []
    rec = memory.correction(store, cid)
    assert (rec["state"], rec["text"], rec["reason"]) == ("deleted", None, None)
    assert [(e["kind"], e["text"]) for e in rec["events"]] == [
        ("reason", "too dark"), ("one_off", None), ("deleted", None)]  # the text is kept
    assert store.execute("SELECT state FROM rules WHERE id=?", (rule,))[0]["state"] == "deleted"
    assert memory.clear_one_off(store, cid) is None  # cannot be undone
    assert active_texts(store, folder) == []
    assert memory.delete_rule(store, cid) is False  # already deleted
    assert any(w["action"] == "rule_deleted" for w in writes(store))


def test_a_new_reason_after_a_deletion_makes_a_new_rule(store, folder):
    frames, _, _ = run(store, folder, score_=70)
    cid, rule = correct(store, folder, frames[0], 1, "too dark")
    memory.mark_one_off(store, cid)
    memory.delete_rule(store, cid)
    new = memory.add_reason(store, cid, "really too dark")
    assert new not in (None, rule) and active_texts(store, folder) == ["really too dark"]
    assert memory.correction(store, cid)["state"] == "active"


def test_a_store_from_the_first_build_still_opens(tmp_path, folder):
    """Hand-test stores of 2026-12-07 hold a removals table and rules in state 'removed'."""
    data = tmp_path / "old"
    store = Store(data)
    frames, _, _ = run(store, folder, score_=70)
    cid, rule = correct(store, folder, frames[0], 2, "too dark")
    store.execute("CREATE TABLE removals (id INTEGER PRIMARY KEY, created_at TEXT, "
                  "source_hash TEXT, folder TEXT, file TEXT, last_correction_id INTEGER, "
                  "rule_ids TEXT)")
    store.execute("INSERT INTO removals VALUES (1, 'x', 'h', 'f', 'n', 1, '[]')")
    store.execute("UPDATE rules SET state='removed' WHERE id=?", (rule,))
    store.execute("PRAGMA user_version = 3")
    store.close()
    store = Store(data)
    assert store.execute("SELECT COUNT(*) AS n FROM removals")[0]["n"] == 1  # left alone
    assert memory.correction(store, cid)["state"] == "off" and active_texts(store, folder) == []
    assert memory.delete_rule(store, cid) is True
    assert memory.correction(store, cid)["state"] == "deleted"
    assert memory_cli(["--data", str(data), "corrections"]) == 0
    store.close()


def test_a_new_store_has_no_removals_table(store):
    names = {r["name"] for r in store.execute("SELECT name FROM sqlite_master")}
    assert "removals" not in names


def test_cli_shows_the_deleted_rule_with_its_text(store, folder, capsys):
    frames, _, _ = run(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "too dark")
    memory.mark_one_off(store, cid)
    memory.delete_rule(store, cid)
    assert memory_cli(["--data", str(store.data_dir), "corrections"]) == 0
    out = capsys.readouterr().out
    assert "'too dark'" in out and f"rule #{rule} deleted" in out
    assert memory_cli(["--data", str(store.data_dir), "list", "--all"]) == 0
    assert "[deleted]" in capsys.readouterr().out


# ---- fix round after the final reviews of 2026-12-08 (T-8 F1 to F11) ----

def answer_for(store, source_hash, stars=4, status="ok", **extra):
    fields = {"source_hash": source_hash, "cache_key": f"k-{source_hash}-{status}",
              "run_id": "r", "backend": "fake", "model": "fake-model", "prompt_sha": PROMPT_SHA,
              "preview_key": settings_key(PREVIEW_SETTINGS), "preview_source": "jpeg",
              "status": status, "calls": 1, "log_path": "x.jsonl"}
    if status == "ok":
        fields |= {"score": 72, "stars": stars, "reason": "Sharp", "uncertain": 0}
    return store.record_assessment(**(fields | extra))


def test_history_and_clear_cover_every_file_of_the_frame(store, folder):
    """F2 (C2-2, S-4): a rule saved under the RAW's hash before the JPEG appeared."""
    raw_answer = answer_for(store, "raw-hash")
    first = memory.record_correction(store, source_hash="raw-hash", folder=folder, file="A",
                                     user_stars=2, assessment_id=raw_answer)
    memory.add_reason(store, first, "RAW rule")
    both = ["jpeg-hash", "raw-hash"]
    cleared = memory.record_correction(store, source_hash="jpeg-hash", folder=folder, file="A",
                                       user_stars=0, assessment_id=raw_answer, previous=2,
                                       frame_hashes=both)
    assert cleared not in (None, first)
    assert memory.switch_off_rules(store, both, keep=cleared) == [first]
    assert active_texts(store, folder) == []
    assert [c["id"] for c in memory.photo_history(store, both)] == [cleared, first]
    assert [c["id"] for c in memory.correction(store, cleared, hashes=both)["history"]] == [
        cleared, first]


def test_each_change_keeps_the_rating_it_replaced(store, folder):
    """F3 (C2-3, S-2): Apply writes no correction, so the previous rating is stored with each
    change; a Clear after an Apply is a new change. Old rows fall back to the chain."""
    frames, _, _ = run(store, folder, score_=70)  # 4 stars
    item = frames[0]

    def change(stars, previous):
        return memory.record_correction(store, source_hash=item.source_hash, folder=folder,
                                        file=item.frame.stem, user_stars=stars,
                                        previous=previous)
    first = change(2, 0)
    clear = change(0, 2)
    memory.add_reason(store, clear, "clear one")
    second_clear = change(0, 4)  # after Apply wrote the model's 4
    assert second_clear not in (None, clear)
    assert change(0, 0) == second_clear  # no change: nothing new
    after_apply = change(5, 4)
    assert history(store, item) == [(5, 4, ""), (0, 4, ""), (0, 2, "active"), (2, None, "")]
    assert store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 4
    assert first < clear < second_clear < after_apply
    old = correct(store, folder, frames[1], 2)[0]  # no previous given: derived, as before
    assert memory.correction(store, old)["previous_stars"] is None


def test_import_gives_the_pipeline_the_folders_file_rating(store, folder):
    """The rating run reads the user's rating as this folder's files say, the same reading the
    window shows. Reversed on 2026-12-09 (it was F6, C2-7: the app's row won over the file):
    the store keys a rating by content from any folder, so a copy in another folder was
    skipped as "rated by you" while the window showed it unrated; the run must agree with the
    window. The stored rows are left as they are."""
    frames, _, _ = run(store, folder)
    store.record_rating(frames[0].source_hash, 5, "app")  # the file still says 0
    store.record_rating(frames[1].source_hash, 0, "app")  # cleared in the app...
    write_jpeg_rating(frames[1].frame.jpeg, 3)  # ...then another program wrote 3
    write_jpeg_rating(frames[2].frame.jpeg, 2)  # rated elsewhere, never in the app
    frames = import_folder(store, folder).frames
    assert [f.rating for f in frames] == [0, 3, 2]
    backend = FakeBackend(ok(score=10))
    summary = assess_frames(store, frames, backend,
                            memory=lambda: memory.context_for(store, folder, on=True))
    assert summary.kept_rated == 2  # frames 1 and 2 carry a rating; frame 0 does not
    assert [x["file"] for x in lines(summary)
            if x["kind"] == "skipped" and x["why"] == "kept_rated"] == ["shoot1", "shoot2"]
    assert dict(store.rating(frames[0].source_hash)) | {"updated_at": None} == {
        "source_hash": frames[0].source_hash, "rating": 5, "origin": "app", "updated_at": None}
    assert store.rating(frames[1].source_hash)["rating"] == 0


def rated_in_folder_a(store, tmp_path):
    """Folder A rated by the model, then its first photo rated 1 in the app (file and store)
    with a reason; folder B holds an unrated copy of that photo, made before the rating."""
    a = make_folder(tmp_path, "a")
    frames, _, _ = run(store, a)
    b = tmp_path / "b"
    b.mkdir()
    (b / "a0.JPG").write_bytes((a / "a0.JPG").read_bytes())
    write_jpeg_rating(frames[0].frame.jpeg, 1)
    store.record_rating(frames[0].source_hash, 1, "app")
    shown = store.latest_assessment([frames[0].source_hash])["id"]
    correct(store, a, frames[0], 1, "Tilted horizon.", assessment_id=shown)
    return a, b, frames[0].source_hash


def a_state(store, source_hash):
    return (dict(store.rating(source_hash)),
            [dict(r) for r in store.execute("SELECT * FROM corrections ORDER BY id")],
            [dict(r) for r in store.execute("SELECT * FROM correction_events ORDER BY id")])


def test_copy_rated_in_this_folder_is_kept(store, tmp_path):
    """Row 2: rated by the user in this folder (files and store): skipped as rated by you."""
    a, _b, _source_hash = rated_in_folder_a(store, tmp_path)
    frames = import_folder(store, a).frames
    backend = FakeBackend(ok(score=10))
    summary = assess_frames(store, frames, backend,
                            memory=lambda: memory.context_for(store, a, on=True))
    assert summary.kept_rated == 1
    assert [x["file"] for x in lines(summary) if x["kind"] == "skipped"
            and x["why"] == "kept_rated"] == ["a0"]


def test_unrated_copy_of_a_photo_rated_elsewhere_gets_a_model_answer(store, tmp_path):
    """Row 3: B's copy has unrated files, so it is not "rated by you": with a different
    memory (B's own preset) it gets a new model answer; A's rating and correction stay."""
    _a, b, source_hash = rated_in_folder_a(store, tmp_path)
    before = a_state(store, source_hash)
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(b), "landscape")
    frames = import_folder(store, b).frames
    assert [f.source_hash for f in frames] == [source_hash] and frames[0].rating == 0
    backend = FakeBackend(ok(score=10))
    summary = assess_frames(store, frames, backend,
                            memory=lambda: memory.context_for(store, b, on=True))
    assert (summary.kept_rated, summary.cached, summary.done) == (0, 0, 1)
    assert len(backend.sent) == 1
    assert a_state(store, source_hash) == before


def test_unrated_copy_with_a_cached_answer_counts_as_already_done(store, tmp_path):
    """Row 4: the same copy, with an answer stored under the same cache key (A's run, same
    memory): already done, no model call."""
    _a, b, source_hash = rated_in_folder_a(store, tmp_path)
    before = a_state(store, source_hash)
    frames = import_folder(store, b).frames
    backend = FakeBackend(ok(score=10))
    summary = assess_frames(store, frames, backend,
                            memory=lambda: memory.context_for(store, b, on=True))
    assert (summary.kept_rated, summary.cached, summary.done) == (0, 1, 0)
    assert backend.sent == []
    assert a_state(store, source_hash) == before


@pytest.mark.parametrize("table, column, value", [("corrections", "user_stars", 5),
                                                  ("correction_events", "text", "rewritten")])
def test_insert_or_replace_cannot_rewrite_the_history(store, folder, table, column, value):
    """F8 (C2-9): REPLACE deletes the old row first; the database refuses that too."""
    frames, _, _ = run(store, folder)
    correct(store, folder, frames[0], 2, "original")
    row = dict(store.execute(f"SELECT * FROM {table} ORDER BY id LIMIT 1")[0])
    before = dict(row)
    row[column] = value
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        store.execute(f"INSERT OR REPLACE INTO {table} ({', '.join(row)}) VALUES "
                      f"({', '.join('?' for _ in row)})", tuple(row.values()))
    assert dict(store.execute(f"SELECT * FROM {table} ORDER BY id LIMIT 1")[0]) == before


def test_rated_photo_is_assessed_again_under_another_prompt(store, folder):
    """F10 (S-6): the kept answer must come from the current prompt."""
    frames = import_folder(store, folder).frames
    answer_for(store, frames[0].source_hash, prompt_sha="0000older000000", cache_key="old")
    write_jpeg_rating(frames[0].frame.jpeg, 3)
    frames = import_folder(store, folder).frames
    summary = assess_frames(store, frames, FakeBackend(ok(score=10)))
    assert summary.kept_rated == 0 and summary.done == 3


_OLD_V1 = """
CREATE TABLE files (folder TEXT NOT NULL, name TEXT NOT NULL, size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL, kind TEXT NOT NULL, content_hash TEXT NOT NULL,
    last_seen TEXT NOT NULL, PRIMARY KEY (folder, name));
CREATE TABLE previews (source_hash TEXT NOT NULL, preview_key TEXT NOT NULL,
    settings TEXT NOT NULL, source TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (source_hash, preview_key));
CREATE TABLE ratings (source_hash TEXT PRIMARY KEY, rating INTEGER NOT NULL,
    origin TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE assessments (id INTEGER PRIMARY KEY, source_hash TEXT NOT NULL,
    cache_key TEXT NOT NULL, run_id TEXT NOT NULL, created_at TEXT NOT NULL,
    backend TEXT NOT NULL, model TEXT NOT NULL, served_model TEXT, prompt_sha TEXT NOT NULL,
    preview_key TEXT NOT NULL, preview_source TEXT NOT NULL, status TEXT NOT NULL,
    score INTEGER, stars INTEGER, reason TEXT, uncertain INTEGER, detail_request TEXT,
    error TEXT, calls INTEGER NOT NULL, log_path TEXT NOT NULL);
"""
# Memory tables as the hand-test stores of 2026-12-07 hold them (versions 2 and 3): the first
# build's corrections table with its reason, one_off and rule_id columns.
_OLD_MEMORY = """
CREATE TABLE corrections (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL,
    source_hash TEXT NOT NULL, folder TEXT NOT NULL, file TEXT NOT NULL, assessment_id INTEGER,
    preview_sha TEXT, model_score INTEGER, model_stars INTEGER, model_reason TEXT, run_id TEXT,
    prompt_sha TEXT, memory TEXT, preset_name TEXT, preset_text TEXT,
    user_stars INTEGER NOT NULL, reason TEXT, one_off INTEGER NOT NULL DEFAULT 0,
    rule_id INTEGER);
CREATE TABLE correction_events (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL,
    correction_id INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT, scope TEXT, rule_id INTEGER);
CREATE TRIGGER corrections_no_update BEFORE UPDATE ON corrections
BEGIN SELECT RAISE(ABORT, 'corrections are append-only'); END;
CREATE TRIGGER corrections_no_delete BEFORE DELETE ON corrections
BEGIN SELECT RAISE(ABORT, 'corrections are append-only'); END;
CREATE TABLE rules (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, text TEXT NOT NULL,
    scope TEXT NOT NULL, scope_key TEXT NOT NULL, correction_id INTEGER NOT NULL,
    source_hash TEXT NOT NULL, version INTEGER NOT NULL, replaces INTEGER,
    state TEXT NOT NULL, changed_at TEXT);
CREATE TABLE presets (name TEXT PRIMARY KEY, text TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE folder_presets (folder TEXT PRIMARY KEY, preset TEXT NOT NULL);
INSERT INTO corrections (id, created_at, source_hash, folder, file, assessment_id,
    model_stars, user_stars, reason, one_off, rule_id)
    VALUES (1, '2026-12-07T10:00:00+00:00', 'h1', '{folder}', 'A', 1, 4, 2, 'too dark', 0, 1);
INSERT INTO correction_events VALUES (1, '2026-12-07T10:00:01+00:00', 1, 'reason',
    'too dark', 'project', 1);
INSERT INTO rules VALUES (1, '2026-12-07T10:00:01+00:00', 'too dark', 'project', '{folder}',
    1, 'h1', 1, NULL, 'active', NULL);
"""


@pytest.mark.parametrize("version", [1, 2, 3])
def test_stores_of_every_earlier_version_open_and_keep_their_history(tmp_path, folder,
                                                                     version):
    """F11 (C2-10): real earlier table layouts, not the current schema with a version number.
    The rule and history survive, the new previous_stars column is added, and new changes
    work after reopening."""
    data = tmp_path / f"v{version}"
    data.mkdir()
    key = memory.folder_key(folder)
    script = _OLD_V1 + ("" if version == 1 else _OLD_MEMORY.replace("{folder}", key))
    with sqlite3.connect(data / "photocull.sqlite3") as conn:
        conn.executescript(script)
        if version > 1:
            conn.execute("ALTER TABLE assessments ADD COLUMN memory TEXT")
        conn.execute("INSERT INTO assessments (id, source_hash, cache_key, run_id, created_at, "
                     "backend, model, prompt_sha, preview_key, preview_source, status, score, "
                     "stars, calls, log_path) VALUES (1, 'h1', 'k', 'r', 'x', 'fake', 'm', 'p', "
                     "'v', 'jpeg', 'ok', 72, 4, 1, 'x')")
        conn.execute(f"PRAGMA user_version = {version}")
    conn.close()
    for _ in range(2):  # opened, then reopened
        store = Store(data)
        assert store.execute("PRAGMA user_version")[0][0] == 5
        assert "previous_stars" in {r[1] for r in store.execute("PRAGMA table_info(corrections)")}
        assert {"image_kind", "instruction_text"} <= {
            r[1] for r in store.execute("PRAGMA table_info(assessments)")}
        store.close()
    store = Store(data)
    expected = [] if version == 1 else ["too dark"]
    assert active_texts(store, folder) == expected
    cid = memory.record_correction(store, source_hash="h1", folder=folder, file="A",
                                   user_stars=0, previous=2, assessment_id=1)
    memory.add_reason(store, cid, "decide later")
    assert active_texts(store, folder) == expected + ["decide later"]
    assert [(c["user_stars"], c["previous_stars"]) for c in memory.photo_history(store, "h1")] \
        == ([(0, 2)] if version == 1 else [(0, 2), (2, None)])
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        store.execute("UPDATE corrections SET user_stars=5")
    store.close()


def test_every_memory_action_only_appends_to_the_history(store, folder):
    """F11 (S-8): replaces the source-text scan. After each action of the viewer and the
    library, every earlier history row is still there, unchanged."""
    frames, _, _ = run(store, folder, score_=70)
    item = frames[0]

    def snapshot():
        return {t: [tuple(r) for r in store.execute(f"SELECT * FROM {t} ORDER BY id")]
                for t in ("corrections", "correction_events")}

    def change(stars, previous):
        return memory.record_correction(store, source_hash=item.source_hash, folder=folder,
                                        file=item.frame.stem, user_stars=stars,
                                        previous=previous)
    state = {"cid": None}
    steps = [
        lambda: state.update(cid=change(2, 0)),
        lambda: memory.add_reason(store, state["cid"], "too dark"),
        lambda: memory.add_reason(store, state["cid"], "too dark, really", scope="project"),
        lambda: memory.mark_one_off(store, state["cid"], draft="draft"),
        lambda: memory.clear_one_off(store, state["cid"]),
        lambda: state.update(old=state["cid"], cid=change(0, 2)),
        lambda: memory.switch_off_rules(store, [item.source_hash], keep=state["cid"]),
        lambda: memory.add_reason(store, state["cid"], "decide later"),
        lambda: memory.delete_rule(store, state["old"]),
        lambda: memory.add_reason(store, state["old"], "new rule after the delete"),
    ]
    before = snapshot()
    for step in steps:
        step()
        after = snapshot()
        for table, rows in before.items():
            assert after[table][:len(rows)] == rows
        before = after
    assert len(before["corrections"]) == 2 and len(before["correction_events"]) == 8


# ---- T-19 U8: where a reason applies (two ticks: this folder, the preset) ----

def _preset_folder(store, folder):
    store.set_preset("landscape", "Prefer wide views.")
    store.use_preset(memory.folder_key(folder), "landscape")
    frames, _, _ = run(store, folder)
    return frames


@pytest.mark.parametrize("applies_to, rule_scope", [
    ("both", "project"), ("folder", "project"), ("preset", "preset")])
def test_applies_to_is_stored_and_plain_memory_keeps_its_rule_scope(
        store, folder, applies_to, rule_scope):
    """Lucas 2026-12-08: the dropdown becomes two ticks. Plain memory (T-8) is unchanged: both
    and folder only make a folder rule, as "This folder" did; preset only a preset rule."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky", scope=applies_to)
    state = memory.correction(store, cid)
    assert (state["scope"], state["applies_to"]) == (rule_scope, applies_to)
    assert state["events"][-1]["scope"] == applies_to  # stored with the reason event
    row = store.execute("SELECT scope, scope_key FROM rules WHERE id=?", (rule,))[0]
    key = "landscape" if rule_scope == "preset" else memory.folder_key(folder)
    assert (row["scope"], row["scope_key"]) == (rule_scope, key)
    assert [r["id"] for r in memory.context_for(store, folder, on=True).rules] == [rule]


def test_both_and_folder_only_send_what_this_folder_sent(store, tmp_path):
    """--memory on: a reason saved as both or folder only gives the same user text and cache
    key as one saved the T-8 way ("project")."""
    texts = {}
    for applies_to in ("project", "both", "folder"):
        data = tmp_path / applies_to
        s = Store(data / "appdata")
        f = make_folder(data, "shoot")
        frames = _preset_folder(s, f)
        correct(s, f, frames[0], 1, "wires in the sky", scope=applies_to)
        ctx = memory.context_for(s, f, on=True)
        texts[applies_to] = (ctx.text, ctx.key, ctx.info()["rules_read"][0]["scope"])
        s.close()
    assert texts["both"] == texts["folder"] == texts["project"]


def test_old_scope_values_read_as_both_and_preset_only(store, folder):
    """Rows saved before U8: 'project' (the dropdown's default) reads as both, 'preset' as
    preset only."""
    frames = _preset_folder(store, folder)
    ids = {}
    for scope, item in (("project", frames[0]), ("preset", frames[1])):
        cid, _ = correct(store, folder, item, 1)
        with store.transaction():  # what add_reason stored before U8
            rule = memory._set_rule(store, memory.correction(store, cid), "a reason", scope, [])
            memory._event(store, cid, "reason", "a reason", scope, rule)
        ids[scope] = cid
    old_project, old_preset = ids["project"], ids["preset"]
    assert memory.correction(store, old_project)["scope"] == "project"
    assert memory.correction(store, old_preset)["scope"] == "preset"
    assert memory.correction(store, old_project)["applies_to"] == "both"
    assert memory.correction(store, old_preset)["applies_to"] == "preset"
    assert memory.correction(store, old_preset)["events"][-1]["scope"] == "preset"


def test_applies_to_survives_not_this_time_and_back(store, folder):
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky", scope="folder")
    memory.mark_one_off(store, cid, draft="wires everywhere", scope="folder")
    assert memory.correction(store, cid)["applies_to"] == "folder"
    assert memory.clear_one_off(store, cid) == rule
    state = memory.correction(store, cid)
    assert (state["text"], state["scope"], state["applies_to"]) == (
        "wires everywhere", "project", "folder")


def test_unknown_applies_to_is_refused(store, folder):
    frames = _preset_folder(store, folder)
    with pytest.raises(ValueError):
        correct(store, folder, frames[0], 1, "x", scope="everywhere")


# ---- T-19 U9: a tick-only change edits where the saved reason applies (review X3) ----

def test_a_tick_only_change_adds_no_wording_and_versions_as_the_dropdown(store, folder):
    """Lucas 2026-12-08 ("don't send repeat but edit the one in already"): saving the same
    reason with another tick writes an 'applies_to' event (no text), not a second reason. The
    history stays append-only. Plain memory versions as the old dropdown: only a change of
    rule scope (to or from preset only) makes the rule one version higher."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    steps = [("folder", "project", 1), ("preset", "preset", 2), ("both", "project", 3)]
    for applies_to, rule_scope, version in steps:
        assert memory.add_reason(store, cid, "wires in the sky", scope=applies_to) == rule
        state = memory.correction(store, cid)
        assert (state["applies_to"], state["scope"], state["rule_version"]) == (
            applies_to, rule_scope, version)
        assert state["text"] == state["reason"] == "wires in the sky"
    kinds = [(e["kind"], e["text"], e["scope"]) for e in memory.correction(store, cid)["events"]]
    assert kinds == [("reason", "wires in the sky", "both"), ("applies_to", None, "folder"),
                     ("applies_to", None, "preset"), ("applies_to", None, "both")]
    assert [r["id"] for r in memory.context_for(store, folder, on=True).rules] == [rule]


def test_set_applies_to_needs_a_saved_active_reason(store, folder):
    """set_applies_to changes nothing without a saved reason, while "not this time" is on, or
    when the tick is already the saved one."""
    frames = _preset_folder(store, folder)
    bare, _ = correct(store, folder, frames[0], 1)
    assert memory.set_applies_to(store, bare, "folder") is None
    assert memory.correction(store, bare)["events"] == []
    cid, rule = correct(store, folder, frames[1], 1, "wires in the sky")
    assert memory.set_applies_to(store, cid, "both") == rule  # already so: nothing written
    assert len(memory.correction(store, cid)["events"]) == 1
    memory.mark_one_off(store, cid)
    assert memory.set_applies_to(store, cid, "folder") is None
    assert memory.correction(store, cid)["applies_to"] == "both"
    assert memory.clear_one_off(store, cid) == rule
    assert memory.set_applies_to(store, cid, "folder") == rule
    assert memory.correction(store, cid)["applies_to"] == "folder"
    with pytest.raises(ValueError):
        memory.set_applies_to(store, cid, "everywhere")


def test_a_tick_change_survives_not_this_time_and_back(store, folder):
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.set_applies_to(store, cid, "preset")
    memory.mark_one_off(store, cid)
    assert memory.clear_one_off(store, cid) == rule
    state = memory.correction(store, cid)
    assert (state["applies_to"], state["scope"], state["text"]) == (
        "preset", "preset", "wires in the sky")


def test_a_new_wording_after_a_tick_change_keeps_its_own_tick(store, folder):
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.set_applies_to(store, cid, "folder")
    assert memory.add_reason(store, cid, "wires everywhere", scope="both") == rule
    state = memory.correction(store, cid)
    assert (state["text"], state["applies_to"]) == ("wires everywhere", "both")
    assert state["events"][-1]["kind"] == "reason"


def test_cli_prints_where_a_reason_applies_in_words(store, folder, capsys):
    """Review X4: `corrections` names the tick in words for new rows and rows from before
    U8 (applies_to_value), not the raw stored value."""
    frames = _preset_folder(store, folder)
    a, _ = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.set_applies_to(store, a, "folder")
    correct(store, folder, frames[1], 1, "mist", scope="preset")
    old, _ = correct(store, folder, frames[2], 1)
    with store.transaction():  # what add_reason stored before U8
        rule = memory._set_rule(store, memory.correction(store, old), "old one", "project", [])
        memory._event(store, old, "reason", "old one", "project", rule)
    assert memory_cli(["--data", str(store.data_dir), "corrections"]) == 0
    out = capsys.readouterr().out
    assert "'wires in the sky' -> rule #" in out and "(folder + preset)" in out
    assert "applies to: this folder only" in out
    assert "(the preset only)" in out
    assert "'old one' -> rule #" in out
    assert "(both)" not in out and "(project)" not in out and "(folder)" not in out
    assert "(preset)" not in out


# ---- T-19 U10: the library rows of the tick control's state table (u10/README.md) ----

def _hk_wordings(store, folder):
    """Housekeeping's reading of the folder's first correction: (wordings, reason_now)."""
    from photocull.memory import housekeeping as hk
    corr = hk.build_input(store, "project", memory.folder_key(folder)).photos[0][
        "corrections"][0]
    return [w["text"] for w in corr["reason_wordings"]], corr["reason_now"]


def test_the_saved_reason_with_spaces_and_another_tick_is_kept_as_typed(store, folder):
    """Row 27 (U11, K1): plain memory keeps T-8's bytes: the text as typed is a reason event and
    the rule's text (main: add_reason with the dropdown's scope does the same). Only
    housekeeping reads the two wordings as one."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    assert memory.add_reason(store, cid, " wires in the sky  ", scope="folder") == rule
    state = memory.correction(store, cid)
    assert (state["text"], state["applies_to"], state["scope"], state["rule_version"]) == (
        " wires in the sky  ", "folder", "project", 2)
    assert [(e["kind"], e["text"]) for e in state["events"]] == [
        ("reason", "wires in the sky"), ("reason", " wires in the sky  ")]
    assert _hk_wordings(store, folder) == (["wires in the sky"], "wires in the sky")


def test_exactly_the_saved_reason_with_another_tick_is_a_tick_only_change(store, folder):
    """Row 27, exact text (U9 X3 kept): an 'applies_to' event, no second wording."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    assert memory.add_reason(store, cid, "wires in the sky", scope="folder") == rule
    assert [(e["kind"], e["text"]) for e in memory.events(store, cid)] == [
        ("reason", "wires in the sky"), ("applies_to", None)]


def test_the_saved_reason_again_with_the_same_tick_keeps_t8_behaviour(store, folder):
    """Row 28 (guard): a library re-save with the same tick still appends the reason as typed."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    assert memory.add_reason(store, cid, "wires in the sky", scope="both") == rule
    assert [e["kind"] for e in memory.correction(store, cid)["events"]] == ["reason", "reason"]


def test_a_draft_equal_to_the_saved_text_after_trimming_is_kept_as_typed(store, folder):
    """Row 29 (U11, K1; I-35): main keeps 'wires in the sky ' as the draft and makes it the
    rule's text when the one-off is undone; so does T-19. Housekeeping reads one wording."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.mark_one_off(store, cid, draft="wires in the sky ", scope="both")
    assert memory.correction(store, cid)["events"][-1]["text"] == "wires in the sky "
    assert memory.clear_one_off(store, cid) == rule
    state = memory.correction(store, cid)
    assert (state["text"], state["rule_version"]) == ("wires in the sky ", 2)
    assert _hk_wordings(store, folder) == (["wires in the sky"], "wires in the sky")


def test_a_draft_exactly_the_saved_text_is_not_kept(store, folder):
    """Row 29, exact text (T-8 as on main): no draft, the rule as it was."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.mark_one_off(store, cid, draft="wires in the sky", scope="both")
    assert memory.correction(store, cid)["events"][-1]["text"] is None
    assert memory.clear_one_off(store, cid) == rule
    assert memory.correction(store, cid)["rule_version"] == 1


def test_housekeeping_reads_wordings_equal_after_trimming_as_one(store, folder):
    """U11 (K1): consecutive wordings equal after trimming are one wording for housekeeping,
    shown trimmed; a real rewording back and forth stays."""
    frames = _preset_folder(store, folder)
    cid, _ = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.add_reason(store, cid, "wires in the sky ")
    memory.add_reason(store, cid, "wires in the sky")
    memory.add_reason(store, cid, "poles in the sky")
    memory.add_reason(store, cid, " wires in the sky")
    assert _hk_wordings(store, folder) == (
        ["wires in the sky", "poles in the sky", "wires in the sky"], "wires in the sky")


def test_not_this_time_keeps_a_waiting_tick_of_the_saved_reason(store, folder):
    """Row 30 (review Y2): no new draft but another tick: the tick is kept (an 'applies_to'
    event before the one-off) and used when the one-off is undone; one wording."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.mark_one_off(store, cid, draft="wires in the sky", scope="preset")
    assert [(e["kind"], e["text"], e["scope"]) for e in memory.events(store, cid)] == [
        ("reason", "wires in the sky", "both"), ("applies_to", None, "preset"),
        ("one_off", None, None)]
    assert memory.correction(store, cid)["applies_to"] == "preset"
    assert memory.clear_one_off(store, cid) == rule
    state = memory.correction(store, cid)
    assert (state["text"], state["applies_to"], state["scope"]) == (
        "wires in the sky", "preset", "preset")
    memory.mark_one_off(store, cid, scope=None)  # a history-line switch: no tick given
    assert memory.events(store, cid)[-1]["kind"] == "one_off"
    assert memory.correction(store, cid)["applies_to"] == "preset"


def test_not_this_time_after_a_delete_opens_the_change_again(store, folder):
    """Rows 32, 33 (U10 review F1, F2): a one-off after the rule was deleted is "not this
    time" for the change again; its draft becomes a new rule when it is undone."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "wires in the sky")
    memory.mark_one_off(store, cid)
    assert memory.delete_rule(store, cid)
    memory.mark_one_off(store, cid)
    state = memory.correction(store, cid)
    assert (state["state"], state["one_off"], state["text"]) == ("off", 1, None)
    assert memory.clear_one_off(store, cid) is None
    assert memory.correction(store, cid)["state"] == "deleted"  # nothing typed (review G1)
    from photocull.memory import housekeeping
    built = housekeeping.build_input(store, "project", memory.folder_key(folder))
    assert (built.correction_ids, built.excluded_ids) == ([], [cid])
    memory.mark_one_off(store, cid, draft="mist instead", scope="folder")
    new = memory.clear_one_off(store, cid)
    assert new is not None and new != rule
    state = memory.correction(store, cid)
    assert (state["state"], state["text"], state["applies_to"]) == (
        "active", "mist instead", "folder")


def _rule_row(store, rule_id):
    row = store.execute("SELECT text, scope, version, state FROM rules WHERE id=?", (rule_id,))[0]
    return tuple(row)


def test_a_second_draft_equal_to_the_rule_keeps_the_rules_own_scope(store, folder):
    """Final review 3, L1: a saved project rule; "not this time" with a different draft; then
    again with the rule's own text ticked preset only; undo. The rule keeps its own text, so
    it keeps its own scope and version, as on main (the draft's tick went with the draft)."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "Shadows are dark.")
    memory.mark_one_off(store, cid, draft="Wires cross the sky.", scope="both")
    memory.mark_one_off(store, cid, draft="Shadows are dark.", scope="preset")
    assert memory.clear_one_off(store, cid) == rule
    assert _rule_row(store, rule) == ("Shadows are dark.", "project", 1, "active")
    state = memory.correction(store, cid)
    assert (state["applies_to"], state["scope"]) == ("both", "project")
    sent = memory.context_for(store, folder, on=True, preset="")  # --no-preset
    assert [r["text"] for r in sent.rules] == ["Shadows are dark."]


def test_a_waiting_tick_while_already_off_is_not_kept(store, folder):
    """L1 (final review): the waiting tick of Z1 exists beside an active saved
    reason only. While the change is already off, a one-off call without a new draft but
    with another tick writes nothing extra, so undo gives main's rule (here the draft's)."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "Shadows are dark.")
    memory.mark_one_off(store, cid, draft="Wires cross the sky.", scope="preset")
    memory.mark_one_off(store, cid, draft=None, scope="folder")
    assert [e["kind"] for e in memory.events(store, cid)] == ["reason", "one_off", "one_off"]
    assert memory.clear_one_off(store, cid) == rule
    assert _rule_row(store, rule) == ("Wires cross the sky.", "preset", 2, "active")


def test_after_an_undone_draft_a_switch_off_and_on_keeps_the_drafts_scope(store, folder):
    """L1 (final review, with a history switch): a draft ticked preset only became the rule on
    undo; switching the change off and on again keeps that rule's scope, as on main, and
    housekeeping reads the draft's tick."""
    frames = _preset_folder(store, folder)
    cid, rule = correct(store, folder, frames[0], 1, "Shadows are dark.")
    memory.mark_one_off(store, cid, draft="Wires cross the sky.", scope="preset")
    memory.clear_one_off(store, cid)
    memory.mark_one_off(store, cid)  # a history line's switch: no draft, no tick
    memory.mark_one_off(store, cid, draft="Wires cross the sky.", scope="both")
    assert memory.clear_one_off(store, cid) == rule
    assert _rule_row(store, rule) == ("Wires cross the sky.", "preset", 2, "active")
    assert memory.correction(store, cid)["applies_to"] == "preset"
