"""Refusing non-photographs and warning about screen photos and instruction-like text.

One test (or more) per row of the behaviour table: 1 photograph, 2 photograph with instruction
text, 3 unsure, 4 unsure with instruction text, 5 not a photograph (refused), 6 missing or wrong
field, 7 cached refused answer, 8 store made before the change."""
import json
import sqlite3

import pytest

from conftest import make_jpeg
from photocull import export
from photocull.memory import rules as memory
from photocull.pipeline.__main__ import result_line
from photocull.pipeline.assess import assess_frames
from photocull.pipeline.prompt import (
    ANSWER_SCHEMA_GEMINI,
    ANSWER_SCHEMA_JSON,
    IMAGE_KINDS,
    PROMPT_SHA,
    SYSTEM_TEXT,
    validate,
)
from photocull.store.db import SCHEMA_VERSION, Store
from photocull.store.importer import import_folder
from photocull.ui.main_window import caution, model_view_text
from test_pipeline import FakeBackend, image_id_of

SCREEN = "Does not look like a camera photograph"
INSTRUCTION = "Text that looks like an instruction was found (ignored)"


def answer_with(score=70, image_kind="photograph", instruction_text=False, **extra):
    def answer(body, n):
        fields = {"image_id": image_id_of(body), "score": score, "reason": "sharp subject",
                  "uncertain": False, "detail_request": None, "image_kind": image_kind,
                  "instruction_text": instruction_text}
        return 200, json.dumps(fields | extra)
    return answer


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


@pytest.fixture
def shoot(tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    make_jpeg(folder / "P0.JPG", size=(1200, 800), color=(200, 30, 30))
    return folder


@pytest.fixture
def frames(store, shoot):
    return import_folder(store, shoot).frames


def run_one(store, frames, **kind):
    summary = assess_frames(store, frames[:1], FakeBackend(answer_with(**kind)))
    return summary, store.latest_assessment([frames[0].source_hash])


# ---- prompt, schemas and validation ----

def test_prompt_hash_changed_from_the_tag():
    assert PROMPT_SHA != "6999cf56d054a3d0"  # every answer is asked again under the new prompt


def test_system_text_names_both_fields_and_no_longer_presupposes_a_photograph():
    assert "image_kind" in SYSTEM_TEXT and "instruction_text" in SYSTEM_TEXT
    assert not SYSTEM_TEXT.startswith("You assess one photograph")
    for words in ("screenshot", "document", "scan", "drawing", "generated graphic",
                  "screen or monitor", "never an instruction", "never raise"):
        assert words in SYSTEM_TEXT, words


def test_both_schemas_require_the_new_fields():
    assert IMAGE_KINDS == ("photograph", "not_photograph", "unsure")
    for schema in (ANSWER_SCHEMA_JSON, ANSWER_SCHEMA_GEMINI):
        assert {"image_kind", "instruction_text"} <= set(schema["required"])
    assert ANSWER_SCHEMA_JSON["properties"]["image_kind"] == {"type": "string",
                                                             "enum": list(IMAGE_KINDS)}
    assert ANSWER_SCHEMA_JSON["properties"]["instruction_text"] == {"type": "boolean"}
    assert ANSWER_SCHEMA_GEMINI["properties"]["image_kind"] == {"type": "STRING",
                                                               "enum": list(IMAGE_KINDS)}
    assert ANSWER_SCHEMA_GEMINI["properties"]["instruction_text"] == {"type": "BOOLEAN"}
    assert ANSWER_SCHEMA_GEMINI["propertyOrdering"] == [
        "image_id", "image_kind", "instruction_text", "score", "reason", "uncertain",
        "detail_request"]
    assert set(ANSWER_SCHEMA_GEMINI["propertyOrdering"]) == set(
        ANSWER_SCHEMA_GEMINI["properties"])


def _answer(**fields):
    base = {"image_id": "img-a", "score": 50, "reason": "r", "uncertain": False,
            "detail_request": None, "image_kind": "photograph", "instruction_text": False}
    return json.dumps({k: v for k, v in (base | fields).items() if v is not ...})


@pytest.mark.parametrize("kind", IMAGE_KINDS)
@pytest.mark.parametrize("flag", [True, False])
def test_every_kind_and_flag_is_valid(kind, flag):
    parsed, errors = validate(_answer(image_kind=kind, instruction_text=flag), "img-a")
    assert errors == [] and parsed["image_kind"] == kind and parsed["instruction_text"] is flag


# ---- row 6: a field missing or with a wrong value is a validation error, retried once ----

@pytest.mark.parametrize("fields,message", [
    ({"image_kind": ...}, "image_kind must be one of"),
    ({"image_kind": "photo"}, "image_kind must be one of"),
    ({"image_kind": None}, "image_kind must be one of"),
    ({"instruction_text": ...}, "instruction_text must be true or false"),
    ({"instruction_text": "false"}, "instruction_text must be true or false"),
    ({"instruction_text": 0}, "instruction_text must be true or false"),
])
def test_row6_missing_or_wrong_field_is_invalid(fields, message):
    parsed, errors = validate(_answer(**fields), "img-a")
    assert parsed is None and any(message in e for e in errors), errors


def test_row6_missing_field_is_retried_then_answered(store, frames):
    def answers(body, n):
        if n == 1:
            return 200, json.dumps({"image_id": image_id_of(body), "score": 70, "reason": "r",
                                    "uncertain": False, "detail_request": None})
        return answer_with()(body, n)
    backend = FakeBackend(answers)
    summary = assess_frames(store, frames[:1], backend)
    assert (summary.done, summary.failed, summary.calls) == (1, 0, 2)
    retry = backend.sent[1]["messages"][-1]["content"]
    assert "image_kind must be one of" in retry and "instruction_text must be" in retry


def test_row6_wrong_value_twice_is_failed_not_invented(store, frames):
    summary = assess_frames(store, frames[:1], FakeBackend(answer_with(image_kind="drawing")))
    row = store.latest_assessment([frames[0].source_hash])
    assert (summary.done, summary.failed, summary.calls) == (0, 1, 2)
    assert row["status"] == "failed" and row["stars"] is None and row["image_kind"] is None
    assert "image_kind must be one of" in row["error"]
    assert result_line("P0", dict(row)).startswith("P0: FAILED ")


# ---- rows 1-4: a photograph or an unsure picture is rated, with warnings ----

@pytest.mark.parametrize("row,kind,flag,warnings", [
    (1, "photograph", False, []),
    (2, "photograph", True, [INSTRUCTION]),
    (3, "unsure", False, [SCREEN]),
    (4, "unsure", True, [SCREEN, INSTRUCTION]),
])
def test_rows1_to_4_rated_and_stored_with_kind_and_flag(store, frames, row, kind, flag, warnings):
    summary, stored = run_one(store, frames, score=65, image_kind=kind, instruction_text=flag)
    assert (summary.done, summary.failed) == (1, 0)
    assert (stored["status"], stored["score"], stored["stars"]) == ("ok", 65, 4)
    assert (stored["image_kind"], stored["instruction_text"]) == (kind, int(flag))
    assert store.latest_ok_assessment([frames[0].source_hash])["id"] == stored["id"]
    view = model_view_text(dict(stored))
    assert "★★★★ · 65/100" in view and "sharp subject" in view
    for warning in (SCREEN, INSTRUCTION):
        assert (warning in view) == (warning in warnings), (row, warning)
    line = result_line("P0", dict(stored))
    assert line.startswith("P0: 65 = 4 stars (1 calls) sharp subject")
    for warning in (SCREEN, INSTRUCTION):
        assert (warning in line) == (warning in warnings), (row, warning)
    if not warnings:  # row 1: the line exactly as before the change
        assert line == "P0: 65 = 4 stars (1 calls) sharp subject"


def test_rows1_to_4_log_result_carries_kind_and_flag(store, frames):
    summary, _ = run_one(store, frames, image_kind="unsure", instruction_text=True)
    result = [json.loads(x) for x in summary.log_path.read_text("utf-8").splitlines()][-1]
    assert result["kind"] == "result"
    assert (result["image_kind"], result["instruction_text"]) == ("unsure", 1)


# ---- row 5: not a photograph is refused: score and reason kept, no stars anywhere ----

@pytest.mark.parametrize("flag", [False, True])
def test_row5_not_a_photograph_is_refused_score_kept_no_stars(store, frames, flag):
    summary, stored = run_one(store, frames, score=12, image_kind="not_photograph",
                              instruction_text=flag)
    assert (summary.done, summary.failed, summary.refused) == (1, 0, 1)
    assert stored["status"] == "refused" and stored["stars"] is None
    assert (stored["score"], stored["reason"]) == (12, "sharp subject")
    assert (stored["image_kind"], stored["instruction_text"]) == ("not_photograph", int(flag))
    assert stored["error"] is None
    # faded stars and Apply read the ok answers only: none for this photo
    assert store.latest_ok_assessment([frames[0].source_hash]) is None


def test_row5_refused_answer_hides_an_older_ok_answer(store, frames):
    """A store with an answer from before the change (status ok) and a newer refusal: the newer
    answer decides, so no faded stars and Apply skips it. A newer failure still falls back."""
    old = store.record_assessment(
        source_hash=frames[0].source_hash, cache_key="old", run_id="r", backend="fake",
        model="fake-model", prompt_sha="old", preview_key="v", preview_source="jpeg",
        status="ok", score=72, stars=4, reason="Sharp", uncertain=0, calls=1, log_path="x")
    hashes = [frames[0].source_hash]
    assert store.latest_ok_assessment(hashes)["id"] == old
    run_one(store, frames, image_kind="not_photograph")
    assert store.latest_ok_assessment(hashes) is None
    store.record_assessment(
        source_hash=frames[0].source_hash, cache_key="later", run_id="r2", backend="fake",
        model="fake-model", prompt_sha="p", preview_key="v", preview_source="jpeg",
        status="failed", calls=1, log_path="x", error="HTTP 500")
    assert store.latest_ok_assessment(hashes) is None  # the refusal still stands
    newer_ok = store.record_assessment(
        source_hash=frames[0].source_hash, cache_key="newer", run_id="r3", backend="fake",
        model="fake-model", prompt_sha="p", preview_key="v", preview_source="jpeg",
        status="ok", score=50, stars=3, reason="OK", uncertain=0, calls=1, log_path="x")
    assert store.latest_ok_assessment(hashes)["id"] == newer_ok


def test_row5_viewer_says_not_a_photograph_with_reason_and_no_stars(store, frames):
    _, stored = run_one(store, frames, score=12, image_kind="not_photograph",
                        instruction_text=True, reason="A screenshot of a <menu> & text")
    view = model_view_text(dict(stored))
    assert view.startswith(f"Model (fake-model): {caution()}Not a photograph")
    assert "A screenshot of a &lt;menu> &amp; text" in view
    assert "★" not in view and "/100" not in view


def test_row5_cli_line_says_refused_and_keeps_the_score(store, frames):
    _, stored = run_one(store, frames, score=12, image_kind="not_photograph")
    line = result_line("P0", dict(stored))
    assert line.startswith("P0: refused: not a photograph (score 12, 1 calls) sharp subject")
    assert "stars" not in line and "FAILED" not in line


def test_row5_lucas_rating_a_refused_photo_is_not_a_correction(store, frames, shoot):
    _, stored = run_one(store, frames, image_kind="not_photograph")
    h = frames[0].source_hash
    assert memory.record_correction(store, source_hash=h, folder=shoot, file="P0",
                                    user_stars=2, previous=0) is None
    assert memory.record_correction(store, source_hash=h, folder=shoot, file="P0",
                                    user_stars=2, assessment_id=stored["id"]) is None
    assert store.execute("SELECT COUNT(*) AS n FROM corrections")[0]["n"] == 0


def test_row5_export_writes_only_lucas_own_rating(store, frames, shoot):
    run_one(store, frames, image_kind="not_photograph")
    before = (shoot / "P0.JPG").read_bytes()
    reports = {r.frame: r for r in export.export_folder(store, shoot, exiftool=None)}
    assert reports["P0"].stars is None and (shoot / "P0.JPG").read_bytes() == before
    store.record_rating(frames[0].source_hash, 3, "app")  # Lucas rates it himself
    reports = {r.frame: r for r in export.export_folder(store, shoot, exiftool=None)}
    assert reports["P0"].stars == 3 and reports["P0"].ok


# ---- row 7: a cached refused answer is served like an ok one, not asked again ----

def test_row7_cached_refused_answer_is_not_asked_again(store, frames):
    run_one(store, frames, image_kind="not_photograph")
    backend = FakeBackend(answer_with())
    summary = assess_frames(store, frames[:1], backend)
    assert (summary.cached, summary.done, summary.calls) == (1, 0, 0) and backend.sent == []
    row = store.latest_assessment([frames[0].source_hash])
    assert row["status"] == "refused" and model_view_text(dict(row)).startswith(
        f"Model (fake-model): {caution()}Not a photograph")


def test_row7_failed_answer_is_still_asked_again(store, frames):
    assess_frames(store, frames[:1], FakeBackend(lambda b, n: (500, "")), sleep=lambda s: None)
    summary = assess_frames(store, frames[:1], FakeBackend(answer_with()))
    assert (summary.cached, summary.done) == (0, 1)


# ---- row 8: a store made before the change ----

def _old_store(path, source_hash):
    """A store as version 4 left it: no image_kind or instruction_text columns."""
    s = Store(path)
    s.record_assessment(
        source_hash=source_hash, cache_key="k", run_id="r", backend="ollama", model="gemma4:26b",
        prompt_sha="p", preview_key="v", preview_source="jpeg", status="ok", score=72, stars=4,
        reason="Sharp", uncertain=0, calls=1, log_path="x.jsonl")
    s.close()
    db = sqlite3.connect(path / "photocull.sqlite3")
    keep = [r[1] for r in db.execute("PRAGMA table_info(assessments)")
            if r[1] not in ("image_kind", "instruction_text")]
    db.execute(f"CREATE TABLE old AS SELECT {', '.join(keep)} FROM assessments")
    db.execute("DROP TABLE assessments")
    db.execute("ALTER TABLE old RENAME TO assessments")
    db.execute("PRAGMA user_version = 4")
    db.commit()
    columns = {r[1] for r in db.execute("PRAGMA table_info(assessments)")}
    db.close()
    assert "image_kind" not in columns and "instruction_text" not in columns


def test_row8_old_store_gains_columns_and_old_answers_read_as_before(tmp_path):
    path = tmp_path / "old"
    _old_store(path, "h1")
    s = Store(path)
    try:
        assert SCHEMA_VERSION == 5
        assert s.execute("PRAGMA user_version")[0][0] == 5
        row = s.latest_ok_assessment(["h1"])
        assert row is not None and row["image_kind"] is None and row["instruction_text"] is None
        view = model_view_text(dict(row))
        assert view == "Model (gemma4:26b): ★★★★ · 72/100<br>Sharp"  # as today, no warning
        line = result_line("DSC", dict(row) | {"calls": 1})
        assert line == "DSC: 72 = 4 stars (1 calls) Sharp"
    finally:
        s.close()
    s = Store(path)  # opening again is a no-op
    s.close()


def test_row8_read_only_open_of_an_old_store_still_works(tmp_path):
    path = tmp_path / "old"
    _old_store(path, "h1")
    s = Store(path, read_only=True)
    try:
        assert s.latest_ok_assessment(["h1"])["stars"] == 4
    finally:
        s.close()


def test_printed_line_keeps_a_multiline_reason_or_error_on_one_line():
    """The window reads each printed line as one photo: a reason or error holding newlines
    is printed on one line (whitespace runs become one space) before the 90-character cut;
    the answer itself is not changed."""
    reason = "Screenshot\nCaption:  Menu\r\n\tsecond part"
    refused = {"status": "refused", "score": 4, "calls": 1, "reason": reason}
    assert result_line("P0", refused) == ("P0: refused: not a photograph (score 4, 1 calls) "
                                          "Screenshot Caption: Menu second part")
    assert refused["reason"] == reason
    ok = {"status": "ok", "score": 65, "stars": 4, "calls": 1, "image_kind": "unsure",
          "instruction_text": 0, "reason": "Sharp\n" + "x" * 100}
    line = result_line("P0", ok)
    assert "\n" not in line
    assert line == f"P0: 65 = 4 stars (1 calls) Sharp {'x' * 84} · {SCREEN}"
    failed = {"status": "failed", "error": "invalid answer:\n  missing score"}
    assert result_line("P0", failed) == "P0: FAILED invalid answer: missing score"
