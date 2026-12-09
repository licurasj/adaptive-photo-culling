import base64
import hashlib
import json

import pytest
from PIL import Image

from conftest import make_jpeg
from photocull.pipeline.assess import RateLimited, assess_frames, restore_images
from photocull.pipeline.backends import Ollama, Reply
from photocull.pipeline.prompt import SYSTEM_TEXT, stars_for, validate
from photocull.store.db import Store
from photocull.store.importer import import_folder


class FakeBackend(Ollama):
    """Ollama request format, scripted answers; records every body sent."""
    name = "fake"

    def __init__(self, answers):
        super().__init__("fake-model")
        self.answers = answers  # callable(body, n) -> (status, answer text)
        self.sent = []

    def send(self, body):
        self.sent.append(json.loads(json.dumps(body)))
        status, answer = self.answers(body, len(self.sent))
        return Reply(body, status, json.dumps({"message": {"content": answer}}), {}, answer,
                     {"eval_count": 1}, served_model=self.model)


def image_id_of(body):
    return body["messages"][1]["content"].rsplit("Image ID: ", 1)[1].strip()


def ok(score=70, **extra):
    def answer(body, n):
        fields = {"image_id": image_id_of(body), "score": score, "reason": "sharp subject",
                  "uncertain": False, "detail_request": None, "image_kind": "photograph",
                  "instruction_text": False}
        return 200, json.dumps(fields | extra)
    return answer


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "appdata")
    yield s
    s.close()


@pytest.fixture
def frames(store, tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    for i, color in enumerate([(200, 30, 30), (30, 200, 30), (30, 30, 200)]):
        make_jpeg(folder / f"P{i}.JPG", size=(1200, 800), color=color)
    return import_folder(store, folder).frames


def log_lines(summary):
    return [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("score,stars", [(0, 1), (19, 1), (20, 2), (39, 2), (40, 3), (59, 3),
                                         (60, 4), (79, 4), (80, 5), (100, 5)])
def test_star_bands(score, stars):
    assert stars_for(score) == stars


def test_valid_answers_stored_with_stars(store, frames):
    summary = assess_frames(store, frames, FakeBackend(ok(score=85)))
    assert (summary.done, summary.failed, summary.calls) == (3, 0, 3)
    row = store.latest_assessment([frames[0].source_hash])
    assert (row["status"], row["score"], row["stars"], row["reason"]) == ("ok", 85, 5, "sharp subject")


def test_one_retry_then_valid(store, frames):
    backend = FakeBackend(lambda b, n: (200, "not json") if n == 1 else ok()(b, n))
    summary = assess_frames(store, frames[:1], backend)
    assert summary.done == 1 and summary.calls == 2
    retry_msg = backend.sent[1]["messages"][-1]["content"]
    assert retry_msg.startswith("Your answer was invalid: not JSON")


def test_invalid_twice_is_failed_not_invented(store, frames):
    backend = FakeBackend(lambda b, n: (200, '{"score": 150}'))
    summary = assess_frames(store, frames[:1], backend)
    assert summary.failed == 1 and summary.calls == 2
    row = store.latest_assessment([frames[0].source_hash])
    assert row["status"] == "failed" and row["score"] is None and row["stars"] is None
    assert "score must be an integer" in row["error"]


def test_wrong_image_id_is_invalid():
    obj, errors = validate(json.dumps({"image_id": "img-x", "score": 50, "reason": "r",
                                       "uncertain": False, "detail_request": None,
                                       "image_kind": "photograph", "instruction_text": False}),
                            "img-y")
    assert obj is None and "image_id" in errors[0]


@pytest.mark.parametrize("detail,ok_", [
    (None, True),
    ({"region": [0, 350, 250, 650], "why": "pillar"}, True),  # 0-1000 integers
    ({"region": [0.0, 0.3, 0.25, 0.7], "why": "pillar"}, False),  # fractions
    ({"region": [0, 0, 0, 0], "why": ""}, False),  # empty box
    ({"region": [0, 0, 1200, 500], "why": "x"}, False),  # off the scale
])
def test_detail_request_null_or_0_to_1000_box(detail, ok_):
    answer = {"image_id": "img-a", "score": 50, "reason": "r", "uncertain": False,
              "detail_request": detail, "image_kind": "photograph", "instruction_text": False}
    assert (validate(json.dumps(answer), "img-a")[0] is not None) == ok_


def test_missing_detail_request_is_invalid():
    answer = {"image_id": "img-a", "score": 50, "reason": "r", "uncertain": False,
              "image_kind": "photograph", "instruction_text": False}
    obj, errors = validate(json.dumps(answer), "img-a")
    assert obj is None and "use null" in errors[0]


def test_one_detail_request_then_final(store, frames):
    region = {"region": [250, 250, 500, 500], "why": "check focus"}

    def answers(body, n):
        return ok(score=60 if n == 1 else 30, detail_request=region)(body, n)  # asks twice

    backend = FakeBackend(answers)
    summary = assess_frames(store, frames[:1], backend)
    assert summary.calls == 2  # never a third call
    detail_turn = backend.sent[1]["messages"][-1]
    assert "final answer" in detail_turn["content"]
    crop = Image.open(__import__("io").BytesIO(base64.b64decode(detail_turn["images"][0])))
    assert crop.size == (300, 200)  # a quarter of 1200x800 in each direction
    row = store.latest_assessment([frames[0].source_hash])
    assert row["score"] == 30 and "second detail request ignored" in row["error"]
    assert json.loads(row["detail_request"])["second_request_ignored"]


def test_resume_skips_finished_photos(store, frames):
    def interrupt_on_second_photo(body, n):
        if n == 2:
            raise KeyboardInterrupt
        return ok()(body, n)

    with pytest.raises(KeyboardInterrupt):
        assess_frames(store, frames, FakeBackend(interrupt_on_second_photo))
    backend = FakeBackend(ok())
    summary = assess_frames(store, frames, backend)
    assert summary.cached == 1 and summary.done == 2 and len(backend.sent) == 2
    rows = store.execute("SELECT source_hash, COUNT(*) AS n FROM assessments GROUP BY source_hash")
    assert len(rows) == 3 and all(r["n"] == 1 for r in rows)
    again = assess_frames(store, frames, FakeBackend(ok()))
    assert again.cached == 3 and again.calls == 0


def test_log_holds_full_text_and_rebuilds_the_call(store, frames):
    backend = FakeBackend(ok())
    summary = assess_frames(store, frames[:1], backend)
    lines = log_lines(summary)
    # a "memory" line before the calls says what memory added (nothing here: baseline)
    assert [line["kind"] for line in lines] == ["run", "memory", "call", "result"]
    assert lines[1]["on"] is False and lines[1]["rules_read"] == []
    call = lines[2]
    assert call["request"]["messages"][0]["content"] == SYSTEM_TEXT
    assert "Criteria:" in call["request"]["messages"][1]["content"]
    assert call["raw_response"] and call["answer_text"]
    # rebuild the request from the log and the preview file (found by its hash) alone
    preview = frames[0].preview_path.read_bytes()
    rebuilt = restore_images(call["request"], {hashlib.sha256(preview).hexdigest(): preview})
    assert rebuilt == backend.sent[0]


def test_log_has_no_image_bytes_or_key(store, frames):
    summary = assess_frames(store, frames[:1], FakeBackend(ok()))
    text = summary.log_path.read_text(encoding="utf-8")
    b64 = base64.b64encode(frames[0].preview_path.read_bytes()).decode()
    assert b64[:200] not in text and "api-key" not in text.lower()


def test_model_never_touches_user_rating(store, frames):
    before_file = frames[0].frame.jpeg.read_bytes()
    before = store.rating(frames[0].source_hash)["rating"]
    assess_frames(store, frames, FakeBackend(ok(score=95)))
    assert store.rating(frames[0].source_hash)["rating"] == before
    assert frames[0].frame.jpeg.read_bytes() == before_file


def test_rate_limit_stops_run_and_keeps_results(store, frames):
    backend = FakeBackend(lambda b, n: (429, None) if n == 2 else ok()(b, n))
    with pytest.raises(RateLimited):
        assess_frames(store, frames, backend)
    assert store.latest_assessment([frames[0].source_hash])["status"] == "ok"


def test_transient_error_waits_and_retries(store, frames):
    waits = []
    backend = FakeBackend(lambda b, n: (503, None) if n == 1 else ok()(b, n))
    summary = assess_frames(store, frames[:1], backend, sleep=waits.append)
    assert summary.done == 1 and waits == [10]


def test_missing_preview_recorded_as_failed(store, frames, tmp_path):
    frames[0].preview_path.unlink()
    summary = assess_frames(store, frames[:1], FakeBackend(ok()))
    assert summary.failed == 1 and summary.calls == 0
    assert "no preview" in store.latest_assessment([frames[0].source_hash])["error"]


@pytest.mark.parametrize("detail", [
    {"region": [0, 0, 1000, 1000], "why": "check focus"},  # whole frame: nothing closer
    {"region": [100, 100, 400, 400], "why": "N/A"},  # placeholder reason
    {"region": [100, 100, 400, 400], "why": ""},
])
def test_placeholder_detail_request_is_not_sent(store, frames, detail):
    backend = FakeBackend(ok(detail_request=detail))
    summary = assess_frames(store, frames[:1], backend)
    assert summary.calls == 1
    row = store.latest_assessment([frames[0].source_hash])
    assert row["status"] == "ok" and json.loads(row["detail_request"])["not_sent"]
