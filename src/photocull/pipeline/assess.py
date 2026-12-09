"""Assess imported frames with a model, one photo per call. UI-free.

Per photo: send the preview, validate the JSON answer, retry once with the validation
error, optionally send one closer crop the model asked for (final), map the score to stars
and store the result. Every call is one JSONL line in the run's call log holding the full
text sent (images replaced by size and SHA-256) and the raw response; a last line per photo
records the result shown to the user. Keys and image bytes are never written.

Resume: a photo with a successful assessment under the same cache key is skipped, so an
interrupted run continues without repeating finished photos. Failed photos are tried again.

Memory (T-8): the preset text and the rules that apply (or, in compiled mode, T-19, the active
compiled texts) are added to the user text when the run gives a memory source; a "memory" log
line per photo lists what was read. A photo the
user has already rated and that has an answer from the same backend, model and preview size is
kept as it is (only unreviewed photos are reassessed). Every kept or cached photo gets a
"skipped" log line naming the answer it keeps. Preview settings (the size sent) can be changed
per run and are logged.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from photocull.imaging.prepare import PREVIEW_SETTINGS, prepare_crop, settings_key
from photocull.memory.rules import MemoryContext
from photocull.pipeline.backends import TRANSPORT_ERRORS, Reply
from photocull.pipeline.prompt import (
    CRITERIA_TEXT,
    DETAIL_TEXT,
    PROMPT_SHA,
    SYSTEM_TEXT,
    region_fractions,
    retry_text,
    stars_for,
    user_text,
    validate,
)
from photocull.store.db import Store
from photocull.store.importer import ImportedFrame

PIPELINE_VERSION = 2  # part of the cache key: answers from older pipeline logic are not reused
TRANSIENT_STATUSES = (500, 502, 503, 504)
DETAIL_MAX_SIDE = 0.8  # a crop wider or taller than this gives under 1.25x more detail: not sent
_EMPTY_WHY = {"", "n/a", "na", "none", "-"}
TRANSIENT_WAITS_S = (10, 30)


class RateLimited(RuntimeError):
    """The service answered 429: the run stops; finished photos are kept."""


@dataclass
class RunSummary:
    run_id: str
    log_path: Path
    done: int = 0
    cached: int = 0
    failed: int = 0
    refused: int = 0  # answered "not a photograph": counted in done, no stars
    kept_rated: int = 0  # already rated by the user and answered: not reassessed
    calls: int = 0
    results: list[dict] = field(default_factory=list)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def image_id_for(source_hash: str) -> str:
    """Opaque ID sent to the model: no file name or path."""
    return "img-" + source_hash[:10]


def cache_key(source_hash: str, backend, settings: dict = PREVIEW_SETTINGS,
              memory_key: str = "") -> str:
    parts = [source_hash, settings_key(settings), PROMPT_SHA, backend.name, backend.model,
             f"pipeline{PIPELINE_VERSION}"]
    if memory_key:  # nothing added without memory, so baseline keys stay as they were
        parts.append(f"memory{memory_key}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def detail_skip_reason(detail: dict) -> str | None:
    """Why a valid detail request is not worth a call (I-9), or None to send the crop."""
    left, top, right, bottom = region_fractions(detail["region"])
    if max(right - left, bottom - top) > DETAIL_MAX_SIDE:
        return "region too large to show more detail"
    if detail["why"].strip().lower() in _EMPTY_WHY:
        return "no reason given"
    return None


def redact_images(body):
    """Copy of a request body with every base64 image replaced by its size and hash."""
    def info(b64: str) -> dict:
        raw = base64.b64decode(b64)
        return {"omitted_image_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    def walk(x):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                if k == "data" and isinstance(v, str) and len(v) > 1000:
                    out[k] = info(v)
                elif k == "images" and isinstance(v, list):
                    out[k] = [info(i) for i in v]
                else:
                    out[k] = walk(v)
            return out
        if isinstance(x, list):
            return [walk(i) for i in x]
        return x
    return walk(body)


def restore_images(body, images_by_sha: dict[str, bytes]):
    """Inverse of redact_images, given the image bytes by SHA-256 (rebuild a call from the log)."""
    def walk(x):
        if isinstance(x, dict):
            if set(x) == {"omitted_image_bytes", "sha256"}:
                return base64.b64encode(images_by_sha[x["sha256"]]).decode()
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(i) for i in x]
        return x
    return walk(body)


class _Run:
    def __init__(self, store: Store, backend, run_id: str, sleep, settings: dict):
        self.store, self.backend, self.run_id, self.sleep = store, backend, run_id, sleep
        self.settings = settings
        store.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = store.log_dir / f"{run_id}.jsonl"
        self.calls = 0

    def log(self, record: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def call(self, history, image_id: str, step: str, preview: dict) -> tuple[Reply, dict | None,
                                                                               list[str], list]:
        """One logical answer: transient retries, then one validation retry."""
        validation_retry = transient_retry = 0
        while True:
            body = self.backend.build(history)
            t0 = time.perf_counter()
            try:
                reply = self.backend.send(body)
                transport_error = None
            except TRANSPORT_ERRORS as exc:
                reply = Reply(body, None, "", {}, None)
                transport_error = f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - t0
            self.calls += 1
            if reply.status == 200:
                parsed, errors = validate(reply.answer, image_id)
            else:
                parsed = None
                errors = [f"HTTP {reply.status}" if reply.status else "transport error"]
            self.log({
                "kind": "call", "run_id": self.run_id, "time": _now(), "image_id": image_id,
                "step": step, "backend": self.backend.name, "model": self.backend.model,
                "served_model": reply.served_model,
                "model_mismatch": bool(reply.served_model and reply.served_model != self.backend.model),
                "settings": self.backend.settings, "prompt_sha": PROMPT_SHA, "preview": preview,
                "validation_retry": validation_retry, "transient_retry": transient_retry,
                "request": redact_images(body), "http_status": reply.status,
                "raw_response": reply.text, "answer_text": reply.answer,
                "valid": parsed is not None, "errors": errors, "transport_error": transport_error,
                "latency_s": round(latency, 3), "usage": reply.usage,
            })
            if reply.status == 429:
                raise RateLimited(f"rate limited at {image_id}; see {self.log_path.name}")
            if parsed is not None:
                return reply, parsed, errors, history
            if reply.status in TRANSIENT_STATUSES or reply.status is None:
                if transient_retry < len(TRANSIENT_WAITS_S):
                    self.sleep(TRANSIENT_WAITS_S[transient_retry])
                    transient_retry += 1
                    continue
                return reply, None, errors, history
            if reply.status != 200 or validation_retry >= 1:
                return reply, None, errors, history
            validation_retry += 1
            history = self.backend.add_turn(history, reply.answer, retry_text(errors))

    def log_memory(self, item: ImportedFrame, memory: MemoryContext) -> dict:
        memory_info = memory.info()
        self.log({"kind": "memory", "run_id": self.run_id, "time": _now(),
                  "image_id": image_id_for(item.source_hash), "file": item.frame.stem,
                  **memory_info})
        return memory_info

    def log_skipped(self, item: ImportedFrame, why: str, assessment_id: int) -> None:
        self.log({"kind": "skipped", "run_id": self.run_id, "time": _now(),
                  "image_id": image_id_for(item.source_hash), "file": item.frame.stem,
                  "why": why, "assessment_id": assessment_id})

    def assess(self, item: ImportedFrame, preview_row, memory: MemoryContext) -> dict:
        image_id = image_id_for(item.source_hash)
        memory_info = self.log_memory(item, memory)
        preview_bytes = Path(preview_row["path"]).read_bytes()
        preview = {"source": preview_row["source"], "settings": json.loads(preview_row["settings"]),
                   "size": [preview_row["width"], preview_row["height"]],
                   "bytes": len(preview_bytes), "sha256": preview_row["sha256"]}
        calls_before = self.calls
        history = self.backend.first_turn(base64.b64encode(preview_bytes).decode(),
                                          user_text(image_id, memory.text))
        reply, answer, errors, history = self.call(history, image_id, "first", preview)
        detail, note = None, None
        if answer and answer.get("detail_request"):
            detail = dict(answer["detail_request"])
            skip = detail_skip_reason(detail)
            if skip:
                detail["not_sent"] = skip
        if detail and not detail.get("not_sent"):
            crop = prepare_crop(item.frame, region_fractions(detail["region"]), self.settings)
            detail["crop"] = {"size": [crop.width, crop.height], "bytes": len(crop.jpeg),
                              "sha256": hashlib.sha256(crop.jpeg).hexdigest()}
            history = self.backend.add_turn(history, reply.answer, DETAIL_TEXT,
                                            base64.b64encode(crop.jpeg).decode())
            reply2, answer2, errors2, _ = self.call(history, image_id, "detail", preview)
            if answer2 is None:
                note = "detail call failed (" + "; ".join(errors2) + "); first answer kept"
            else:
                if answer2.get("detail_request"):
                    detail["second_request_ignored"] = answer2["detail_request"]
                    note = "second detail request ignored; check by hand"
                answer, reply = answer2, reply2
        result = {
            "source_hash": item.source_hash,
            "cache_key": cache_key(item.source_hash, self.backend, self.settings, memory.key),
            "run_id": self.run_id, "backend": self.backend.name, "model": self.backend.model,
            "served_model": reply.served_model, "prompt_sha": PROMPT_SHA,
            "preview_key": settings_key(self.settings), "preview_source": preview_row["source"],
            "calls": self.calls - calls_before, "log_path": str(self.log_path),
            # what was actually sent, so a later correction does not depend on current state
            "memory": json.dumps({k: memory_info[k] for k in ("on", "preset", "preset_text", "key")}
                                 | {"rule_ids": [r["id"] for r in memory.rules],
                                    "preview_sha": preview_row["sha256"]}
                                 | memory.compiled_info()),
        }
        if answer is None:
            result |= {"status": "failed", "error": "; ".join(errors)}
        else:
            # Not a photograph: refused, so no stars anywhere; score and reason kept for the record.
            refused = answer["image_kind"] == "not_photograph"
            result |= {"status": "refused" if refused else "ok", "score": answer["score"],
                       "stars": None if refused else stars_for(answer["score"]),
                       "reason": answer["reason"], "uncertain": int(answer["uncertain"]),
                       "image_kind": answer["image_kind"],
                       "instruction_text": int(answer["instruction_text"]),
                       "detail_request": json.dumps(detail) if detail else None, "error": note}
        self.store.record_assessment(**result)
        self.log({"kind": "result", "time": _now(), "image_id": image_id,
                  "file": item.frame.stem, **result})
        return result


def assess_frames(store: Store, frames: list[ImportedFrame], backend, *, run_id: str | None = None,
                  on_result=None, sleep=time.sleep, memory=None,
                  settings: dict = PREVIEW_SETTINGS) -> RunSummary:
    """Assess each frame that has no successful answer under the current cache key.

    memory: None (baseline: nothing added) or a callable returning the MemoryContext for the
    next photo; it is asked again per photo, so rules saved during a run apply to later photos.
    settings: the model preview settings (the frames must be imported with the same)."""
    run_id = run_id or (f"{backend.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                        f"{uuid.uuid4().hex[:6]}")
    run = _Run(store, backend, run_id, sleep, settings)
    summary = RunSummary(run_id, run.log_path)
    first = memory() if memory else MemoryContext()
    run.log({"kind": "run", "run_id": run_id, "time": _now(), "backend": backend.name,
             "model": backend.model, "settings": backend.settings, "prompt_sha": PROMPT_SHA,
             "system_text": SYSTEM_TEXT, "criteria_text": CRITERIA_TEXT, "frames": len(frames),
             "preview_settings": settings, "memory_on": first.on, "preset": first.preset_name,
             "preset_text": first.preset_text}
            # compiled mode only, so off/on run headers stay exactly as before T-19
            | ({"memory_mode": first.mode_name,
                "compiled_versions": first.compiled_info()["compiled_versions"]}
               if first.mode == "compiled" else {}))
    preview_key = settings_key(settings)
    for item in frames:
        kept = (store.ok_assessment(item.source_hash, backend.name, backend.model, preview_key,
                                    PROMPT_SHA)
                if item.rating != 0 else None)
        if kept is not None:
            summary.kept_rated += 1  # reviewed: its answer and rating are left alone
            run.log_skipped(item, "kept_rated", kept["id"])
            continue
        context = memory() if memory else MemoryContext()
        key = cache_key(item.source_hash, backend, settings, context.key)
        cached = store.assessment_for_cache_key(key)
        if cached is not None:
            summary.cached += 1
            run.log_skipped(item, "cached", cached["id"])
            continue
        row = store.preview(item.source_hash, preview_key)
        if row is None or not Path(row["path"]).exists():
            run.log_memory(item, context)
            result = {"source_hash": item.source_hash, "cache_key": key, "run_id": run_id,
                      "backend": backend.name, "model": backend.model, "prompt_sha": PROMPT_SHA,
                      "preview_key": preview_key, "preview_source": "none",
                      "status": "failed", "calls": 0, "log_path": str(run.log_path),
                      "error": f"no preview: {item.error or 'not prepared'}"}
            store.record_assessment(**result)
            run.log({"kind": "result", "time": _now(), "file": item.frame.stem, **result})
        else:
            result = run.assess(item, row, context)
        summary.results.append(result)
        if result["status"] in ("ok", "refused"):
            summary.done += 1
            summary.refused += result["status"] == "refused"
        else:
            summary.failed += 1
        if on_result:
            on_result(item, result)
    summary.calls = run.calls
    return summary
