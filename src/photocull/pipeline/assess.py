"""Assess imported frames with a model, one photo per call. UI-free.

Per photo: send the preview, validate the JSON answer, retry once with the validation
error, optionally send one closer crop the model asked for (final), map the score to stars
and store the result. Required zoom (require_detail, effective value on): the first look must
name one area (one validation retry if it does not); that area, shrunk to the size limit when
larger, always goes through the same detail pass, and the answer after it is final; the
first-look answer is logged beside it. An area whose crop would be shorter than
ZOOM_MIN_LONG_SIDE pixels is widened to that size first. "auto" turns it on for backends whose zoom_default is
true (Gemini) and off for the others (Ollama). Off, every call is exactly as without it.
On a backend whose zoom_may_only_lower is true (Ollama), the closer look may lower the score
but not raise it: its answer is final only when its score is lower than the first look's by
ZOOM_LOWER_ONLY_POINTS or more, otherwise the first-look answer stays final. Nothing sent
changes; both answers are logged and the zoom record says which was kept.
Every call is one JSONL line in the run's call log holding the full text sent (images
replaced by size and SHA-256) and the raw response; a last line per photo records the result
shown to the user. Keys and image bytes are never written.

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
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from photocull.imaging.prepare import (
    PREVIEW_SETTINGS,
    prepare_crop,
    settings_key,
    source_size,
)
from photocull.memory.rules import MemoryContext
from photocull.pipeline.backends import TRANSPORT_ERRORS, Reply
from photocull.pipeline.prompt import (
    CRITERIA_TEXT,
    DETAIL_TEXT,
    REGION_SCALE,
    SYSTEM_TEXT,
    SYSTEM_TEXT_ZOOM,
    ZOOM_MISSING_ERROR,
    prompt_sha_for,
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
REQUIRE_DETAIL_CHOICES = ("auto", "on", "off")
# Required zoom only: an asked area whose crop from the full-size photo would be shorter than
# this on its long side is widened to it (same centre and shape), so the model does not judge
# a few hundred pixels blown up. Part of the zoom-on cache key.
ZOOM_MIN_LONG_SIDE = 1024
# Required zoom on a backend with zoom_may_only_lower (Ollama) only: the answer after the closer
# look replaces the first look only when its score is lower by this many points or more.
# Part of that backend's zoom-on cache key.
ZOOM_LOWER_ONLY_POINTS = 20
# Reading the full-size source for a crop failed (file moved, removed or unreadable since the
# first look): that photo takes the "detail call failed" path and the run goes on.
CROP_ERRORS = (OSError, ValueError)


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
    zoom_on: bool = False  # the required zoom's effective value in this run
    zoom_done: int = 0  # required zoom: final answer given after the crop
    zoom_missing: int = 0  # no area named even after the retry: that answer kept
    zoom_failed: int = 0  # the detail call gave no valid answer: first-look answer kept
    zoom_shrunk: int = 0  # asked area larger than the limit: shrunk around its centre
    zoom_widened: int = 0  # asked area's crop under ZOOM_MIN_LONG_SIDE: widened to it
    zoom_lower_only: bool = False  # the closer look may only lower the score (Ollama, zoom on)
    zoom_kept_first: int = 0  # zoom done, but not lower by ZOOM_LOWER_ONLY_POINTS: first kept


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def image_id_for(source_hash: str) -> str:
    """Opaque ID sent to the model: no file name or path."""
    return "img-" + source_hash[:10]


def zoom_effective(choice: str, backend) -> bool:
    """The required zoom's effective value: "on" / "off" force it, "auto" follows the backend
    (zoom_default: on for Gemini, off for Ollama and any backend without the attribute)."""
    if choice not in REQUIRE_DETAIL_CHOICES:
        raise ValueError(f"require_detail must be one of {', '.join(REQUIRE_DETAIL_CHOICES)}, "
                         f"got {choice!r}")
    if choice == "auto":
        return bool(getattr(backend, "zoom_default", False))
    return choice == "on"


def lower_only(backend, zoom: bool) -> bool:
    """Whether the closer look may only lower the score: zoom on, on a backend whose
    zoom_may_only_lower is true (Ollama; false for Gemini and any backend without it)."""
    return zoom and bool(getattr(backend, "zoom_may_only_lower", False))


def cache_key(source_hash: str, backend, settings: dict = PREVIEW_SETTINGS,
              memory_key: str = "", zoom: bool = False) -> str:
    parts = [source_hash, settings_key(settings), prompt_sha_for(zoom), backend.name,
             backend.model, f"pipeline{PIPELINE_VERSION}"]
    if memory_key:  # nothing added without memory, so baseline keys stay as they were
        parts.append(f"memory{memory_key}")
    if zoom:  # likewise: keys with the zoom off are unchanged
        parts.append(f"require_detail-min{ZOOM_MIN_LONG_SIDE}")
    if lower_only(backend, zoom):  # Ollama zoom-on only: Gemini and zoom-off keys unchanged
        parts.append(f"lower_only{ZOOM_LOWER_ONLY_POINTS}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def _memory_key(row) -> str:
    """The memory part of the cache key a stored answer was made with ("" without memory)."""
    return json.loads(row["memory"] or "{}").get("key", "")


def detail_skip_reason(detail: dict) -> str | None:
    """Why a valid detail request is not worth a call (I-9), or None to send the crop."""
    left, top, right, bottom = region_fractions(detail["region"])
    if max(right - left, bottom - top) > DETAIL_MAX_SIDE:
        return "region too large to show more detail"
    if detail["why"].strip().lower() in _EMPTY_WHY:
        return "no reason given"
    return None


def shrink_region(region: list[int]) -> list[int]:
    """A valid box (0-1000 integers) shrunk around its centre so neither side is larger than
    DETAIL_MAX_SIDE of the frame; it stays inside the frame. The limit itself is unchanged."""
    max_side = round(DETAIL_MAX_SIDE * REGION_SCALE)
    out = []
    for low, high in ((region[0], region[2]), (region[1], region[3])):
        if high - low > max_side:
            low += (high - low - max_side) // 2
            high = low + max_side
        out.append((low, high))
    return [out[0][0], out[1][0], out[0][1], out[1][1]]


def widen_region(region: list[int], size: tuple[int, int],
                 min_long_side: int = ZOOM_MIN_LONG_SIDE) -> list[int]:
    """A valid box (0-1000 integers) of a picture size (width, height) pixels, widened around its
    centre with its shape kept until its long side is at least min_long_side pixels; moved inward
    to stay inside the frame. It never grows past DETAIL_MAX_SIDE of the frame on either side
    (the existing upper limit), so on a small picture it stops at the largest such box. A box
    already that long is returned unchanged."""
    width, height = size
    w_units, h_units = region[2] - region[0], region[3] - region[1]
    long_px = max(w_units * width, h_units * height) / REGION_SCALE
    if long_px >= min_long_side:
        return list(region)
    max_units = DETAIL_MAX_SIDE * REGION_SCALE
    factor = min(min_long_side / long_px, max_units / w_units, max_units / h_units)
    out = []
    for low, high in ((region[0], region[2]), (region[1], region[3])):
        side = min(math.ceil((high - low) * factor - 1e-9), int(max_units))
        start = round((low + high) / 2 - side / 2)
        start = min(max(start, 0), REGION_SCALE - side)
        out.append((start, start + side))
    return [out[0][0], out[1][0], out[0][1], out[1][1]]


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
    def __init__(self, store: Store, backend, run_id: str, sleep, settings: dict,
                 zoom: bool = False):
        self.store, self.backend, self.run_id, self.sleep = store, backend, run_id, sleep
        self.settings = settings
        self.zoom, self.prompt_sha = zoom, prompt_sha_for(zoom)
        self.lower_only = lower_only(backend, zoom)
        self.kept_retry = False  # set by call(): the answer returned came from the retry
        self.first_valid = None  # set by call(): its first valid answer (with an area or not)
        store.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = store.log_dir / f"{run_id}.jsonl"
        self.calls = 0

    def log(self, record: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def call(self, history, image_id: str, step: str, preview: dict, system_text: str | None = None,
             require_area: bool = False) -> tuple[Reply, dict | None, list[str], list]:
        """One logical answer: transient retries, then one validation retry.

        Zoom runs only: system_text replaces the backend's default system text; require_area
        sends a valid answer without an area (other than a refusal, "not_photograph") to the
        validation retry. Such an answer is still logged as valid, with area_missing true, and if
        no answer with an area follows, the last such answer is returned (self.kept_retry says
        whether it was the retry)."""
        validation_retry = transient_retry = 0
        self.first_valid = None
        fallback = None  # (reply, answer, from the retry) of a valid answer without an area
        while True:
            if system_text is None:  # zoom off: the call exactly as without the zoom
                body = self.backend.build(history)
            else:
                body = self.backend.build(history, system_text)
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
            area_missing = (require_area and parsed is not None and not parsed["detail_request"]
                            and parsed["image_kind"] != "not_photograph")
            record = {
                "kind": "call", "run_id": self.run_id, "time": _now(), "image_id": image_id,
                "step": step, "backend": self.backend.name, "model": self.backend.model,
                "served_model": reply.served_model,
                "model_mismatch": bool(reply.served_model and reply.served_model != self.backend.model),
                "settings": self.backend.settings, "prompt_sha": self.prompt_sha,
                "preview": preview,
                "validation_retry": validation_retry, "transient_retry": transient_retry,
                "request": redact_images(body), "http_status": reply.status,
                "raw_response": reply.text, "answer_text": reply.answer,
                "valid": parsed is not None, "errors": errors, "transport_error": transport_error,
                "latency_s": round(latency, 3), "usage": reply.usage,
            }
            if require_area:  # zoom runs only, so call lines with the zoom off are unchanged
                record["area_missing"] = area_missing
            self.log(record)
            if reply.status == 429:
                raise RateLimited(f"rate limited at {image_id}; see {self.log_path.name}")
            if parsed is not None and self.first_valid is None:
                self.first_valid = parsed
            if area_missing:
                fallback = (reply, parsed, validation_retry > 0)
                if validation_retry >= 1:
                    return self._give_up(reply, errors, history, fallback)
                validation_retry += 1
                history = self.backend.add_turn(history, reply.answer,
                                                retry_text([ZOOM_MISSING_ERROR]))
                continue
            if parsed is not None:
                self.kept_retry = validation_retry > 0
                return reply, parsed, errors, history
            if reply.status in TRANSIENT_STATUSES or reply.status is None:
                if transient_retry < len(TRANSIENT_WAITS_S):
                    self.sleep(TRANSIENT_WAITS_S[transient_retry])
                    transient_retry += 1
                    continue
                return self._give_up(reply, errors, history, fallback)
            if reply.status != 200 or validation_retry >= 1:
                return self._give_up(reply, errors, history, fallback)
            validation_retry += 1
            history = self.backend.add_turn(history, reply.answer, retry_text(errors))

    def _give_up(self, reply, errors, history, fallback):
        """No valid answer with an area: the last valid answer without one, else none."""
        if fallback is None:
            return reply, None, errors, history
        fallback_reply, answer, from_retry = fallback
        self.kept_retry = from_retry
        return fallback_reply, answer, [], history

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
        if self.zoom:  # the first look must name one area (ZOOM_TEXT in place of the field line)
            reply, answer, errors, history = self.call(history, image_id, "first", preview,
                                                       SYSTEM_TEXT_ZOOM, require_area=True)
        else:
            reply, answer, errors, history = self.call(history, image_id, "first", preview)
        first, first_reply, first_from_retry = answer, reply, self.kept_retry
        first_seen = self.first_valid  # differs from first only when no area came after a retry
        refused_first = answer is not None and answer["image_kind"] == "not_photograph"
        detail, note, crop_error = None, None, None
        if answer and answer.get("detail_request"):
            detail = dict(answer["detail_request"])
            if self.zoom and refused_first:
                detail["not_sent"] = "not a photograph: no zoom"
            elif self.zoom:  # always sent: shrunk to the limit instead of skipped
                asked = detail["region"]
                sent = shrink_region(asked)
                shrunk = sent != asked
                if not shrunk:
                    try:
                        sent = widen_region(asked, source_size(item.frame))
                    except CROP_ERRORS as exc:
                        crop_error = type(exc).__name__
                detail |= {"asked_region": asked, "sent_region": sent, "shrunk": shrunk,
                           "widened": not shrunk and sent != asked}
            else:
                skip = detail_skip_reason(detail)
                if skip:
                    detail["not_sent"] = skip
        if detail and not detail.get("not_sent"):
            region = detail.get("sent_region", detail["region"])
            if crop_error is None:
                try:
                    crop = prepare_crop(item.frame, region_fractions(region), self.settings)
                except CROP_ERRORS as exc:
                    crop_error = type(exc).__name__
        if detail and not detail.get("not_sent") and crop_error:
            detail["crop_error"] = crop_error
            note = f"detail call failed (crop not made: {crop_error}); first answer kept"
        elif detail and not detail.get("not_sent"):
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
        zoom = None
        if self.zoom and first is not None:
            second, kept_first = answer, False
            if (self.lower_only and not refused_first and detail is not None
                    and second is not first
                    and first["score"] - second["score"] < ZOOM_LOWER_ONLY_POINTS):
                # zoom done, but not lower by ZOOM_LOWER_ONLY_POINTS: the first look stays final
                answer, reply, kept_first = first, first_reply, True
                note = None  # the second answer (and any request in it) is not the one kept
            zoom = self._zoom_record(first, first_from_retry, refused_first, detail, answer,
                                     first_seen, kept_first)
            if self.lower_only:  # absent otherwise, so Gemini records stay as they were
                zoom["lower_only"] = ZOOM_LOWER_ONLY_POINTS
                if zoom["status"] == "done":
                    zoom |= {"second_score": second["score"], "second_reason": second["reason"]}
            if zoom["status"] == "missing":
                note = f"zoom missing: no area named; {zoom['kept_answer']} answer kept"
            elif zoom["status"] == "failed":
                note = "zoom failed: " + note
        result = {
            "source_hash": item.source_hash,
            "cache_key": cache_key(item.source_hash, self.backend, self.settings, memory.key,
                                   self.zoom),
            "run_id": self.run_id, "backend": self.backend.name, "model": self.backend.model,
            "served_model": reply.served_model, "prompt_sha": self.prompt_sha,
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
        if self.zoom:
            result["zoom"] = zoom  # logged and returned, not a store column
        self.log({"kind": "result", "time": _now(), "image_id": image_id,
                  "file": item.frame.stem, **result})
        return result

    @staticmethod
    def _zoom_record(first, first_from_retry, refused_first, detail, final, first_seen,
                     kept_first: bool = False) -> dict:
        """First look beside final answer. status: done (final answer after the crop), missing
        (no area named, even after the retry), failed (the detail call gave no valid answer),
        refused (first look "not_photograph": no zoom call, not counted as missing). When
        missing, first_* is the original first look and kept_answer says which answer was kept.
        kept_first: the zoom was done but the first look stays final (lower-only rule)."""
        if refused_first:
            status = "refused"
        elif detail is None:
            status = "missing"
        elif final is first and not kept_first:
            status = "failed"
        else:
            status = "done"
        kept = ("zoom" if status == "done" and not kept_first
                else ("first look retry" if first_from_retry else "first look"))
        if status == "missing" and first_seen is not None:
            first = first_seen
        return {"status": status, "kept_answer": kept, "first_score": first["score"],
                "first_stars": None if refused_first else stars_for(first["score"]),
                "first_reason": first["reason"], "first_uncertain": first["uncertain"],
                "asked_region": detail.get("asked_region") if detail else None,
                "sent_region": detail.get("sent_region") if detail else None,
                "shrunk": bool(detail and detail.get("shrunk")),
                "widened": bool(detail and detail.get("widened")),
                "final_score": final["score"], "final_reason": final["reason"]}


def assess_frames(store: Store, frames: list[ImportedFrame], backend, *, run_id: str | None = None,
                  on_result=None, sleep=time.sleep, memory=None,
                  settings: dict = PREVIEW_SETTINGS, require_detail: str = "auto") -> RunSummary:
    """Assess each frame that has no successful answer under the current cache key.

    memory: None (baseline: nothing added) or a callable returning the MemoryContext for the
    next photo; it is asked again per photo, so rules saved during a run apply to later photos.
    settings: the model preview settings (the frames must be imported with the same).
    require_detail: the required zoom, "auto" (on for Gemini, off for Ollama), "on" or "off";
    both the chosen and the effective value are in the run header, and, on Ollama with the zoom
    on, the lower-only threshold (zoom_lower_only)."""
    run_id = run_id or (f"{backend.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                        f"{uuid.uuid4().hex[:6]}")
    zoom = zoom_effective(require_detail, backend)
    run = _Run(store, backend, run_id, sleep, settings, zoom)
    prompt_sha = run.prompt_sha
    summary = RunSummary(run_id, run.log_path, zoom_on=zoom, zoom_lower_only=run.lower_only)
    first = memory() if memory else MemoryContext()
    run.log({"kind": "run", "run_id": run_id, "time": _now(), "backend": backend.name,
             "model": backend.model, "settings": backend.settings, "prompt_sha": prompt_sha,
             "system_text": SYSTEM_TEXT, "criteria_text": CRITERIA_TEXT, "frames": len(frames),
             "preview_settings": settings, "memory_on": first.on, "preset": first.preset_name,
             "preset_text": first.preset_text}
            # compiled mode only, so off/on run headers stay exactly as before T-19
            | ({"memory_mode": first.mode_name,
                "compiled_versions": first.compiled_info()["compiled_versions"]}
               if first.mode == "compiled" else {})
            | {"require_detail": require_detail,
               "require_detail_effective": "on" if zoom else "off"}
            | ({"zoom_system_text": SYSTEM_TEXT_ZOOM} if zoom else {})
            # Ollama zoom-on only, so Gemini and zoom-off headers stay as they were
            | ({"zoom_lower_only": ZOOM_LOWER_ONLY_POINTS} if run.lower_only else {}))
    preview_key = settings_key(settings)
    for item in frames:
        # A rated photo keeps an answer made with the same settings as this run (the cache key
        # with that answer's own memory, so a change of memory alone does not reassess it).
        kept = next((row for row in store.ok_assessments(item.source_hash, backend.name,
                                                         backend.model, preview_key, prompt_sha)
                     if row["cache_key"] == cache_key(item.source_hash, backend, settings,
                                                      _memory_key(row), zoom)), None
                    ) if item.rating != 0 else None
        if kept is not None:
            summary.kept_rated += 1  # reviewed: its answer and rating are left alone
            store.make_current(kept["id"])  # shown again if another setting's answer is newer
            run.log_skipped(item, "kept_rated", kept["id"])
            continue
        context = memory() if memory else MemoryContext()
        key = cache_key(item.source_hash, backend, settings, context.key, zoom)
        cached = store.assessment_for_cache_key(key)
        if cached is not None:
            summary.cached += 1
            store.make_current(cached["id"])  # shown again if another setting's answer is newer
            run.log_skipped(item, "cached", cached["id"])
            continue
        row = store.preview(item.source_hash, preview_key)
        if row is None or not Path(row["path"]).exists():
            run.log_memory(item, context)
            result = {"source_hash": item.source_hash, "cache_key": key, "run_id": run_id,
                      "backend": backend.name, "model": backend.model, "prompt_sha": prompt_sha,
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
        zoom_info = result.get("zoom")
        if zoom_info:
            summary.zoom_done += zoom_info["status"] == "done"
            summary.zoom_missing += zoom_info["status"] == "missing"
            summary.zoom_failed += zoom_info["status"] == "failed"
            summary.zoom_shrunk += zoom_info["shrunk"]
            summary.zoom_widened += zoom_info["widened"]
            summary.zoom_kept_first += (zoom_info["status"] == "done"
                                        and zoom_info["kept_answer"] != "zoom")
        if on_result:
            on_result(item, result)
    summary.calls = run.calls
    return summary
