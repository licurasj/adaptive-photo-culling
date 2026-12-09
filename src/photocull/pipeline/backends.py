"""Model backends: local Ollama and Google Gemini, both over plain HTTPS/HTTP REST.

Each backend builds the full request body, sends it and returns what came back. Besides the
photo calls, a text-only call (no image, own system text and answer schema) serves the memory
housekeeping role (photocull.memory.housekeeping): text_turn, add_turn and build_text, sent
with its own, longer timeout; the reply's stop reason is read there. Keys are
read from a file named by the caller and kept only in memory; they are sent as a header,
never in a request body, so the logged body never holds them.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from photocull.pipeline.prompt import ANSWER_SCHEMA_GEMINI, ANSWER_SCHEMA_JSON, SYSTEM_TEXT

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OLLAMA_URL = "http://localhost:11434/api/chat"
TRANSPORT_ERRORS = (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError)


@dataclass
class Reply:
    body: dict  # the request body as sent (images still inside; redact before logging)
    status: int | None
    text: str  # raw HTTP response text
    headers: dict
    answer: str | None  # the model's answer text (thinking left out)
    usage: dict = field(default_factory=dict)
    served_model: str | None = None
    # why the model stopped, as the API says it (Ollama done_reason, e.g. "stop" or "length";
    # Gemini finishReason, e.g. "STOP" or "MAX_TOKENS"); read by the housekeeping call only
    stop: str | None = None


def http_json(url: str, body: dict | None, headers: dict, timeout: float = 300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace"), dict(exc.headers or {})


def load_key(key_file: Path) -> str:
    """GEMINI_API_KEY=... or a single line holding the key. The key is never printed."""
    lines = [ln.strip() for ln in Path(key_file).read_text(encoding="utf-8-sig").splitlines()
             if ln.strip()]
    for line in lines:
        if line.startswith("GEMINI_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
            if key:
                return key
    if len(lines) == 1 and "=" not in lines[0]:
        return lines[0]
    raise ValueError(f"no key found in {Path(key_file).name}")


class Ollama:
    name = "ollama"
    zoom_default = False  # required zoom (assess require_detail "auto"): off for local models
    # required zoom on: the closer look may lower the score but not raise it (assess
    # ZOOM_LOWER_ONLY_POINTS); measured on Gemma, where rises after the zoom did not help
    zoom_may_only_lower = True

    def __init__(self, model: str, url: str = OLLAMA_URL):
        self.model, self.url = model, url
        self.settings = {"temperature": 0}

    def first_turn(self, image_b64: str, text: str) -> list[dict]:
        return [{"role": "user", "content": text, "images": [image_b64]}]

    def add_turn(self, history, answer, text, image_b64=None) -> list[dict]:
        turn = {"role": "user", "content": text}
        if image_b64:
            turn["images"] = [image_b64]
        return history + [{"role": "assistant", "content": answer or ""}, turn]

    def build(self, history, system_text: str = SYSTEM_TEXT) -> dict:
        return {"model": self.model, "stream": False, "format": ANSWER_SCHEMA_JSON,
                "options": self.settings,
                "messages": [{"role": "system", "content": system_text}] + history}

    def text_turn(self, text: str) -> list[dict]:
        return [{"role": "user", "content": text}]

    def build_text(self, history, system: str, schemas: dict, options: dict | None = None) -> dict:
        """A text-only request: own system text, schemas["json"] as the answer format;
        options (such as the context length) are added to the backend's settings."""
        return {"model": self.model, "stream": False, "format": schemas["json"],
                "options": self.settings | (options or {}),
                "messages": [{"role": "system", "content": system}] + history}

    def send(self, body: dict, timeout: float = 300) -> Reply:
        status, text, headers = http_json(self.url, body, {}, timeout)
        reply = Reply(body, status, text, headers, None, served_model=self.model)
        if status == 200:
            resp = json.loads(text)
            reply.answer = resp.get("message", {}).get("content")
            reply.stop = resp.get("done_reason")
            reply.usage = {k: resp.get(k) for k in (
                "prompt_eval_count", "eval_count", "total_duration", "load_duration",
                "prompt_eval_duration", "eval_duration")}
            reply.usage["thinking_chars"] = len(resp.get("message", {}).get("thinking") or "")
        return reply


class Gemini:
    name = "gemini"
    zoom_default = True  # required zoom (assess require_detail "auto"): on for Gemini
    zoom_may_only_lower = False  # required zoom on: the answer after the closer look is final

    def __init__(self, model: str, key_file: Path):
        self.model = model
        self._key = load_key(key_file)
        self.settings = {"temperature": 0, "responseMimeType": "application/json"}

    def __repr__(self) -> str:  # never show the key
        return f"Gemini(model={self.model!r})"

    def first_turn(self, image_b64: str, text: str) -> list[dict]:
        return [{"role": "user", "parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}}, {"text": text}]}]

    def add_turn(self, history, answer, text, image_b64=None) -> list[dict]:
        parts = [{"text": text}]
        if image_b64:
            parts.insert(0, {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
        return history + [{"role": "model", "parts": [{"text": answer or ""}]},
                          {"role": "user", "parts": parts}]

    def build(self, history, system_text: str = SYSTEM_TEXT) -> dict:
        return {"systemInstruction": {"parts": [{"text": system_text}]},
                "contents": history,
                "generationConfig": {**self.settings, "responseSchema": ANSWER_SCHEMA_GEMINI}}

    def text_turn(self, text: str) -> list[dict]:
        return [{"role": "user", "parts": [{"text": text}]}]

    def build_text(self, history, system: str, schemas: dict, options: dict | None = None) -> dict:
        """A text-only request: own system text, schemas["gemini"] as the response schema.
        options (Gemini generationConfig names, such as topP) are added to the settings."""
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": history,
                "generationConfig": {**self.settings, **(options or {}),
                                     "responseSchema": schemas["gemini"]}}

    def send(self, body: dict, timeout: float = 300) -> Reply:
        status, text, headers = http_json(
            f"{GEMINI_BASE}/models/{self.model}:generateContent", body,
            {"x-goog-api-key": self._key}, timeout)
        reply = Reply(body, status, text, headers, None)
        if status == 200:
            resp = json.loads(text)
            reply.usage = resp.get("usageMetadata", {})
            reply.served_model = resp.get("modelVersion")
            try:
                reply.stop = resp["candidates"][0].get("finishReason")
            except (KeyError, IndexError):
                pass
            try:
                reply.answer = "".join(p.get("text", "") for p in
                                       resp["candidates"][0]["content"]["parts"]
                                       if not p.get("thought"))
            except (KeyError, IndexError):
                reply.answer = None
        return reply
