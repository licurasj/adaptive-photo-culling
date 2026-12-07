"""Backend trial: score preview images with Gemini or a local Ollama model.

One image per call, schema-constrained JSON answer, one retry on an invalid
answer. Every call is written to a JSONL log with the exact text sent and the
raw answer; image bytes and keys are never written.

Usage (from the code/ folder):
    python tools/backend_trial.py previews --src DIR --out DIR
    python tools/backend_trial.py models --key-file FILE
    python tools/backend_trial.py run --backend gemini --model ID --previews DIR \
        --log FILE --key-file FILE [--briefs A,B | --briefs none] \
        [--max-usd 10 --price-in USD_PER_1M --price-out USD_PER_1M]
    python tools/backend_trial.py run --backend ollama --model gemma4:26b ...

--briefs none sends the criteria only. --max-usd stops the run once the
estimated spend, from the reported token counts, reaches the limit.

Only the standard library and Pillow are used.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

PREVIEW_LONG_EDGE = 1024
PREVIEW_QUALITY = 85
REASON_MAX = 300
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OLLAMA_URL = "http://localhost:11434/api/chat"
TRANSIENT_STATUSES = (500, 502, 503, 504)
TRANSIENT_WAITS_S = (10, 30)  # waits before the 2nd and 3rd try after a server or network error

SYSTEM_TEXT = """You assess one photograph for a photographer who is culling a shoot.
Score the image from 0 to 100 against the criteria and the brief below.
Answer with one JSON object only, with these fields:
- image_id: copy exactly the image ID given in the message.
- score: an integer from 0 to 100.
- reason: at most 300 characters. Name what you can see in this photo that decided the score.
- uncertain: true if the preview is not enough to judge, otherwise false.
- detail_request: optional. Only if a detail you cannot see at this size would change the score:
  {"region": a named area such as "face of the person on the left", "why": short}.
Judge only what is visible. Do not guess about things outside the frame."""

CRITERIA_TEXT = """Criteria:
1. Technical: focus on the main subject, exposure, motion blur that was not intended.
2. Composition: framing, horizon, distracting elements at the edges.
3. Moment and content: expression, gesture, light, what the picture shows.
Intentional softness, fog or blur that serves the picture is not a fault."""

BRIEFS = {
    "A": """Brief A (portfolio): Find the frames worth printing and sharing as the best of this shoot.
Reward strong composition, good light and a decisive moment. Technical faults weigh heavily.""",
    "B": """Brief B (record of the day): Keep frames that clearly show what and who was there.
Looks matter little. Score low only if the subject cannot be made out.""",
}

ANSWER_SCHEMA_GEMINI = {
    "type": "OBJECT",
    "properties": {
        "image_id": {"type": "STRING"},
        "score": {"type": "INTEGER"},
        "reason": {"type": "STRING"},
        "uncertain": {"type": "BOOLEAN"},
        "detail_request": {
            "type": "OBJECT",
            "properties": {"region": {"type": "STRING"}, "why": {"type": "STRING"}},
            "required": ["region", "why"],
        },
    },
    "required": ["image_id", "score", "reason", "uncertain"],
    "propertyOrdering": ["image_id", "score", "reason", "uncertain", "detail_request"],
}

ANSWER_SCHEMA_JSON = {
    "type": "object",
    "properties": {
        "image_id": {"type": "string"},
        "score": {"type": "integer"},
        "reason": {"type": "string"},
        "uncertain": {"type": "boolean"},
        "detail_request": {
            "type": "object",
            "properties": {"region": {"type": "string"}, "why": {"type": "string"}},
            "required": ["region", "why"],
        },
    },
    "required": ["image_id", "score", "reason", "uncertain"],
}


class RateLimited(Exception):
    pass


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


NO_BRIEF = "none"


def system_text(brief_id: str) -> str:
    """The system prompt; without a brief it no longer mentions one."""
    if brief_id == NO_BRIEF:
        return SYSTEM_TEXT.replace("against the criteria and the brief below", "against the criteria below")
    return SYSTEM_TEXT


def user_text(image_id: str, brief_id: str) -> str:
    if brief_id == NO_BRIEF:
        return f"{CRITERIA_TEXT}\n\nImage ID: {image_id}"
    return f"{CRITERIA_TEXT}\n\n{BRIEFS[brief_id]}\n\nImage ID: {image_id}"


def validate(raw: str, image_id: str) -> tuple[dict | None, list[str]]:
    errors: list[str] = []
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, [f"not JSON: {exc}"]
    if not isinstance(obj, dict):
        return None, ["answer is not a JSON object"]
    if obj.get("image_id") != image_id:
        errors.append(f"image_id must be {image_id!r}, got {obj.get('image_id')!r}")
    score = obj.get("score")
    if not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= 100:
        errors.append(f"score must be an integer 0-100, got {score!r}")
    reason = obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        errors.append("reason missing or empty")
    elif len(reason) > REASON_MAX:
        errors.append(f"reason longer than {REASON_MAX} characters ({len(reason)})")
    if not isinstance(obj.get("uncertain"), bool):
        errors.append("uncertain must be true or false")
    det = obj.get("detail_request")
    if det is not None and not (
        isinstance(det, dict) and isinstance(det.get("region"), str) and isinstance(det.get("why"), str)
    ):
        errors.append("detail_request must have string region and why")
    return (obj if not errors else None), errors


# ---------- previews ----------

def make_previews(src: Path, out: Path) -> None:
    from PIL import Image, ImageOps

    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    manifest = []
    for n, path in enumerate(files, 1):
        image_id = f"t{n:02d}"
        with Image.open(path) as im:
            orientation = im.getexif().get(0x0112)
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((PREVIEW_LONG_EDGE, PREVIEW_LONG_EDGE), Image.Resampling.LANCZOS)
            dest = out / f"{image_id}.jpg"
            im.save(dest, "JPEG", quality=PREVIEW_QUALITY)  # no exif, no icc: metadata stripped
        data = dest.read_bytes()
        manifest.append({
            "image_id": image_id,
            "source_name": path.name,
            "source_orientation": orientation,
            "preview_size": list(im.size),
            "preview_bytes": len(data),
            "preview_sha256": hashlib.sha256(data).hexdigest(),
        })
        print(image_id, path.name, im.size)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


# ---------- backends ----------

def load_key(key_file: Path) -> str:
    """Read GEMINI_API_KEY=... or, if the file holds a single line without '=', that line."""
    lines = [ln.strip() for ln in key_file.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    for line in lines:
        if line.startswith("GEMINI_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
            if key:
                return key
    if len(lines) == 1 and "=" not in lines[0]:
        return lines[0]
    sys.exit("No key found: expected GEMINI_API_KEY=... or a single line holding the key")


def http_json(url: str, body: dict | None, headers: dict, timeout: float = 300) -> tuple[int, str, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace"), dict(exc.headers or {})


def safe_headers(h: dict) -> dict:
    """Response headers worth keeping (rate-limit hints); never request headers."""
    keep = ("retry-after", "x-ratelimit", "date", "server-timing")
    return {k: v for k, v in h.items() if k.lower().startswith(keep)}


def redact_images(body: dict) -> dict:
    """Copy of a request body with every base64 image replaced by its size and hash."""
    def walk(x):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                if k == "data" and isinstance(v, str) and len(v) > 1000:
                    raw = base64.b64decode(v)
                    out[k] = {"omitted_image_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                elif k == "images" and isinstance(v, list):
                    out[k] = [{"omitted_image_bytes": len(base64.b64decode(i)),
                               "sha256": hashlib.sha256(base64.b64decode(i)).hexdigest()} for i in v]
                else:
                    out[k] = walk(v)
            return out
        if isinstance(x, list):
            return [walk(i) for i in x]
        return x
    return walk(body)


class Gemini:
    def __init__(self, model: str, key: str):
        self.model, self.key = model, key
        self.settings = {"temperature": 0, "responseMimeType": "application/json"}

    def call(self, history: list[dict], image_b64: str | None = None) -> tuple[dict, int, str, dict, str | None, dict]:
        body = {
            "systemInstruction": {"parts": [{"text": self.system}]},
            "contents": history,
            "generationConfig": {**self.settings, "responseSchema": ANSWER_SCHEMA_GEMINI},
        }
        status, text, headers = http_json(
            f"{GEMINI_BASE}/models/{self.model}:generateContent", body, {"x-goog-api-key": self.key}
        )
        answer, usage = None, {}
        if status == 200:
            resp = json.loads(text)
            usage = resp.get("usageMetadata", {})
            try:
                answer = "".join(p.get("text", "") for p in resp["candidates"][0]["content"]["parts"]
                                 if not p.get("thought"))
            except (KeyError, IndexError):
                answer = None
        return body, status, text, headers, answer, usage

    def first_turn(self, image_b64: str, text: str) -> list[dict]:
        return [{"role": "user", "parts": [{"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                                           {"text": text}]}]

    def add_retry(self, history: list[dict], answer: str | None, error_text: str) -> list[dict]:
        return history + [{"role": "model", "parts": [{"text": answer or ""}]},
                          {"role": "user", "parts": [{"text": error_text}]}]


class Ollama:
    def __init__(self, model: str):
        self.model = model
        self.settings = {"temperature": 0}

    def call(self, history: list[dict], image_b64: str | None = None):
        body = {"model": self.model, "stream": False, "format": ANSWER_SCHEMA_JSON,
                "options": self.settings,
                "messages": [{"role": "system", "content": self.system}] + history}
        status, text, headers = http_json(OLLAMA_URL, body, {})
        answer, usage = None, {}
        if status == 200:
            resp = json.loads(text)
            answer = resp.get("message", {}).get("content")
            usage = {k: resp.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration",
                                              "load_duration", "prompt_eval_duration", "eval_duration")}
            usage["thinking_chars"] = len(resp.get("message", {}).get("thinking") or "")
        return body, status, text, headers, answer, usage

    def first_turn(self, image_b64: str, text: str) -> list[dict]:
        return [{"role": "user", "content": text, "images": [image_b64]}]

    def add_retry(self, history, answer, error_text):
        return history + [{"role": "assistant", "content": answer or ""},
                          {"role": "user", "content": error_text}]


def list_models(key_file: Path) -> None:
    key = load_key(key_file)
    status, text, _ = http_json(f"{GEMINI_BASE}/models?pageSize=1000", None, {"x-goog-api-key": key})
    if status != 200:
        print("HTTP", status, text[:500])
        return
    for m in json.loads(text).get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print(m["name"], "|", m.get("displayName"), "|", m.get("version"))


# ---------- run ----------

def run(args) -> int:
    previews = Path(args.previews)
    manifest = json.loads((previews / "manifest.json").read_text(encoding="utf-8"))
    if args.backend == "gemini":
        backend = Gemini(args.model, load_key(Path(args.key_file)))
    else:
        backend = Ollama(args.model)
    briefs = args.briefs.split(",")
    run_id = f"{args.backend}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    images = manifest[: args.limit] if args.limit else manifest
    if args.max_usd and not (args.price_in and args.price_out):
        sys.exit("--max-usd needs --price-in and --price-out (USD per 1M tokens)")
    spent_usd = 0.0
    started = time.perf_counter()
    print("run", run_id, "->", log)
    with log.open("a", encoding="utf-8") as fh:
        for brief_id in briefs:
            for item in images:
                image_id = item["image_id"]
                image_b64 = base64.b64encode((previews / f"{image_id}.jpg").read_bytes()).decode()
                backend.system = system_text(brief_id)
                history = backend.first_turn(image_b64, user_text(image_id, brief_id))
                attempt, validation_retries, transient_retries = 0, 0, 0
                while True:
                    if args.max_usd and spent_usd >= args.max_usd:
                        print(f"Cost cap reached: ${spent_usd:.4f} of ${args.max_usd}. Stopping.")
                        return 4
                    t0 = time.perf_counter()
                    try:
                        body, status, text, headers, answer, usage = backend.call(history)
                        transport_error = None
                    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                        body, status, text, headers, answer, usage = (
                            {"contents_omitted": True}, None, "", {}, None, {})
                        transport_error = f"{type(exc).__name__}: {exc}"
                    latency = time.perf_counter() - t0
                    if status == 200:
                        parsed, errors = validate(answer, image_id)
                    else:
                        parsed, errors = None, [f"HTTP {status}" if status else "transport error"]
                    cost = estimate_cost(usage, args.price_in, args.price_out)
                    spent_usd += cost or 0.0
                    record = {
                        "run_id": run_id, "time": now(), "backend": args.backend, "model": args.model,
                        "settings": backend.settings, "brief": brief_id, "image_id": image_id,
                        "preview": {k: item[k] for k in ("preview_size", "preview_bytes", "preview_sha256")}
                        | {"long_edge": PREVIEW_LONG_EDGE, "quality": PREVIEW_QUALITY, "exif": "stripped"},
                        "attempt": attempt, "validation_retry": validation_retries,
                        "transient_retry": transient_retries, "request": redact_images(body), "http_status": status,
                        "response_headers": safe_headers(headers), "raw_response": text,
                        "answer_text": answer, "valid": parsed is not None, "errors": errors,
                        "transport_error": transport_error, "latency_s": round(latency, 3),
                        "usage": usage, "est_cost_usd": cost, "est_spent_usd": round(spent_usd, 6),
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                    mark = "ok" if parsed else "INVALID " + "; ".join(errors)
                    print(f"{brief_id} {image_id} try{attempt} {status} {latency:.1f}s {mark}")
                    if status == 429:
                        print("Rate limited: stopping. See the last log line.")
                        return 3
                    attempt += 1
                    if parsed:
                        break
                    if status in TRANSIENT_STATUSES or status is None:
                        if transient_retries >= len(TRANSIENT_WAITS_S):
                            break
                        wait = TRANSIENT_WAITS_S[transient_retries]
                        transient_retries += 1
                        print(f"  transient error, waiting {wait}s")
                        time.sleep(wait)
                        continue
                    if status != 200 or validation_retries >= 1:
                        break
                    validation_retries += 1
                    history = backend.add_retry(
                        history, answer,
                        "Your answer was invalid: " + "; ".join(errors)
                        + ". Answer again with one JSON object that fixes this.")
    print(f"done in {time.perf_counter() - started:.1f}s, estimated cost ${spent_usd:.4f}")
    return 0


def estimate_cost(usage: dict, price_in: float, price_out: float) -> float | None:
    """Estimate one Gemini call's cost from usageMetadata; thinking tokens bill as output."""
    if not (price_in and price_out) or "promptTokenCount" not in usage:
        return None
    out_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return round((usage["promptTokenCount"] * price_in + out_tokens * price_out) / 1e6, 6)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("previews")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    m = sub.add_parser("models")
    m.add_argument("--key-file", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=["gemini", "ollama"], required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--previews", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--key-file")
    r.add_argument("--briefs", default="A,B")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-usd", type=float, default=0, help="stop once estimated spend reaches this")
    r.add_argument("--price-in", type=float, default=0, help="USD per 1M input tokens")
    r.add_argument("--price-out", type=float, default=0, help="USD per 1M output tokens")
    a = ap.parse_args()
    if a.cmd == "previews":
        make_previews(Path(a.src), Path(a.out))
        return 0
    if a.cmd == "models":
        list_models(Path(a.key_file))
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
