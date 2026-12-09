"""Memory housekeeping (T-19, experimental, off by default): compile a scope's corrections.

A second, text-only model role reads every correction of one scope (a project folder, or a
preset by name) and writes typed, scoped rules with the ids of the corrections behind them.
Each scope is compiled on its own; one correction teaches two of them: its folder, and the
preset that folder used (Lucas, 2026-12-08).
App code then renders the validated rules into the text the assessing model gets
(`--memory compiled` in photocull.pipeline): the app writes the header, the two sentences on
preferences and penalties, and the labels; each rule's statement and applies_when are the
model's own words, sent as written once validated. Notes and changes are never sent.

- Input: the scope's corrections grouped per photo (folder and frame name, and the files of
  the frame recorded with each correction when it was made sharing a content hash: a RAW and
  its JPEG; a different photo saved later under the same name is another photo; older
  corrections only on the same source hash, never through rows of another content; U11, K3;
  L3; see _photos_of), photos and corrections
  in time order, each with the model's answer, the rating before and after, every wording of
  the reason (from the append-only history; trimmed, a wording equal to the one before it
  listed once), the rule's state, where the photographer said
  the reason applies with the correction bar's two ticks (applies_to: "both", the default,
  "this folder only", "the preset only", or null without a rule; T-19 U8, Lucas 2026-12-08:
  for both the model judges from the wording whether the preset learns it, preset only is
  never dropped from the preset), and what the assessing model
  was given then (assessed_with: the preset name and text sent and the rules in effect; a
  rule's text only when the rule belongs to the scope being compiled and is active, other
  rules by number and level only). Corrections whose rule is switched off ("not this time",
  Clear; 'removed' in stores from the first build of 2026-12-07), deleted, or marked
  'replaced' (stores from before 2026-12-07) are left out of the input entirely, so they
  cannot be learned from or cited. Corrections without a reason are kept (rating changes
  only). When none is left and the scope has an active version, a rebuild stores and
  activates an empty version (no model call), so withdrawn guidance stops being sent; when
  that empty version is already active, nothing new is recorded.
- Scopes of a correction: its project folder, and the preset recorded with it (the folder's
  preset when the correction was made); a correction recorded without a preset counts for the
  folder's current preset, if any. A reason ticked for one level only (applies_to folder or
  preset) is input to that level only; a correction without a reason is input to both. A
  preset's input holds the corrections of every folder that used it; each photo there names
  its project folder.
- Output: rules (statement, kind, image types and visual elements from the fixed lists below,
  applies_when, correction_ids), notes (photo-specific; stored, never sent) and changes
  (merged / dropped / conflict). Validated; one retry with the problems; ids must be ids of
  the input. The prompt tells the model never to name a file, photo number or project; the
  app does not check (Lucas, 2026-12-08: no real file name in 9 compiles; versions stored
  before then may hold a "named" list, still shown).
- A call fails, without the retry, when the model stopped at its length limit, or when
  Ollama's prompt used (nearly) all of num_ctx (Ollama then cuts the input without saying so).
  The text call waits TEXT_TIMEOUT, longer than the photo calls.
- Versions: every compile is a row of compiled_memory (failed ones too, and superseded ones:
  valid answers to an input that changed while the model answered; neither is ever active); the
  active version of a scope is the one named by its latest compiled_memory_events row
  ('compiled' or 'restored'). Both tables are append-only.
- Every call is one line in <data folder>/memory-log/housekeeping-calls.jsonl with the full
  request and the raw answer, then one result line. Nothing here runs automatically.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from photocull.memory.rules import MemoryContext, _state, folder_key
from photocull.pipeline.backends import TRANSPORT_ERRORS, Gemini, Reply
from photocull.store.db import Store, default_data_dir, now

CALLS_LOG = "housekeeping-calls.jsonl"
SCOPES = ("project", "preset")
KINDS = ["preference", "penalty"]
ACTIONS = ["merged", "dropped", "conflict"]
IMAGE_TYPES = ["any", "landscape", "nature detail", "portrait", "group", "street", "wildlife",
               "macro", "architecture", "interior", "night", "event", "travel", "still life"]
ELEMENTS = ["any", "focus", "motion blur", "exposure", "light", "colour", "contrast", "noise",
            "horizon", "framing", "edges", "foreground", "background", "sky", "water",
            "fog or haze", "texture", "people", "faces and expression", "moment", "lens flare"]
STATEMENT_MAX = 400
APPLIES_MAX = 300
TEXT_TIMEOUT = 900  # seconds; the housekeeping call only (photo calls: 300)
# A prompt within this many tokens of num_ctx may have been cut by Ollama: the compile fails.
CONTEXT_MARGIN = 256
LENGTH_STOPS = ("length", "MAX_TOKENS")  # Ollama done_reason, Gemini finishReason
EMPTY_VERSION = ("nothing to learn from: every correction of this scope is switched off, deleted, "
                 "replaced or removed; this empty version replaces the earlier guidance (no model "
                 "call)")
NO_CALL = "none"  # backend and model recorded for an empty version: no model was called
EMPTY_ANSWER = "(empty answer)"  # stands in for an empty model turn on a retry (Gemini refuses one)
# num_ctx: the whole history must fit; Ollama cuts silently. Sampling instead of temperature 0:
# with greedy decoding gemma4:26b re-checked its rules in a loop until the context was full
# (T-19 U3 shape check). Both backends sample alike (Gemini's names for the same settings);
# the assessing calls keep temperature 0.
OLLAMA_OPTIONS = {"num_ctx": 16384, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
GEMINI_OPTIONS = {"temperature": 1.0, "topP": 0.95, "topK": 64}

SYSTEM_TEXT = f"""You keep the memory of a photo-culling app. An assessing model scores each \
photo from 0 to 100 (shown as 1 to 5 stars). The photographer corrects its stars and sometimes \
gives a reason. You read every correction of one scope (one project folder, or one named \
preset) and write the rules the assessing model will follow on later photos. You do not see \
the photos.

The rules have two levels, compiled separately from the same corrections: each project \
folder, and each preset. A correction made in a folder that uses a preset is in the input of \
both levels unless its reason is ticked for one level only, so a correction you read may also \
teach the other level; a preset's input holds the corrections of every folder that used it, \
and each photo there names its folder. Write rules \
for this scope only: what holds in this folder (for a project), or what holds for the kind of \
photo this preset is for (for a preset), even when the corrections come from one folder. Never \
copy the other level's rules.

Which level a reason belongs to:
- applies_to is where the photographer said the reason applies, with two ticks in the app \
(this folder, the preset): "both" (the default), "this folder only" or "the preset only" \
(null when no reason was given). A reason ticked for one level only is in the input of that \
level only.
- "this folder only" and "the preset only" are binding. "the preset only": the reason belongs \
to the preset. It is never dropped from a preset compile as specific to one shoot, whatever \
its wording. "this folder only": the folder's compile learns from it like any other reason.
- "both" or null: the folder's compile learns from it; for the preset, judge it from its \
wording:
  - A reason that limits itself to one shoot (such as "in this shoot it is a snow mountain, \
so..." or "just in this folder I don't like it") does not become a preset rule. In a preset \
compile, list it under changes as dropped with the why "specific to one shoot"; the folder's \
own compile still learns from it.
  - Any other reason, such as one that names the preset or the kind of shoot in general ("in \
landscapes I...") or one that states no scope, may become a preset rule; the folder's compile \
may keep it too.

The input lists the photos that were corrected, in time order. Each photo lists its \
corrections in order, each with its id: the model's score, stars and reason; stars_before \
(the rating before the change: a number, "model's stars" when the photographer had not rated \
it yet, 0 when it was unrated); user_stars (the new rating, 0 means the rating was cleared); \
reason_wordings (every wording the photographer gave, oldest first); reason_now (the \
wording that holds now, or null when no reason was given); and assessed_with: what the \
assessing model was given when it scored the photo, or null when not recorded. assessed_with \
holds the preset (name and text, null when none) and the photographer's rules in effect then, \
each with its rule number and scope. A rule with scope "this scope" belongs to the scope you \
compile and has its text; the text is null for a rule that has since been switched off, \
deleted, replaced or removed, which must not be learned from. A rule of the other level \
(scope "preset" or "project folder") is shown by number and scope only. Rule numbers are not \
correction ids: never cite them. compiled_versions, when present, means the model was given \
earlier compiled rules instead.

How to read it:
- Several corrections of one photo are one story. A sequence such as 3 to 4 to 3 is a position \
that moved and settled: follow where it settled; do not keep both sides as equal rules.
- When a reason was reworded, reason_now is what the photographer means now.
- When corrections of different photos disagree, the newer one wins, unless both can hold under \
different conditions; then write each with its condition. Report every such case under changes \
as a conflict.
- A correction without a reason only shows that the stars were wrong; use it as support for a \
rule, not as a rule of its own.
- Use assessed_with to see what a correction answers: when the model was already given a preset \
or rule on the point, the correction shows that it went too far or not far enough.

How to write rules:
- A rule states the general point first and then names the cases it applies to, so that it \
covers similar photos without spreading to unrelated ones.
- kind is "preference" when the point raises photos that have a quality, "penalty" when it \
lowers photos where a condition is met.
- image_types and elements: choose only from the lists below. Use "any" only when the point \
truly holds for every type of photo or every visual element.
- applies_when: one sentence giving the condition under which the rule applies.
- A single correction is enough to make a rule, in a project or a preset compile. A rule \
backed by a single correction gets a narrower applies_when, close to the photo it came from. A \
rule backed by several corrections may be broader, but no broader than they show.
- correction_ids: the ids of every correction the rule comes from. Use only ids from the input.
- Keep nuance: when back-and-forth corrections on one area show a fine distinction, keep the \
distinction in the rule.
- Never name a file, a photo number or a project in a rule.
- Detail that belongs to one photo and does not generalise goes into notes, with its correction \
ids. Notes are kept for the photographer and never sent to the assessing model.
- changes: what you merged (several corrections into one rule), dropped (a correction that gives \
no rule, and why) and judged a conflict (and how you resolved it), each with the correction ids \
and why.

Image types: {", ".join(IMAGE_TYPES)}.
Visual elements: {", ".join(ELEMENTS)}.

Answer with one JSON object only:
{{"rules": [{{"statement": "...", "kind": "preference or penalty", "image_types": ["..."], \
"elements": ["..."], "applies_when": "...", "correction_ids": [1]}}],
 "notes": [{{"correction_ids": [1], "text": "..."}}],
 "changes": [{{"action": "merged, dropped or conflict", "correction_ids": [1], "why": "..."}}]}}"""

INPUT_INTRO = ("The corrections of this scope, grouped by photo; photos and corrections in time "
               "order. Write the rules as instructed.")

RENDER_HEADER = "The photographer's rules{where}, compiled from earlier corrections."
PREFERENCE_SENTENCE = ("A preference raises photos that have the quality it names; it does not "
                       "lower photos that lack it.")
PENALTY_SENTENCE = ("A penalty lowers only photos where its condition is met; it does not change "
                    "other photos.")


def retry_text(errors: list[str]) -> str:
    return ("Your memory answer was invalid: " + "; ".join(errors)
            + ". Answer again with one JSON object that fixes this.")


def _schema(upper: bool) -> dict:
    t = (lambda name: name.upper()) if upper else (lambda name: name)

    def strings(enum=None):
        item = {"type": t("string")} | ({"enum": enum} if enum else {})
        return {"type": t("array"), "items": item}

    ints = {"type": t("array"), "items": {"type": t("integer")}}
    rule = {"type": t("object"), "properties": {
        "statement": {"type": t("string")},
        "kind": {"type": t("string"), "enum": KINDS},
        "image_types": strings(IMAGE_TYPES), "elements": strings(ELEMENTS),
        "applies_when": {"type": t("string")}, "correction_ids": ints},
        "required": ["statement", "kind", "image_types", "elements", "applies_when",
                     "correction_ids"]}
    note = {"type": t("object"), "properties": {"correction_ids": ints,
                                                 "text": {"type": t("string")}},
            "required": ["correction_ids", "text"]}
    change = {"type": t("object"), "properties": {
        "action": {"type": t("string"), "enum": ACTIONS}, "correction_ids": ints,
        "why": {"type": t("string")}}, "required": ["action", "correction_ids", "why"]}
    return {"type": t("object"), "properties": {
        "rules": {"type": t("array"), "items": rule},
        "notes": {"type": t("array"), "items": note},
        "changes": {"type": t("array"), "items": change}},
        "required": ["rules", "notes", "changes"]}


ANSWER_SCHEMAS = {"json": _schema(False), "gemini": _schema(True)}

PROMPT_SHA = hashlib.sha256(json.dumps(
    [SYSTEM_TEXT, INPUT_INTRO, retry_text(["X"]), ANSWER_SCHEMAS, OLLAMA_OPTIONS,
     GEMINI_OPTIONS]).encode()
).hexdigest()[:16]


class NothingToCompile(ValueError):
    """The scope has no corrections that may be learned from, and no active version to clear."""


class NoCompiledMemory(ValueError):
    """Compiled mode was asked for, but neither the project nor its preset has an active
    compiled version."""


# ---- input ----

@dataclass
class ScopeInput:
    scope_info: dict
    photos: list[dict]
    correction_ids: list[int]  # in the input, in time order
    excluded_ids: list[int]  # in the scope but left out: rule off, deleted, replaced, removed
    text: str  # the user text sent


def _check_scope(scope: str) -> None:
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")


def _wordings(events: list[dict]) -> list[dict]:
    """Every reason typed (drafts kept by a one-off too), oldest first, trimmed; nothing from
    before the last deletion of the rule, since a deleted rule is not learned from. A wording
    equal to the one before it after trimming (spaces typed at either end, or the same text
    saved again) is the same wording and listed once, at its first time (U10 review Y3, kept
    for housekeeping only in U11: plain memory stores and sends the text as typed)."""
    out: list[dict] = []
    for e in events:
        if e["kind"] == "deleted":
            out = []
        elif e["kind"] in ("reason", "one_off") and e["text"] and e["text"].strip():
            text = e["text"].strip()
            if not out or out[-1]["text"] != text:
                out.append({"time": e["created_at"], "text": text})
    return out


OTHER_LEVEL = {"project": "project folder", "preset": "preset"}  # scope labels in assessed_with
# applies_to: the correction bar's two ticks (memory.rules.APPLIES_TO), as the model reads them
APPLIES_LABELS = {"both": "both", "folder": "this folder only", "preset": "the preset only"}
# the levels a correction is input to, by its applies_to (None: no reason, both levels)
LEVELS = {None: ("project", "preset"), "both": ("project", "preset"), "folder": ("project",),
          "preset": ("preset",)}


def _assessed_with(store: Store, corr: dict, scope: str, scope_key: str) -> dict | None:
    """What the assessing model was given for the corrected answer, from the memory recorded
    with it: preset name and text, and the rules in effect. A rule of the scope being compiled
    is labelled "this scope" and carries its current text while active (null once switched
    off, deleted, replaced or removed); a rule of another scope carries its number and level
    only, so it cannot be copied into this one (review r1). None when the store has no
    record of it."""
    try:
        sent = json.loads(corr["memory"]) if corr.get("memory") else None
    except json.JSONDecodeError:
        sent = None
    if not isinstance(sent, dict):
        return None
    rules = []
    for rule_id in sent.get("rule_ids") or []:
        rows = store.execute("SELECT text, state, scope, scope_key FROM rules WHERE id=?",
                             (rule_id,))
        if rows and (rows[0]["scope"], rows[0]["scope_key"]) != (scope, scope_key):
            rules.append({"rule": rule_id, "scope": OTHER_LEVEL.get(rows[0]["scope"],
                                                                    rows[0]["scope"])})
            continue
        text = rows[0]["text"].strip() if rows and rows[0]["state"] == "active" else None
        rules.append({"rule": rule_id, "scope": "this scope", "text": text})
    out = {"preset": sent.get("preset"), "preset_text": sent.get("preset_text"), "rules": rules}
    if sent.get("compiled_versions"):
        out["compiled_versions"] = labelled_versions(sent["compiled_versions"])
    return out


def labelled_versions(value: list) -> list[dict]:
    """compiled_versions as {"scope", "id"} entries. Rows recorded before T-19 U8 hold the
    positional form: [preset, project] (project null when the folder had no version of its
    own) or [project] when the preset had none."""
    if all(isinstance(v, dict) for v in value):
        return [{"scope": v.get("scope"), "id": v.get("id")} for v in value]
    scopes = ("preset", "project") if len(value) == 2 else ("project",)
    return [{"scope": s, "id": v} for s, v in zip(scopes, value, strict=False) if v is not None]


def _photos_of(store: Store, rows: list[dict]) -> dict[int, int]:
    """Correction id -> the id of the first correction of the same photo (U11, K3; final
    review 3, L3, Lucas 2026-12-08). Two corrections are of one photo when they have the same
    folder and frame name and the files recorded with them when they were made
    (correction_frames: every file of the frame then, a RAW and its JPEG together) share a
    content hash: a RAW rated before its JPEG appeared keeps its story, and a different photo
    saved later under the same name, or a file row changed since, does not join or split
    them. Corrections made before the files were recorded are joined only on the same source
    hash: with each other, and with a photo of recorded corrections only when every one of
    those came from that same content (review 4, M1), so a chain through recorded rows never
    puts an older correction with one of different content."""
    frames = {r["correction_id"]: set(json.loads(r["hashes"]))
              for r in store.execute("SELECT correction_id, hashes FROM correction_frames")}
    first: dict[int, int] = {r["id"]: r["id"] for r in rows}

    def root(i: int) -> int:
        while first[i] != i:
            i = first[i]
        return i

    def join(a: int, b: int) -> None:
        ra, rb = root(a), root(b)
        first[max(ra, rb)] = min(ra, rb)

    by_name: dict[tuple[str, str], list[dict]] = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        by_name.setdefault((row["folder"], row["file"]), []).append(row)
    for group in by_name.values():
        recorded = [r for r in group if r["id"] in frames]
        older = [r for r in group if r["id"] not in frames]
        for i, a in enumerate(recorded):
            for b in recorded[:i]:
                if frames[a["id"]] & frames[b["id"]]:
                    join(a["id"], b["id"])
        for i, a in enumerate(older):
            for b in older[:i]:
                if a["source_hash"] == b["source_hash"]:
                    join(a["id"], b["id"])
        sources: dict[int, set[str]] = {}  # photo of recorded rows -> their source hashes
        for r in recorded:
            sources.setdefault(root(r["id"]), set()).add(r["source_hash"])
        for a in older:
            for photo, hashes in sources.items():
                if hashes == {a["source_hash"]}:
                    join(a["id"], photo)
    return {i: root(i) for i in first}


def build_input(store: Store, scope: str, scope_key: str) -> ScopeInput:
    """The scope's corrections as the housekeeping input (see the module text)."""
    _check_scope(scope)
    rows = [dict(r) for r in store.execute("SELECT * FROM corrections ORDER BY created_at, id")]
    photo_of = _photos_of(store, rows)
    previous: dict[int, int] = {}  # user_stars of the photo's last correction, in id order
    before: dict[int, int | None] = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        stored = row["previous_stars"]
        last = previous.get(photo_of[row["id"]])
        if stored is None or (stored == 0 and last is None):
            stored = last
        before[row["id"]] = stored
        previous[photo_of[row["id"]]] = row["user_stars"]
    photos: dict[int, dict] = {}
    ids, excluded = [], []
    current: dict[str, str | None] = {}  # folder -> its preset now
    for row in rows:
        if scope == "project":
            if row["folder"] != scope_key:
                continue
        else:
            preset = row["preset_name"]
            if preset is None:  # recorded without a preset: the folder's current one
                if row["folder"] not in current:
                    current[row["folder"]] = store.folder_preset(row["folder"])
                preset = current[row["folder"]]
            if preset != scope_key:
                continue
        corr = _state(store, row)
        if scope not in LEVELS[corr["applies_to"]]:
            continue  # ticked for the other level only (U8): not in this level's input
        # 'replaced' (stores from before 2026-12-07): _state does not count such a rule
        rule = None
        if corr["rule_id"] is None:
            rules = store.execute("SELECT state FROM rules WHERE correction_id=? "
                                  "ORDER BY id DESC LIMIT 1", (corr["id"],))
            rule = rules[0] if rules else None
        replaced = rule is not None and rule["state"] == "replaced"
        if replaced or corr["state"] not in ("active", "") or (corr["rule_id"] is not None
                                                              and corr["rule_state"] != "active"):
            excluded.append(corr["id"])
            continue
        ids.append(corr["id"])
        photo = photos.setdefault(photo_of[corr["id"]], {
            "photo": len(photos) + 1, "file": corr["file"],
            **({"project": Path(corr["folder"]).name} if scope == "preset" else {}),
            "corrections": []})
        prior = before[corr["id"]]
        model = (None if corr["model_stars"] is None else
                 {"score": corr["model_score"], "stars": corr["model_stars"],
                  "reason": corr["model_reason"]})
        photo["corrections"].append({
            "id": corr["id"], "time": corr["created_at"], "model": model,
            "stars_before": "model's stars" if prior is None else prior,
            "user_stars": corr["user_stars"], "reason_wordings": _wordings(corr["events"]),
            "reason_now": corr["reason"].strip() if corr["reason"] else corr["reason"],
            "rule": "active" if corr["rule_id"] else "none",
            "applies_to": APPLIES_LABELS[corr["applies_to"]] if corr["rule_id"] else None,
            "assessed_with": _assessed_with(store, corr, scope, scope_key)})
    if scope == "preset":
        info = {"kind": "preset", "name": scope_key,
                "preset_text": store.preset_text(scope_key)}
    else:
        info = {"kind": "project", "name": Path(scope_key).name}
    plist = list(photos.values())
    text = INPUT_INTRO + "\n\n" + json.dumps({"scope": info, "photos": plist},
                                             ensure_ascii=False, indent=1)
    return ScopeInput(info, plist, ids, excluded, text)


# ---- validation and rendering ----

def _ids(value, known: set[int], where: str, errors: list[str]) -> list[int]:
    if (not isinstance(value, list) or not value
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
        errors.append(f"{where}: correction_ids must be a non-empty list of integers")
        return []
    unknown = [v for v in value if v not in known]
    if unknown:
        errors.append(f"{where}: correction_ids {unknown} are not in the input")
    return list(dict.fromkeys(value))


def _text(obj: dict, name: str, where: str, errors: list[str], limit: int | None = None) -> str:
    value = obj.get(name)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{where}: {name} missing or empty")
        return ""
    if limit and len(value) > limit:
        errors.append(f"{where}: {name} longer than {limit} characters ({len(value)})")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:  # e.g. a lone surrogate from a JSON escape (U11, K4)
        errors.append(f"{where}: {name} holds characters that cannot be stored (not valid "
                      f"Unicode text)")
    return value.strip()


def _items(obj: dict, name: str, errors: list[str]) -> list:
    value = obj.get(name)
    if not isinstance(value, list):
        errors.append(f"{name} must be a list (empty when there are none)")
        return []
    return value


def validate_output(raw: str | None, input_ids) -> tuple[dict | None, list[str]]:
    """The answer, cleaned, when it is valid; else None and the list of problems."""
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, [f"not JSON: {exc}"]
    if not isinstance(obj, dict):
        return None, ["answer is not a JSON object"]
    errors: list[str] = []
    known = set(input_ids)
    out: dict = {"rules": [], "notes": [], "changes": []}
    for i, r in enumerate(_items(obj, "rules", errors), 1):
        where = f"rule {i}"
        if not isinstance(r, dict):
            errors.append(f"{where} is not an object")
            continue
        rule = {"statement": _text(r, "statement", where, errors, STATEMENT_MAX)}
        rule["kind"] = r.get("kind")
        if rule["kind"] not in KINDS:
            errors.append(f"{where}: kind must be one of {KINDS}, got {rule['kind']!r}")
        for name, allowed in (("image_types", IMAGE_TYPES), ("elements", ELEMENTS)):
            value = r.get(name)
            if not isinstance(value, list) or not value:
                errors.append(f"{where}: {name} must be a non-empty list from the given list")
                value = []
            strings = [v for v in value if isinstance(v, str)]
            if len(strings) != len(value):
                errors.append(f"{where}: {name} entries must be strings from the given list")
            wrong = [v for v in strings if v not in allowed]
            if wrong:
                errors.append(f"{where}: {name} {wrong} are not in the list")
            rule[name] = list(dict.fromkeys(strings))
        rule["applies_when"] = _text(r, "applies_when", where, errors, APPLIES_MAX)
        rule["correction_ids"] = _ids(r.get("correction_ids"), known, where, errors)
        out["rules"].append(rule)
    for i, n in enumerate(_items(obj, "notes", errors), 1):
        where = f"note {i}"
        if not isinstance(n, dict):
            errors.append(f"{where} is not an object")
            continue
        out["notes"].append({"correction_ids": _ids(n.get("correction_ids"), known, where,
                                                    errors),
                             "text": _text(n, "text", where, errors)})
    for i, c in enumerate(_items(obj, "changes", errors), 1):
        where = f"change {i}"
        if not isinstance(c, dict):
            errors.append(f"{where} is not an object")
            continue
        if c.get("action") not in ACTIONS:
            errors.append(f"{where}: action must be one of {ACTIONS}, got {c.get('action')!r}")
        out["changes"].append({"action": c.get("action"),
                               "correction_ids": _ids(c.get("correction_ids"), known, where,
                                                      errors),
                               "why": _text(c, "why", where, errors)})
    if errors:
        return None, errors
    cited = {i for part in out.values() for item in part for i in item["correction_ids"]}
    out["uncited_ids"] = [i for i in input_ids if i not in cited]  # for the reader; app-made
    return out, []


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def render(output: dict, scope: str | None = None, scope_key: str | None = None) -> str:
    """The text the assessing model gets, made from the validated rules only: no notes, no
    changes. Statements and applies_when are sent as written. Empty when there are no rules."""
    rules = output["rules"]
    if not rules:
        return ""
    where = (" for this project" if scope == "project" else
             f" for the preset {scope_key}" if scope == "preset" else "")
    lines = [RENDER_HEADER.format(where=where),
             PREFERENCE_SENTENCE, PENALTY_SENTENCE]
    for kind, title in (("preference", "Preferences:"), ("penalty", "Penalties:")):
        chosen = [r for r in rules if r["kind"] == kind]
        if not chosen:
            continue
        lines.append(title)
        for r in chosen:
            types = ("any type of photo" if "any" in r["image_types"]
                     else ", ".join(r["image_types"]))
            elements = ("any" if "any" in r["elements"] else ", ".join(r["elements"]))
            lines.append(f"- {_sentence(r['statement'])} Photos: {types}. Visual elements: "
                         f"{elements}. Applies when: {_sentence(r['applies_when'])}")
    return "\n".join(lines)


# ---- compile, versions, restore ----

@dataclass
class CompileResult:
    version_id: int
    status: str  # 'ok' (now active), 'failed' or 'superseded' (stored, not active; K2)
    calls: int
    error: str | None
    output: dict | None
    rendered: str | None
    new: bool = True  # False: an empty version was already active; nothing was recorded


def _json(value) -> str:
    """JSON as stored and logged: non-ASCII text as it is, unless the value holds text that
    UTF-8 cannot encode (a lone surrogate in a raw answer, U11 K4); then that text is written
    with JSON escapes, so the record can still be stored and reads back the same."""
    text = json.dumps(value, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value)
    return text


def _log(store: Store, record: dict) -> Path:
    store.memory_log_dir.mkdir(parents=True, exist_ok=True)
    path = store.memory_log_dir / CALLS_LOG
    with path.open("a", encoding="utf-8") as fh:
        fh.write(_json({"time": datetime.now(UTC).isoformat(timespec="milliseconds")}
                       | record) + "\n")
    return path


def _tokens(usage: dict) -> tuple[int | None, int | None]:
    """(prompt tokens, output tokens) as the backend reported them (Ollama or Gemini)."""
    prompt = usage.get("prompt_eval_count", usage.get("promptTokenCount"))
    output = usage.get("eval_count", usage.get("candidatesTokenCount"))
    return prompt, output


def _http_error(status: int, text: str) -> str:
    """'HTTP <status>', with the API's own message when it gives one (Ollama: {"error": "..."};
    Gemini: {"error": {"message": "..."}}), cut to 300 characters."""
    try:
        err = json.loads(text).get("error")
    except (json.JSONDecodeError, AttributeError, TypeError):
        err = None
    message = err.get("message") if isinstance(err, dict) else err
    if isinstance(message, str) and message:
        return f"HTTP {status}: {message[:300]}"
    return f"HTTP {status}"


def _call_problem(reply: Reply) -> str | None:
    """Why a 200 answer cannot be used whatever its text says: the model stopped at its length
    limit, or the prompt (nearly) filled Ollama's context and may have been cut. None if
    neither."""
    prompt, output = _tokens(reply.usage or {})
    num_ctx = OLLAMA_OPTIONS["num_ctx"]
    ollama = "prompt_eval_count" in (reply.usage or {})
    if ollama and prompt is not None and prompt >= num_ctx - CONTEXT_MARGIN:
        return (f"input fills the context: prompt {prompt} tokens of num_ctx {num_ctx}; "
                f"Ollama may have cut it without saying so (output {output} tokens)")
    if reply.stop in LENGTH_STOPS:
        ollama = ollama or "eval_count" in (reply.usage or {})
        context = f", num_ctx {num_ctx}" if ollama else ""  # num_ctx: an Ollama setting only
        return (f"the model stopped at its length limit (stop reason {reply.stop}; prompt "
                f"{prompt} tokens, output {output} tokens{context}); the answer is cut off")
    return None


def compile_scope(store: Store, backend, scope: str, scope_key: str) -> CompileResult:
    """One housekeeping call for the scope (plus one retry when the answer is invalid). A valid
    answer becomes a new version and is made active; a failed one is stored, not active.
    HTTP and transport errors, length stops and a full context are not retried.

    backend: a text backend, or a function without arguments that makes one; it is called
    only when a model call is needed (an empty rebuild needs none, so no Gemini key).

    A valid answer is made active only if, when it is stored, the scope's active version and
    its input are still those the compile started from and no version was activated meanwhile
    (U11, K2; L2): a newer rebuild, a restore (also back to the starting version) or a change to the corrections while the model answered (a rule switched off, a new
    correction) means the answer is out of date. It is then kept in history with status
    'superseded', never active and not restorable, and the result and the log line say why.
    """
    with store.transaction():  # the starting point: one consistent read
        data = build_input(store, scope, scope_key)
        active = active_version(store, scope, scope_key)
        last = _latest_event(store, scope, scope_key)
    started = (active["id"] if active else None, data.text, last["id"] if last else None)
    if not data.correction_ids:
        if active is None:
            raise NothingToCompile(f"nothing to compile: no corrections to learn from in "
                                   f"{scope} {scope_key!r}")
        output = json.loads(active["output"]) if active["output"] else {}
        if output.get("empty"):  # already cleared: nothing new to record
            return CompileResult(active["id"], "ok", 0, None, output, "", new=False)
        return _store_empty(store, scope, scope_key, data, started)
    if not hasattr(backend, "send"):
        backend = backend()
    history = backend.text_turn(data.text)
    options = GEMINI_OPTIONS if isinstance(backend, Gemini) else OLLAMA_OPTIONS
    raws: list[str | None] = []
    calls, output, errors = 0, None, []
    base = {"scope": scope, "scope_key": scope_key, "backend": backend.name,
            "model": backend.model, "prompt_sha": PROMPT_SHA}
    log_path = store.memory_log_dir / CALLS_LOG
    for attempt in range(2):
        body = backend.build_text(history, SYSTEM_TEXT, ANSWER_SCHEMAS, options)
        t0 = time.perf_counter()
        try:
            reply, transport = backend.send(body, timeout=TEXT_TIMEOUT), None
        except TRANSPORT_ERRORS as exc:
            reply = Reply(body, None, "", {}, None)
            transport = f"{type(exc).__name__}: {exc} (timeout {TEXT_TIMEOUT} s)"
        latency = time.perf_counter() - t0
        calls += 1
        problem = _call_problem(reply) if reply.status == 200 else None
        if problem:
            output, errors = None, [problem]
            raws.append(reply.answer)
        elif reply.status == 200:
            output, errors = validate_output(reply.answer, data.correction_ids)
            raws.append(reply.answer)
        else:
            output = None
            errors = [_http_error(reply.status, reply.text) if reply.status
                      else f"transport error: {transport}"]
            raws.append(reply.text)
        log_path = _log(store, {"kind": "housekeeping_call", **base, "attempt": attempt,
                                "request": body, "http_status": reply.status,
                                "raw_response": reply.text, "answer_text": reply.answer,
                                "served_model": reply.served_model, "stop_reason": reply.stop,
                                "valid": output is not None, "errors": errors,
                                "latency_s": round(latency, 3), "usage": reply.usage})
        if output is not None or reply.status != 200 or problem:
            break
        answer = reply.answer if (reply.answer or "").strip() else EMPTY_ANSWER
        history = backend.add_turn(history, answer, retry_text(errors))
    status = "ok" if output is not None else "failed"
    rendered = render(output, scope, scope_key) if output is not None else None
    # A server's own message can hold characters UTF-8 cannot store (a lone surrogate); store
    # those escaped rather than fail to record the version (U11 review).
    error = None if output is not None else (
        "; ".join(errors).encode("utf-8", "backslashreplace").decode("utf-8"))
    with store.transaction():
        if status == "ok":
            stale = _out_of_date(store, scope, scope_key, started)
            if stale:
                status, error = "superseded", stale
        fields = {"created_at": now(), "scope": scope, "scope_key": scope_key, "status": status,
                  "input": data.text, "raw_answers": _json(raws),
                  "output": _json(output) if output else None,
                  "rendered": rendered,
                  "correction_ids": json.dumps(data.correction_ids),
                  "excluded_ids": json.dumps(data.excluded_ids),
                  "backend": backend.name, "model": backend.model, "prompt_sha": PROMPT_SHA,
                  "calls": calls, "error": error, "log_path": str(log_path)}
        version_id = store.execute(
            f"INSERT INTO compiled_memory ({', '.join(fields)}) VALUES "
            f"({', '.join('?' for _ in fields)}) RETURNING id", tuple(fields.values()))[0]["id"]
        if status == "ok":
            _activate(store, scope, scope_key, version_id, "compiled")
    _log(store, {"kind": "housekeeping_result", **base, "version_id": version_id,
                 "status": status, "error": error, "calls": calls,
                 "correction_ids": data.correction_ids, "excluded_ids": data.excluded_ids,
                 "rendered": rendered})
    return CompileResult(version_id, status, calls, error, output, rendered)


def _latest_event(store: Store, scope: str, scope_key: str) -> dict | None:
    """The scope's latest activation event (compiled or restored), or None."""
    rows = store.execute("SELECT id, kind, version_id FROM compiled_memory_events WHERE "
                         "scope=? AND scope_key=? ORDER BY id DESC LIMIT 1", (scope, scope_key))
    return dict(rows[0]) if rows else None


def _out_of_date(store: Store, scope: str, scope_key: str,
                 started: tuple[int | None, str, int | None]) -> str | None:
    """Inside the storing transaction: why a compile that started from started (the active
    version's id, or None; the input text; the scope's latest activation event id, or None)
    may no longer be made active, or None when all are unchanged (U11, K2). Every compile and
    restore adds an event, so a restore back to the starting version also counts (final
    review 3, L2)."""
    active = active_version(store, scope, scope_key)
    now_id = active["id"] if active else None
    last = _latest_event(store, scope, scope_key)
    if now_id != started[0] or (last["id"] if last else None) != started[2]:
        was = f"#{started[0]}" if started[0] is not None else "none"
        how = f", {last['kind']}" if last else ""
        return (f"superseded: the active version changed while the model answered (was "
                f"{was}, now #{now_id}{how}); kept, not made active")
    if build_input(store, scope, scope_key).text != started[1]:
        return ("superseded: the scope's corrections changed while the model answered (the "
                "answer does not cover them); kept, not made active; compile again")
    return None


def _store_empty(store: Store, scope: str, scope_key: str, data: ScopeInput,
                 started: tuple[int | None, str, int | None]) -> CompileResult:
    """A rebuild with no correction left to learn from (all switched off, deleted, replaced or
    removed): an empty version, made by the app without a model call (backend and model
    recorded as "none"), becomes active, so the scope's earlier guidance is no longer sent.
    Earlier versions stay and can be restored. Stored as superseded instead when the scope
    changed since the input was read (K2)."""
    output = {"rules": [], "notes": [], "changes": [], "uncited_ids": [],
              "empty": EMPTY_VERSION}
    base = {"scope": scope, "scope_key": scope_key, "backend": NO_CALL,
            "model": NO_CALL, "prompt_sha": PROMPT_SHA}
    log_path = store.memory_log_dir / CALLS_LOG
    with store.transaction():
        error = _out_of_date(store, scope, scope_key, started)
        status = "superseded" if error else "ok"
        fields = {"created_at": now(), "scope": scope, "scope_key": scope_key, "status": status,
                  "input": data.text, "raw_answers": "[]",
                  "output": json.dumps(output, ensure_ascii=False), "rendered": "",
                  "correction_ids": "[]", "excluded_ids": json.dumps(data.excluded_ids),
                  "backend": NO_CALL, "model": NO_CALL, "prompt_sha": PROMPT_SHA,
                  "calls": 0, "error": error, "log_path": str(log_path)}
        version_id = store.execute(
            f"INSERT INTO compiled_memory ({', '.join(fields)}) VALUES "
            f"({', '.join('?' for _ in fields)}) RETURNING id", tuple(fields.values()))[0]["id"]
        if status == "ok":
            _activate(store, scope, scope_key, version_id, "compiled")
    _log(store, {"kind": "housekeeping_result", **base, "version_id": version_id,
                 "status": status, "error": error, "calls": 0, "correction_ids": [],
                 "excluded_ids": data.excluded_ids, "rendered": "",
                 "empty": EMPTY_VERSION})
    return CompileResult(version_id, status, 0, error, output, "")


def _activate(store: Store, scope: str, scope_key: str, version_id: int, kind: str) -> None:
    current = active_version(store, scope, scope_key)
    store.execute("INSERT INTO compiled_memory_events (created_at, scope, scope_key, kind, "
                  "version_id, previous_id) VALUES (?,?,?,?,?,?)",
                  (now(), scope, scope_key, kind, version_id, current["id"] if current else None))


def version(store: Store, version_id: int) -> dict | None:
    rows = store.execute("SELECT * FROM compiled_memory WHERE id=?", (version_id,))
    return dict(rows[0]) if rows else None


def versions(store: Store, scope: str | None = None, scope_key: str | None = None) -> list[dict]:
    where, params = "", ()
    if scope is not None:
        where, params = "WHERE scope=? AND scope_key=?", (scope, scope_key)
    return [dict(r) for r in store.execute(
        f"SELECT * FROM compiled_memory {where} ORDER BY id", params)]


def events(store: Store) -> list[dict]:
    return [dict(r) for r in store.execute("SELECT * FROM compiled_memory_events ORDER BY id")]


def active_version(store: Store, scope: str, scope_key: str) -> dict | None:
    """The scope's active version: the one named by its latest event, or None."""
    rows = store.execute(
        "SELECT v.* FROM compiled_memory_events e JOIN compiled_memory v ON v.id = e.version_id "
        "WHERE e.scope=? AND e.scope_key=? ORDER BY e.id DESC LIMIT 1", (scope, scope_key))
    return dict(rows[0]) if rows else None


def restore(store: Store, version_id: int) -> bool:
    """Make an earlier successful version of its scope active again (a 'restored' event).
    False when there is no such version, it failed or it was superseded (an answer to an
    out-of-date input, K2); True, and nothing recorded, when it is already active."""
    with store.transaction():
        v = version(store, version_id)
        if v is None or v["status"] != "ok":
            return False
        current = active_version(store, v["scope"], v["scope_key"])
        if current is not None and current["id"] == version_id:
            return True
        _activate(store, v["scope"], v["scope_key"], version_id, "restored")
    return True


# ---- the assessing call ----

def no_compiled_message(data_dir: Path, key: str) -> str:
    data = ("" if Path(data_dir).resolve() == default_data_dir().resolve()
            else f"--data \"{data_dir}\" ")
    return (f"no active compiled memory for this project ({key}) or its preset; build it with: "
            f"python -m photocull.memory {data}compile \"{key}\" (raw rules are not used "
            f"instead)")


_SNAPSHOT = """
WITH p(name) AS (SELECT CASE WHEN :given IS NULL
                             THEN (SELECT preset FROM folder_presets WHERE folder=:key)
                             ELSE :given END)
SELECT p.name AS name,
       (SELECT text FROM presets WHERE name=p.name) AS preset_text,
       (SELECT version_id FROM compiled_memory_events WHERE scope='preset' AND scope_key=p.name
        ORDER BY id DESC LIMIT 1) AS preset_version,
       (SELECT version_id FROM compiled_memory_events WHERE scope='project' AND scope_key=:key
        ORDER BY id DESC LIMIT 1) AS project_version
FROM p"""


def _snapshot(store: Store, key: str, preset: str | None) -> dict:
    """The preset in use (preset as in rules.context_for), its text and the active version ids
    of that preset and of the project, read in one statement, so they always belong together
    even while another process changes the store (final review 3, L4). Versions themselves
    never change once stored."""
    row = dict(store.execute(_SNAPSHOT, {"given": preset, "key": key})[0])
    if not row["name"]:
        row["preset_version"] = None
    return row


def has_compiled(store: Store, folder, preset: str | None = None) -> bool:
    """Whether compiled mode has anything to send: an active version of the folder or of the
    preset in use (preset as in compiled_context)."""
    snap = _snapshot(store, folder_key(folder), preset)
    return snap["project_version"] is not None or snap["preset_version"] is not None


def compiled_context(store: Store, folder, preset: str | None = None) -> MemoryContext:
    """Memory for a call in compiled mode: the preset text, then the active compiled text of
    the folder's preset (if it has one), then that of the project. A folder with no version of
    its own gets its preset's version only (Lucas, 2026-12-08, U7): nothing is copied into the
    folder's rules, and compiled_versions lists the preset's version only. Neither
    version: NoCompiledMemory (no fallback to raw rules). preset as in rules.context_for (None:
    the folder's own preset; "": none). The preset, its text and both versions come from one
    read (L4), so the context never mixes two states of the store."""
    key = folder_key(folder)
    snap = _snapshot(store, key, preset)
    if snap["project_version"] is None and snap["preset_version"] is None:
        raise NoCompiledMemory(no_compiled_message(store.data_dir, key))
    name, text = snap["name"], snap["preset_text"] if snap["name"] else None
    chosen = []
    if snap["preset_version"] is not None:
        chosen.append(version(store, snap["preset_version"]))
    chosen.append(version(store, snap["project_version"])
                  if snap["project_version"] is not None
                  else {"id": None, "scope": "project", "scope_key": key, "rendered": ""})
    compiled = [{"id": v["id"], "scope": v["scope"], "scope_key": v["scope_key"],
                 "text": v["rendered"] or ""} for v in chosen]
    return MemoryContext(on=False, preset_name=name if text else None, preset_text=text,
                         compiled=compiled, mode="compiled")
