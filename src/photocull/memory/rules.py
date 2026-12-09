"""Corrections become rules; rules and the preset are added to later model calls.

Baseline version, kept plain on purpose (PROJECT "Memory plan across the project"):
- A correction is the user rating a frame differently from the model's stars, or, once the frame
  has a correction, differently from that latest correction's rating: a change back to the
  model's stars is a change too (Lucas, 2026-12-07). Clearing the rating is a change as well
  (user_stars 0), unless the latest correction already cleared it; it switches off no earlier
  rule (Lucas, 2026-12-07). Its record keeps
  what the model saw and answered, the preset and the rules then in effect, so a later learning
  pass can be built from the records alone.
- A rule belongs to one correction (one rating change). A reason given with a correction makes
  that correction's rule, in the user's words. Scope: the project (the opened folder) or the
  folder's preset. A photo corrected several times can have several active rules, one per change
  (Lucas, 2026-12-07). Editing the reason of the same correction updates its rule in place: same
  rule, new text or scope, version one higher.
- Where a reason applies (T-19 U8, Lucas 2026-12-08): two ticks in the correction bar, this
  folder and the preset, stored with the reason as applies_to 'both' (the default), 'folder'
  or 'preset' in correction_events.scope. Plain memory keeps two rule scopes: both and folder
  only make a project rule (the dropdown's "This folder"), preset only a preset rule. Rows from
  before U8 hold 'project' (read as both) or 'preset' (preset only). The housekeeping compile
  (photocull.memory.housekeeping) reads applies_to for which levels learn from the reason.
  A tick-only change of a saved reason (T-19 U9, Lucas 2026-12-08) is an 'applies_to' event
  without text: the reason keeps its one wording and takes the new tick (set_applies_to).
- A one-off correction ("not this time") keeps the rating and switches the correction's rule off
  (withdrawn). Undoing the one-off switches the same rule on again, with the latest text typed
  for it, saved or still a draft when the one-off was set. Without any text there is no rule.
- Append-only history: every rating that differs is a new correction record and every later step
  (each reason as typed, a tick change, one-off, one-off undone) a new event; nothing is updated
  or merged, so a photo corrected back and forth keeps the whole sequence in the user's words. The same rating
  given again for the same answer is the same correction, not a new one. Only the rules table,
  derived from that history, is changed in place. Stores from before this model may hold rules
  marked 'replaced': they are not active and are left as they are.
- Clear and deleting rules (Lucas, final spec 2026-12-08). Clear is a correction with
  user_stars 0; it switches the photo's earlier rules off (switch_off_rules, a one_off event
  each; each can be switched on again). A Clear of a photo the user rated is recorded even
  without a successful model answer (its model fields are then empty). A rule that is off can
  be deleted (delete_rule): rule
  state 'deleted' plus a 'deleted' event; it is never sent again and cannot be switched on. The
  correction and its events, the reason text included, stay. A new reason given later for the
  same change makes a new rule; so does a draft kept by a later "not this time" when it is
  undone (U10). Stores from the first build of this day may hold rules in state
  'removed' (and an unused removals table): those rules count as off.
- A photo is all files of its frame: history, the latest correction and Clear's switch-off
  look at every file's hash (a RAW rated before its JPEG appeared keeps its history).
- Each correction keeps the rating it replaced (previous_stars, given by the viewer), because
  "Apply model stars" changes ratings without a correction; rows from before keep the chain of
  corrections as their previous rating.
- All active rules of the scope are sent with each later photo, oldest correction first, with one line
  saying the newer rule wins. No cap, no rewriting, no retrieval.
Each change is one SQLite transaction (a caller may wrap several in its own); after it commits,
every write is one line in <data folder>/memory-log/memory-writes.jsonl (kept apart from the run
logs in logs/).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from photocull.store.db import Store, now

APPLIES_TO = ("both", "folder", "preset")
OLD_APPLIES_TO = {"project": "both"}  # correction_events.scope saved before T-19 U8
# the two ticks in words, as the correction bar and `memory corrections` show them (U9)
APPLIES_WORDS = {"both": "folder + preset", "folder": "this folder only",
                 "preset": "the preset only"}


def applies_to_value(value: str | None) -> str:
    """The stored where-it-applies value: both, folder or preset; None is the default (both),
    'project' (rows and callers from before U8) reads as both."""
    value = OLD_APPLIES_TO.get(value, value) if value is not None else "both"
    if value not in APPLIES_TO:
        raise ValueError(f"applies_to must be one of {APPLIES_TO}, got {value!r}")
    return value


def applies_to_words(value: str | None) -> str:
    """A stored where-it-applies value in words, old values included; an unknown value as
    stored."""
    try:
        return APPLIES_WORDS[applies_to_value(value)]
    except ValueError:
        return str(value)


def _rule_scope(applies_to: str | None) -> str:
    """The plain-memory rule scope for a where-it-applies value."""
    return "preset" if applies_to == "preset" else "project"


RULES_HEADER = ("The photographer's rules from earlier corrections, oldest first. "
                "If two rules disagree, follow the newer one.")
WRITES_LOG = "memory-writes.jsonl"


def folder_key(folder) -> str:
    """The project key of a folder: its resolved path, as the store's files table uses."""
    return str(Path(folder).resolve())


@dataclass
class MemoryContext:
    """What memory adds to one model call."""
    on: bool = False
    preset_name: str | None = None
    preset_text: str | None = None
    rules: list[dict] = field(default_factory=list)  # id, text, created_at, scope, version
    # Compiled mode (T-19, photocull.memory.housekeeping): mode 'compiled' and the compiled
    # versions sent (id, scope, scope_key, text); off and on leave both empty.
    mode: str | None = None
    compiled: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        parts = []
        if self.preset_text:
            parts.append(f"Preset ({self.preset_name}): {self.preset_text}")
        if self.rules:
            parts.append(RULES_HEADER + "\n" + "\n".join(
                f"- {r['created_at'][:10]}: {r['text']}" for r in self.rules))
        parts += [c["text"] for c in self.compiled if c["text"]]
        return "\n\n".join(parts)

    @property
    def key(self) -> str:
        """Part of the cache key: empty when nothing is added, so baseline keys are unchanged.
        In compiled mode never empty and never equal to an off/on key."""
        text = self.text
        if self.mode == "compiled":
            return hashlib.sha256(("compiled\n" + text).encode()).hexdigest()[:12]
        return hashlib.sha256(text.encode()).hexdigest()[:12] if text else ""

    @property
    def mode_name(self) -> str:
        return self.mode or ("on" if self.on else "off")

    def compiled_info(self) -> dict:
        """Compiled mode only (empty otherwise, so off/on records stay as they were).
        compiled_versions: [{"scope": "preset" or "project", "id": N}] in the order sent; a
        level with no version is left out (T-19 U8, review W2)."""
        if self.mode != "compiled":
            return {}
        return {"mode": "compiled", "compiled_versions": [
            {"scope": c["scope"], "id": c["id"]} for c in self.compiled if c["id"] is not None]}

    def info(self) -> dict:
        """For the call log and the assessment record."""
        return {"on": self.on, "preset": self.preset_name, "preset_text": self.preset_text,
                "rules_read": [dict(r) for r in self.rules], "key": self.key,
                **self.compiled_info()}


def active_rules(store: Store, folder: str, preset: str | None) -> list[dict]:
    rows = store.execute(
        "SELECT r.id, r.text, r.created_at, r.scope, r.version FROM rules r "
        "JOIN corrections c ON c.id = r.correction_id WHERE r.state='active' AND "
        "((r.scope='project' AND r.scope_key=?) OR (r.scope='preset' AND r.scope_key=?)) "
        "ORDER BY c.created_at, c.id, r.id", (folder, preset or ""))
    return [dict(r) for r in rows]


def context_for(store: Store, folder, *, on: bool, preset: str | None = None) -> MemoryContext:
    """Memory for a call on a photo of this folder. preset None = the folder's own preset."""
    key = folder_key(folder)
    name = preset if preset is not None else store.folder_preset(key)
    text = store.preset_text(name) if name else None
    return MemoryContext(on=on, preset_name=name if text else None, preset_text=text,
                         rules=active_rules(store, key, name) if on else [])


def _log(store: Store, records: list[dict]) -> None:
    """Audit lines, written after the transaction they describe has committed (also when it
    is part of a caller's larger transaction); never for one that rolled back."""
    def write():
        store.memory_log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).isoformat(timespec="milliseconds")
        with (store.memory_log_dir / WRITES_LOG).open("a", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps({"kind": "memory_write", "time": stamp} | record,
                                    ensure_ascii=False) + "\n")
    if records:
        store.after_commit(write)


def _hashes(source_hashes) -> list[str]:
    """One hash or a frame's hashes, as a list."""
    return [source_hashes] if isinstance(source_hashes, str) else list(source_hashes)


def _in(hashes: list[str]) -> str:
    return ", ".join("?" for _ in hashes)


def latest_correction(store: Store, source_hashes) -> dict | None:
    """The newest correction recorded for any of these files (id, user_stars, assessment_id)."""
    hashes = list(source_hashes)
    if not hashes:
        return None
    rows = store.execute(
        f"SELECT id, user_stars, assessment_id FROM corrections WHERE source_hash IN "
        f"({', '.join('?' for _ in hashes)}) ORDER BY id DESC LIMIT 1", tuple(hashes))
    return dict(rows[0]) if rows else None


def photo_history(store: Store, source_hashes) -> list[dict]:
    """Every correction of the photo (one hash, or all files of its frame) with its state (see
    _state), newest first. Each also gets previous_stars: the user's rating before that change,
    or None for the photo's first change from unrated (it started from the model's stars). The
    stored previous rating is used; rows from before it was stored take the previous
    correction's rating."""
    hashes = _hashes(source_hashes)
    rows = [dict(r) for r in store.execute(
        f"SELECT * FROM corrections WHERE source_hash IN ({_in(hashes)}) ORDER BY id",
        tuple(hashes))]
    previous = None
    for row in rows:
        stored = row.get("previous_stars")
        if stored is None:
            row["previous_stars"] = None if previous is None else previous["user_stars"]
        elif stored == 0 and previous is None:
            row["previous_stars"] = None  # unrated, never changed before: the model's stars
        previous = row
    return [_state(store, r) for r in reversed(rows)]


def _switch_off_all(store: Store, source_hashes, keep: int | None, logs: list[dict],
                    action: str) -> tuple[list[int], list[int]]:
    """Inside a transaction: switch off every active rule of the photo (all files of its frame)
    except that of the correction keep, each with a one_off event (the same step as a line's
    switch). Returns (correction IDs, rule IDs) switched off."""
    hashes = _hashes(source_hashes)
    rows = store.execute(
        "SELECT r.id, r.correction_id FROM rules r JOIN corrections c ON c.id = r.correction_id "
        f"WHERE c.source_hash IN ({_in(hashes)}) AND r.state='active' ORDER BY r.correction_id",
        tuple(hashes))
    stamp = now()
    corrections, rules = [], []
    for row in rows:
        if row["correction_id"] == keep:
            continue
        store.execute("UPDATE rules SET state='withdrawn', changed_at=? WHERE id=?",
                      (stamp, row["id"]))
        event = _event(store, row["correction_id"], "one_off", rule_id=row["id"])
        logs.append({"action": "rule_withdrawn", "by": action, "rule_id": row["id"],
                     "correction_id": row["correction_id"], "event_id": event})
        corrections.append(row["correction_id"])
        rules.append(row["id"])
    return corrections, rules


def switch_off_rules(store: Store, source_hashes, keep: int | None = None) -> list[int]:
    """Clear: the photo's earlier rules (any file of its frame) are switched off, all but
    correction keep's. Each can be switched on again from its history line. Returns the
    corrections switched off."""
    logs: list[dict] = []
    with store.transaction():
        corrections, _ = _switch_off_all(store, source_hashes, keep, logs, "clear")
    _log(store, logs)
    return corrections


def delete_rule(store: Store, correction_id: int) -> bool:
    """Delete the change's rule while it is off: rule state 'deleted' and a 'deleted' event.
    It is never sent again and the viewer no longer lists the change; the reason text stays in
    the events. Returns False (nothing done) when the change is not off."""
    logs: list[dict] = []
    with store.transaction():
        rows = store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))
        if not rows:
            return False
        corr = _state(store, dict(rows[0]))
        if corr["state"] != "off":
            return False
        if corr["rule_id"] is not None:
            store.execute("UPDATE rules SET state='deleted', changed_at=? WHERE id=?",
                          (now(), corr["rule_id"]))
        event = _event(store, correction_id, "deleted", rule_id=corr["rule_id"])
        logs.append({"action": "rule_deleted", "rule_id": corr["rule_id"],
                     "correction_id": correction_id, "event_id": event})
    _log(store, logs)
    return True


def record_correction(store: Store, *, source_hash: str, folder, file: str, user_stars: int,
                      assessment_id: int | None = None, previous: int | None = None,
                      frame_hashes=None) -> int | None:
    """Record the user's rating as a correction when it differs from the model's stars, or
    when the photo already has a correction and the rating is a change (back to the model's
    stars too).

    assessment_id: the answer the user was shown (the viewer passes it); without one, the
    file's latest answer. previous: the user's rating just before (0 unrated), as the viewer
    shows it; it is stored with the correction. With it, a rating equal to it is no change, and
    any other rating is one (a Clear after "Apply model stars" too). Without it (older callers)
    the latest correction's rating stands for it. frame_hashes: all files of the photo's frame
    (source_hash among them), for its latest correction; default source_hash alone.

    user_stars 0 (Clear) is a change like any other: the model gives 1-5. A Clear of a rated
    photo (previous given, not 0) is recorded even without a successful answer, with empty
    model fields. Returns the correction ID, or None when nothing is recorded: no successful
    answer, or the rating agrees with the model and nothing was changed before. The same rating
    again (no change) returns the existing correction instead of adding one."""
    if assessment_id is not None:
        answer = store.assessment(assessment_id)
    else:
        answer = store.latest_assessment([source_hash])
    if answer is not None and answer["status"] != "ok":
        answer = None
    if answer is None and not (user_stars == 0 and previous):
        return None
    sent = json.loads(answer["memory"]) if answer and answer["memory"] else {}
    key = folder_key(folder)
    hashes = _hashes(frame_hashes) if frame_hashes else [source_hash]
    with store.transaction():
        latest = latest_correction(store, hashes)
        same = latest is not None and latest["user_stars"] == user_stars
        if previous is not None:
            if user_stars == previous:  # no change
                return latest["id"] if same else None
        else:
            if same and (user_stars == 0 or latest["assessment_id"] == answer["id"]):
                return latest["id"]  # the same rating again, or cleared already
        if answer is not None and answer["stars"] == user_stars and (latest is None or same):
            return None  # agrees with the model, and is no change from the last correction
        preset = store.folder_preset(key)
        preview_sha = sent.get("preview_sha")
        if preview_sha is None and answer is not None:  # answers from before it was kept
            preview = store.preview(source_hash, answer["preview_key"])
            preview_sha = preview["sha256"] if preview else None
        model = dict(answer) if answer is not None else {}
        fields = {
            "created_at": now(), "source_hash": source_hash, "folder": key, "file": file,
            "assessment_id": model.get("id"), "preview_sha": preview_sha,
            "model_score": model.get("score"), "model_stars": model.get("stars"),
            "model_reason": model.get("reason"), "run_id": model.get("run_id"),
            "prompt_sha": model.get("prompt_sha"), "memory": model.get("memory"),
            "preset_name": preset, "preset_text": store.preset_text(preset) if preset else None,
            "user_stars": user_stars, "previous_stars": previous,
        }
        names = ", ".join(fields)
        correction_id = store.execute(f"INSERT INTO corrections ({names}) VALUES "
                                      f"({', '.join('?' for _ in fields)}) RETURNING id",
                                      tuple(fields.values()))[0]["id"]
        # which photo this is, as its files are now (final review 3, L3): read only by
        # housekeeping; the correction row and its log line stay as in plain memory
        store.execute("INSERT INTO correction_frames (correction_id, hashes) VALUES (?, ?)",
                      (correction_id, json.dumps(list(dict.fromkeys([*hashes, source_hash])))))
        _log(store, [{"action": "correction", "correction_id": correction_id} | fields])
    return correction_id


def events(store: Store, correction_id: int) -> list[dict]:
    rows = store.execute("SELECT * FROM correction_events WHERE correction_id=? ORDER BY id",
                         (correction_id,))
    return [dict(r) for r in rows]


def _event(store: Store, correction_id: int, kind: str, text: str | None = None,
           scope: str | None = None, rule_id: int | None = None) -> int:
    return store.execute(
        "INSERT INTO correction_events (created_at, correction_id, kind, text, scope, rule_id) "
        "VALUES (?,?,?,?,?,?) RETURNING id",
        (now(), correction_id, kind, text, scope, rule_id))[0]["id"]


def _rule_of(store: Store, correction_id: int) -> dict | None:
    """The correction's rule (active, or off: 'withdrawn', or 'removed' in stores from the first
    build of 2026-12-07); rules marked 'replaced' by the older model or 'deleted' are not
    counted."""
    rows = store.execute("SELECT * FROM rules WHERE correction_id=? AND state IN "
                         "('active', 'withdrawn', 'removed') ORDER BY id DESC LIMIT 1",
                         (correction_id,))
    return dict(rows[0]) if rows else None


def _state(store: Store, corr: dict) -> dict:
    """Adds the current state derived from the events and the rule: one_off, rule_id,
    rule_state, rule_version, text (the rule's text, else the latest text typed), reason (text,
    None while one-off), scope (the rule scope: 'project' or 'preset'), applies_to ('both',
    'folder', 'preset'; None without any text; see the module text), and state: 'active',
    'off' (one-off), 'deleted' (text and reason None from then on, until a new reason or a one-off) or ''
    (no rule)."""
    corr["events"] = events(store, corr["id"])
    corr["one_off"], text, scope, deleted = 0, None, None, False
    applies, reopened = None, False
    # The rule's own text and tick, as the events made them (final review 3, L1): a reason or
    # a tick change sets both; an undo whose latest text differs from the rule's text gives the
    # rule that text with its tick (the draft won); a draft alone changes neither.
    rule_text, rule_applies = None, None
    for e in corr["events"]:
        if e["kind"] == "deleted":  # the rule is gone: no longer "not this time" either
            corr["one_off"], deleted = 0, True
            rule_text = rule_applies = None
        elif e["kind"] == "reason":
            corr["one_off"], text, scope, deleted = 0, e["text"], e["scope"], False
            applies = rule_applies = e["scope"]
            rule_text = e["text"]
        elif e["kind"] == "one_off":
            corr["one_off"] = 1
            if deleted:  # "not this time" after a delete opens the change again (U10)
                text, scope, applies, deleted, reopened = None, None, None, False, True
            if e["text"]:
                text, scope = e["text"], e["scope"]
                applies = e["scope"]
        elif e["kind"] == "one_off_cleared":
            corr["one_off"] = 0
            if reopened and not text:  # undone with nothing typed: deleted as before
                deleted = True
            elif text and text != rule_text:
                rule_text, rule_applies = text, applies
            reopened = False
        elif e["kind"] == "applies_to":  # a tick-only change of the saved reason (U9)
            applies = rule_applies = e["scope"]
    rule = _rule_of(store, corr["id"])
    corr["rule_id"] = rule["id"] if rule else None
    corr["rule_state"] = rule["state"] if rule else None
    corr["rule_version"] = rule["version"] if rule else None
    if rule and not (corr["one_off"] and text != rule["text"]):
        # The rule keeps its own text, so it keeps its own tick, as main keeps the rule's
        # scope: a draft equal to the rule's text does not bring its tick along (L1).
        text, scope = rule["text"], rule["scope"]
        applies = rule_applies if rule_text == rule["text"] else None
        if applies is None:  # no event names it (not written by this app)
            applies = "preset" if scope == "preset" else "both"
    applies = OLD_APPLIES_TO.get(applies, applies) if text else None
    corr["text"], corr["applies_to"] = text, applies
    corr["scope"] = scope if scope in (None, "project", "preset") else _rule_scope(applies)
    corr["reason"] = None if corr["one_off"] else text
    corr["state"] = ("off" if corr["one_off"] or (rule and rule["state"] == "removed") else
                     "active" if rule and rule["state"] == "active" else "")
    if deleted:
        corr["text"] = corr["reason"] = corr["scope"] = corr["applies_to"] = None
        corr["state"] = "deleted"
    return corr


def correction(store: Store, correction_id: int, hashes=None) -> dict | None:
    """The correction record, its events in order and its current state (see _state), plus
    history: every correction of the same photo (photo_history), newest first. hashes: all
    files of the photo's frame; default the correction's own file."""
    rows = store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))
    if not rows:
        return None
    corr = _state(store, dict(rows[0]))
    corr["history"] = photo_history(store, hashes or corr["source_hash"])
    return corr


def mark_one_off(store: Store, correction_id: int, draft: str | None = None,
                 scope: str | None = None) -> None:
    """Not this time: the rating stays; the correction's rule, if any, is switched off and no
    longer sent. draft: text typed but not saved yet; it is kept as the one-off event's text and
    becomes the rule's text if the one-off is undone. scope: where the draft applies (see
    applies_to_value). A draft is compared with the saved text exactly, as in T-8 (U11, K1):
    the saved reason with a space added is a draft, kept as typed, so plain memory sends what
    main sends. Without a new draft, a scope other than the saved tick (a tick that waited in
    the bar beside the active saved reason) is kept as an 'applies_to' event and used if the
    one-off is undone (T-19 U10, review Y2); None leaves the tick as saved. While the change is
    already off (one-off on) no such tick is kept: the bar greys the ticks then, and undo gives
    the rule main gives (final review 3, L1)."""
    logs: list[dict] = []
    with store.transaction():
        corr = _state(store, _record(store, correction_id))
        if draft is not None and (not draft.strip() or draft == corr["text"]):
            draft = None  # nothing typed, or only the saved reason shown in the field
        if (draft is None and scope is not None and corr["state"] == "active"
                and applies_to_value(scope) != corr["applies_to"]):
            event = _event(store, correction_id, "applies_to", None, applies_to_value(scope),
                           corr["rule_id"])
            logs.append({"action": "applies_to", "correction_id": correction_id,
                         "event_id": event, "scope": applies_to_value(scope),
                         "rule_id": corr["rule_id"]})
        if corr["rule_state"] == "active":
            store.execute("UPDATE rules SET state='withdrawn', changed_at=? WHERE id=?",
                          (now(), corr["rule_id"]))
            logs.append({"action": "rule_withdrawn", "rule_id": corr["rule_id"],
                         "correction_id": correction_id})
        event = _event(store, correction_id, "one_off", draft,
                       applies_to_value(scope) if draft else None,
                       corr["rule_id"])
        logs.append({"action": "one_off", "correction_id": correction_id, "event_id": event,
                     "draft": draft})
    _log(store, logs)


def clear_one_off(store: Store, correction_id: int) -> int | None:
    """Undo "not this time": the correction's rule is switched on again with the latest text
    given for it (saved, or the draft kept by the one-off); without any text nothing is made.
    Returns the rule's ID, or None."""
    logs: list[dict] = []
    with store.transaction():
        corr = _state(store, _record(store, correction_id))
        if corr["state"] != "off":
            return None
        rule_id = None
        if corr["text"]:
            rule_id = _set_rule(store, corr, corr["text"], corr["applies_to"], logs)
        event = _event(store, correction_id, "one_off_cleared", rule_id=rule_id)
        logs.append({"action": "one_off_cleared", "correction_id": correction_id,
                     "event_id": event, "rule_id": rule_id})
    _log(store, logs)
    return rule_id


def add_reason(store: Store, correction_id: int, reason: str, *,
               scope: str = "both") -> int | None:
    """Keep the reason exactly as typed (a new event) and make it the correction's rule: a new
    rule the first time, else the same rule updated in place. Returns the rule ID.

    scope: where the reason applies, 'both' (default), 'folder' or 'preset' ('project', the
    name before T-19 U8, means both); it is stored with the reason event. Preset only makes a
    preset rule, using the preset the folder had at the correction (without one the rule is a
    project rule); both and folder only make a project rule. Exactly the saved reason given
    again with another tick is a tick-only change: see set_applies_to (no second wording,
    U9). Any other text, the saved reason with spaces added included, is a reason event as
    typed and becomes the rule's text, as in T-8 (U11, K1: plain memory sends what main
    sends; only the housekeeping input reads wordings equal after trimming as one). On a
    rule that is off (one-off, or 'removed') the text is a new reason event as in T-8; the
    bar does not call it then (box greyed)."""
    if not reason.strip():
        return None
    scope = applies_to_value(scope)
    logs: list[dict] = []
    with store.transaction():
        rows = store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))
        if not rows:
            return None
        rule_id = _add_reason(store, _state(store, dict(rows[0])), reason, scope, logs)
    _log(store, logs)
    return rule_id


def _add_reason(store: Store, corr: dict, reason: str, scope: str, logs: list[dict]) -> int:
    """Inside a transaction: add_reason for the correction's current state corr."""
    if (corr["state"] == "active" and reason == corr["reason"]
            and scope != corr["applies_to"]):
        kind, text, reason = "applies_to", None, corr["reason"]  # another tick (review X3)
    else:
        kind, text = "reason", reason
    rule_id = _set_rule(store, corr, reason, scope, logs)
    logs[-1]["event_id"] = _event(store, corr["id"], kind, text, scope, rule_id)
    return rule_id


def set_applies_to(store: Store, correction_id: int, scope: str) -> int | None:
    """A tick-only change (T-19 U9; Lucas 2026-12-08: "edit the one in already"): the saved
    reason now applies where scope says ('both', 'folder' or 'preset'). Written as an
    'applies_to' event without text, so the reason is not repeated as another wording (the
    housekeeping input lists each wording once, with the current tick); the rule is updated
    as a re-save under the old dropdown was (version one higher only when the rule scope
    changes). Nothing is written without an active saved reason ("not this time" on, no
    reason, deleted) or when the tick is already so. Returns the rule ID, or None."""
    scope = applies_to_value(scope)
    logs: list[dict] = []
    with store.transaction():
        rows = store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))
        if not rows:
            return None
        corr = _state(store, dict(rows[0]))
        if corr["state"] != "active" or not corr["reason"]:
            return None
        if scope == corr["applies_to"]:
            return corr["rule_id"]
        rule_id = _add_reason(store, corr, corr["reason"], scope, logs)
    _log(store, logs)
    return rule_id


def _record(store: Store, correction_id: int) -> dict:
    return dict(store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))[0])


def _set_rule(store: Store, corr: dict, text: str, scope: str | None,
              logs: list[dict]) -> int:
    """Make the correction's rule active with this text and scope: insert it the first time,
    else update it in place (version one higher when the text or scope changes). scope: a
    where-it-applies value or a rule scope; only preset makes a preset rule."""
    if _rule_scope(scope) == "preset" and corr["preset_name"]:
        scope_key = corr["preset_name"]
    else:
        scope, scope_key = "project", corr["folder"]
    rule = _rule_of(store, corr["id"])
    if rule is None:
        rule_id = store.execute(
            "INSERT INTO rules (created_at, text, scope, scope_key, correction_id, source_hash, "
            "version, state) VALUES (?,?,?,?,?,?,1, 'active') RETURNING id",
            (now(), text, scope, scope_key, corr["id"], corr["source_hash"]))[0]["id"]
        logs.append({"action": "rule_added", "rule_id": rule_id, "correction_id": corr["id"],
                     "text": text, "scope": scope, "scope_key": scope_key, "version": 1})
        return rule_id
    changed = (text, scope, scope_key) != (rule["text"], rule["scope"], rule["scope_key"])
    version = rule["version"] + 1 if changed else rule["version"]
    store.execute("UPDATE rules SET text=?, scope=?, scope_key=?, version=?, state='active', "
                  "changed_at=? WHERE id=?", (text, scope, scope_key, version, now(), rule["id"]))
    logs.append({"action": "rule_updated", "rule_id": rule["id"], "correction_id": corr["id"],
                 "text": text, "scope": scope, "scope_key": scope_key, "version": version,
                 "was": rule["state"]})
    return rule["id"]
