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
- A one-off correction ("not this time") keeps the rating and switches the correction's rule off
  (withdrawn). Undoing the one-off switches the same rule on again, with the latest text typed
  for it, saved or still a draft when the one-off was set. Without any text there is no rule.
- Append-only history: every rating that differs is a new correction record and every later step
  (each reason as typed, one-off, one-off undone) a new event; nothing is updated or merged, so a
  photo corrected back and forth keeps the whole sequence in the user's words. The same rating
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
  same change makes a new rule. Stores from the first build of this day may hold rules in state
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

    @property
    def text(self) -> str:
        parts = []
        if self.preset_text:
            parts.append(f"Preset ({self.preset_name}): {self.preset_text}")
        if self.rules:
            parts.append(RULES_HEADER + "\n" + "\n".join(
                f"- {r['created_at'][:10]}: {r['text']}" for r in self.rules))
        return "\n\n".join(parts)

    @property
    def key(self) -> str:
        """Part of the cache key: empty when nothing is added, so baseline keys are unchanged."""
        text = self.text
        return hashlib.sha256(text.encode()).hexdigest()[:12] if text else ""

    def info(self) -> dict:
        """For the call log and the assessment record."""
        return {"on": self.on, "preset": self.preset_name, "preset_text": self.preset_text,
                "rules_read": [dict(r) for r in self.rules], "key": self.key}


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
    None while one-off), scope, and state: 'active', 'off' (one-off), 'deleted' (text and
    reason None from then on, until a new reason) or '' (no rule)."""
    corr["events"] = events(store, corr["id"])
    corr["one_off"], text, scope, deleted = 0, None, None, False
    for e in corr["events"]:
        if e["kind"] == "deleted":  # the rule is gone: no longer "not this time" either
            corr["one_off"], deleted = 0, True
        elif e["kind"] == "reason":
            corr["one_off"], text, scope, deleted = 0, e["text"], e["scope"], False
        elif e["kind"] == "one_off":
            corr["one_off"] = 1
            if e["text"]:
                text, scope = e["text"], e["scope"]
        elif e["kind"] == "one_off_cleared":
            corr["one_off"] = 0
    rule = _rule_of(store, corr["id"])
    corr["rule_id"] = rule["id"] if rule else None
    corr["rule_state"] = rule["state"] if rule else None
    corr["rule_version"] = rule["version"] if rule else None
    if rule and not (corr["one_off"] and text != rule["text"]):
        text, scope = rule["text"], rule["scope"]
    corr["text"], corr["scope"] = text, scope
    corr["reason"] = None if corr["one_off"] else text
    corr["state"] = ("off" if corr["one_off"] or (rule and rule["state"] == "removed") else
                     "active" if rule and rule["state"] == "active" else "")
    if deleted:
        corr["text"] = corr["reason"] = corr["scope"] = None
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
    becomes the rule's text if the one-off is undone."""
    logs: list[dict] = []
    with store.transaction():
        corr = _state(store, _record(store, correction_id))
        if draft is not None and (not draft.strip() or draft == corr["text"]):
            draft = None  # nothing typed, or only the saved reason shown in the field
        if corr["rule_state"] == "active":
            store.execute("UPDATE rules SET state='withdrawn', changed_at=? WHERE id=?",
                          (now(), corr["rule_id"]))
            logs.append({"action": "rule_withdrawn", "rule_id": corr["rule_id"],
                         "correction_id": correction_id})
        event = _event(store, correction_id, "one_off", draft, scope if draft else None,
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
            rule_id = _set_rule(store, corr, corr["text"], corr["scope"] or "project", logs)
        event = _event(store, correction_id, "one_off_cleared", rule_id=rule_id)
        logs.append({"action": "one_off_cleared", "correction_id": correction_id,
                     "event_id": event, "rule_id": rule_id})
    _log(store, logs)
    return rule_id


def add_reason(store: Store, correction_id: int, reason: str, *,
               scope: str = "project") -> int | None:
    """Keep the reason exactly as typed (a new event) and make it the correction's rule: a new
    rule the first time, else the same rule updated in place. Returns the rule ID.

    scope 'preset' uses the preset the folder had at the correction; without one the rule is
    a project rule."""
    if not reason.strip():
        return None
    logs: list[dict] = []
    with store.transaction():
        rows = store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))
        if not rows:
            return None
        corr = _state(store, dict(rows[0]))
        rule_id = _set_rule(store, corr, reason, scope, logs)
        event = _event(store, correction_id, "reason", reason, scope, rule_id)
        logs[-1]["event_id"] = event
    _log(store, logs)
    return rule_id


def _record(store: Store, correction_id: int) -> dict:
    return dict(store.execute("SELECT * FROM corrections WHERE id=?", (correction_id,))[0])


def _set_rule(store: Store, corr: dict, text: str, scope: str, logs: list[dict]) -> int:
    """Make the correction's rule active with this text and scope: insert it the first time,
    else update it in place (version one higher when the text or scope changes)."""
    if scope == "preset" and corr["preset_name"]:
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
