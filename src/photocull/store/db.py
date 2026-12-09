"""The app's SQLite store: file identities, previews, ratings seen, model assessments, memory.

One central database in the app data folder (never inside code/ or a photo folder).
Photograph files are found again by content hash (store.identity), so moved or renamed
folders keep their previews and assessments. Ratings themselves live in the photographs'
XMP; the ratings table only mirrors what was read or set, with its source.

Data folder: PHOTOCULL_DATA if set, else %LOCALAPPDATA%\\photocull on Windows or
~/.local/share/photocull elsewhere.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

SCHEMA_VERSION = 5  # 3: rule state 'deleted' and 'deleted' events; 4: corrections.previous_stars;
# 5: assessments.image_kind and instruction_text

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    folder TEXT NOT NULL,
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    kind TEXT NOT NULL,              -- 'jpeg' or 'raw'
    content_hash TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    PRIMARY KEY (folder, name)
);
CREATE INDEX IF NOT EXISTS files_hash ON files (content_hash);

CREATE TABLE IF NOT EXISTS previews (
    source_hash TEXT NOT NULL,       -- content hash of the file the preview was made from
    preview_key TEXT NOT NULL,       -- imaging.prepare.settings_key of the settings used
    settings TEXT NOT NULL,          -- the settings as JSON
    source TEXT NOT NULL,            -- 'jpeg' or 'raw-embedded'
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,            -- hash of the preview bytes (what the model saw)
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (source_hash, preview_key)
);

CREATE TABLE IF NOT EXISTS ratings (
    source_hash TEXT PRIMARY KEY,    -- the frame's preview source file
    rating INTEGER NOT NULL,         -- -1 rejected, 0 unrated, 1..5; the user's, never the model's
    origin TEXT NOT NULL,            -- 'file' (read at import) or 'app' (set in the viewer)
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY,
    source_hash TEXT NOT NULL,
    cache_key TEXT NOT NULL,         -- source, preview settings, prompt, backend and model
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    backend TEXT NOT NULL,
    model TEXT NOT NULL,
    served_model TEXT,
    prompt_sha TEXT NOT NULL,
    preview_key TEXT NOT NULL,
    preview_source TEXT NOT NULL,    -- 'jpeg' or 'raw-embedded'
    status TEXT NOT NULL,            -- 'ok', 'failed' or 'refused' (not a photograph: no stars)
    score INTEGER,
    stars INTEGER,
    reason TEXT,
    uncertain INTEGER,
    detail_request TEXT,             -- JSON, or NULL
    error TEXT,
    calls INTEGER NOT NULL,          -- model calls made for this answer (retries and detail included)
    log_path TEXT NOT NULL,          -- the JSONL call log holding every call's full text
    memory TEXT,                     -- JSON: memory on/off, preset, rule ids sent (NULL before T-8)
    image_kind TEXT,                 -- 'photograph', 'not_photograph' or 'unsure'; NULL before v5
    instruction_text INTEGER         -- 1 when text in the image addresses the rater; NULL before v5
);
CREATE INDEX IF NOT EXISTS assessments_source ON assessments (source_hash);
CREATE INDEX IF NOT EXISTS assessments_cache ON assessments (cache_key);

-- Memory (T-8). A correction is the user rating a frame differently from the model's stars.
-- It keeps everything a later learning pass needs. Corrections and their events are only ever
-- inserted, never updated or deleted (Lucas, 2026-12-07). A reason makes the correction's rule.
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    folder TEXT NOT NULL,            -- the project: the opened folder, resolved
    file TEXT NOT NULL,              -- frame name without extension
    assessment_id INTEGER,           -- the model answer that was corrected
    preview_sha TEXT,                -- what the model saw
    model_score INTEGER,
    model_stars INTEGER,
    model_reason TEXT,
    run_id TEXT,
    prompt_sha TEXT,
    memory TEXT,                     -- JSON from that assessment: preset and rule ids in effect
    preset_name TEXT,                -- preset of the folder when corrected
    preset_text TEXT,
    user_stars INTEGER NOT NULL,
    previous_stars INTEGER           -- the user's rating just before this change (0 unrated);
                                     -- NULL in stores before version 4
);
CREATE INDEX IF NOT EXISTS corrections_source ON corrections (source_hash);

-- Append-only, like corrections: what the user did with a correction afterwards, in order.
-- A reason is kept exactly as typed, also when a later one-off withdraws it.
CREATE TABLE IF NOT EXISTS correction_events (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    correction_id INTEGER NOT NULL,
    kind TEXT NOT NULL,              -- 'reason', 'applies_to' (a tick change), 'one_off',
                                     -- 'one_off_cleared' or 'deleted'
    text TEXT,                       -- the reason as typed; for 'one_off' an unsaved draft
    scope TEXT,                      -- scope of the reason or draft
    rule_id INTEGER                  -- the correction's rule this step made, changed or switched
);
CREATE INDEX IF NOT EXISTS correction_events_corr ON correction_events (correction_id);

-- The database itself refuses changes to the history, whatever code runs against it. An
-- INSERT OR REPLACE deletes the old row first: with recursive_triggers on (set on every
-- connection) the delete trigger refuses that too.
CREATE TRIGGER IF NOT EXISTS corrections_no_update BEFORE UPDATE ON corrections
BEGIN SELECT RAISE(ABORT, 'corrections are append-only'); END;
CREATE TRIGGER IF NOT EXISTS corrections_no_delete BEFORE DELETE ON corrections
BEGIN SELECT RAISE(ABORT, 'corrections are append-only'); END;
CREATE TRIGGER IF NOT EXISTS correction_events_no_update BEFORE UPDATE ON correction_events
BEGIN SELECT RAISE(ABORT, 'correction events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS correction_events_no_delete BEFORE DELETE ON correction_events
BEGIN SELECT RAISE(ABORT, 'correction events are append-only'); END;

CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    text TEXT NOT NULL,              -- the user's latest reason for the correction, as typed
    scope TEXT NOT NULL,             -- 'project' or 'preset'
    scope_key TEXT NOT NULL,         -- folder (project) or preset name
    correction_id INTEGER NOT NULL,  -- one rule per correction (rating change)
    source_hash TEXT NOT NULL,       -- photo the rule came from
    version INTEGER NOT NULL,        -- 1, plus one for each change of its text or scope
    replaces INTEGER,                -- stores before 2026-12-07 only: older rule it replaced
    state TEXT NOT NULL,             -- 'active', 'withdrawn' (off) or 'deleted' (never sent
                                     -- again); older stores: 'replaced', and 'removed' (off) with
                                     -- an unused removals table from a build of 2026-12-07
    changed_at TEXT
);
CREATE INDEX IF NOT EXISTS rules_scope ON rules (scope, scope_key, state);

-- Memory housekeeping (T-19, experimental, photocull.memory.housekeeping): compiled versions
-- per scope. Both tables are append-only; the active version of a scope is the one named by its
-- latest event. Added without a schema version change: new tables only, nothing else changes.
CREATE TABLE IF NOT EXISTS compiled_memory (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    scope TEXT NOT NULL,             -- 'project' or 'preset'
    scope_key TEXT NOT NULL,         -- folder (project) or preset name
    status TEXT NOT NULL,            -- 'ok', 'failed' or 'superseded' (both kept, never active)
    input TEXT NOT NULL,             -- the user text sent (the system text is fixed by prompt_sha)
    raw_answers TEXT NOT NULL,       -- JSON list: every raw answer, the retry's included
    output TEXT,                     -- JSON: the validated rules, notes and changes
    rendered TEXT,                   -- the text the assessing model gets, made by app code
    correction_ids TEXT NOT NULL,    -- JSON list: corrections in the input
    excluded_ids TEXT NOT NULL,      -- JSON list: left out (rule switched off or deleted)
    backend TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_sha TEXT NOT NULL,        -- housekeeping prompt version
    calls INTEGER NOT NULL,
    error TEXT,
    log_path TEXT NOT NULL           -- memory-log/housekeeping-calls.jsonl
);
CREATE TABLE IF NOT EXISTS compiled_memory_events (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    scope TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    kind TEXT NOT NULL,              -- 'compiled' (a new version made active) or 'restored'
    version_id INTEGER NOT NULL,     -- active from this event on
    previous_id INTEGER              -- active before it, if any
);
CREATE INDEX IF NOT EXISTS compiled_memory_events_scope
    ON compiled_memory_events (scope, scope_key);
CREATE TRIGGER IF NOT EXISTS compiled_memory_no_update BEFORE UPDATE ON compiled_memory
BEGIN SELECT RAISE(ABORT, 'compiled memory is append-only'); END;
CREATE TRIGGER IF NOT EXISTS compiled_memory_no_delete BEFORE DELETE ON compiled_memory
BEGIN SELECT RAISE(ABORT, 'compiled memory is append-only'); END;
CREATE TRIGGER IF NOT EXISTS compiled_memory_events_no_update BEFORE UPDATE
    ON compiled_memory_events
BEGIN SELECT RAISE(ABORT, 'compiled memory events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS compiled_memory_events_no_delete BEFORE DELETE
    ON compiled_memory_events
BEGIN SELECT RAISE(ABORT, 'compiled memory events are append-only'); END;

-- The photo a correction is about (T-19, final review 3, L3): the content hashes of all files
-- of its frame when the correction was made (as the caller gives them; the viewer puts the
-- preview source first; the corrected file's hash is always among them). Read only by
-- housekeeping to group a photo's corrections; corrections made before it have no row. A new
-- table, so plain memory and the corrections rows stay as they were; append-only.
CREATE TABLE IF NOT EXISTS correction_frames (
    correction_id INTEGER PRIMARY KEY,
    hashes TEXT NOT NULL             -- JSON list of content hashes
);
CREATE TRIGGER IF NOT EXISTS correction_frames_no_update BEFORE UPDATE ON correction_frames
BEGIN SELECT RAISE(ABORT, 'correction frames are append-only'); END;
CREATE TRIGGER IF NOT EXISTS correction_frames_no_delete BEFORE DELETE ON correction_frames
BEGIN SELECT RAISE(ABORT, 'correction frames are append-only'); END;

CREATE TABLE IF NOT EXISTS presets (
    name TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS folder_presets (
    folder TEXT PRIMARY KEY,
    preset TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_data_dir() -> Path:
    env = os.environ.get("PHOTOCULL_DATA")
    if env:
        return Path(env)
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "photocull"
    return Path.home() / ".local" / "share" / "photocull"


class Store:
    """Thin access layer over the SQLite file. Safe to share between threads."""

    def __init__(self, data_dir: Path | None = None, read_only: bool = False):
        """read_only (T-19 U11, K5): open an existing store only to look, without creating
        the folder, running the schema step or writing anything; reads of tables the store
        does not have, or a missing store file, raise sqlite3.OperationalError."""
        self.data_dir = Path(data_dir) if data_dir else default_data_dir()
        self.preview_dir = self.data_dir / "previews"
        self.log_dir = self.data_dir / "logs"
        self.memory_log_dir = self.data_dir / "memory-log"  # not logs/: those are run logs only
        self._lock = threading.RLock()
        self._in_transaction = 0  # only read or changed while holding the lock
        self._after_commit: list = []  # callables run once the open transaction has committed
        if read_only:
            # mode=ro, so SQLite writes nothing at all, not even crash recovery (a hot journal
            # is refused, which reads as "no"). The URI is built by hand: Path.as_uri() puts a
            # network host (\\server\share) in the authority, which SQLite refuses; four slashes
            # keep it in the path. Spaces, # and ? are percent-encoded.
            path = (self.data_dir / "photocull.sqlite3").resolve()
            if not path.is_file():
                raise sqlite3.OperationalError(f"no store at {path}")
            posix = path.as_posix()
            uri = ("file:" + ("//" if posix.startswith("//") else "/")
                   + quote(posix, safe="/:") + "?mode=ro")
            self._db = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.data_dir / "photocull.sqlite3", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA recursive_triggers = ON")  # see the append-only triggers
        with self._db:
            self._db.executescript(_SCHEMA)
            columns = {r[1] for r in self._db.execute("PRAGMA table_info(assessments)")}
            if "memory" not in columns:  # store made before T-8
                self._db.execute("ALTER TABLE assessments ADD COLUMN memory TEXT")
            if "image_kind" not in columns:  # store made before version 5: NULL = photograph
                self._db.execute("ALTER TABLE assessments ADD COLUMN image_kind TEXT")
            if "instruction_text" not in columns:  # NULL = no instruction text
                self._db.execute("ALTER TABLE assessments ADD COLUMN instruction_text INTEGER")
            columns = {r[1] for r in self._db.execute("PRAGMA table_info(corrections)")}
            if "previous_stars" not in columns:  # store made before version 4
                self._db.execute("ALTER TABLE corrections ADD COLUMN previous_stars INTEGER")
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self._db.close()

    def execute(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            if self._in_transaction:  # part of the open transaction; committed at its end
                return self._db.execute(sql, params).fetchall()
            with self._db:
                return self._db.execute(sql, params).fetchall()

    @contextmanager
    def transaction(self):
        """One SQLite transaction holding the store lock: every execute inside it commits
        together at the end, or not at all. Nested use joins the outer transaction."""
        with self._lock:
            if self._in_transaction:
                self._in_transaction += 1
                try:
                    yield self._db
                finally:
                    self._in_transaction -= 1
                return
            self._in_transaction = 1
            self._after_commit = []
            try:
                with self._db:
                    self._db.execute("BEGIN IMMEDIATE")
                    yield self._db
            except BaseException:
                self._after_commit = []  # rolled back: what it would have logged is dropped
                raise
            finally:
                self._in_transaction = 0
            done, self._after_commit = self._after_commit, []
            for action in done:
                action()

    def after_commit(self, action) -> None:
        """Run action once the open transaction has committed (never if it rolls back);
        outside a transaction, at once. Used for audit logs, so they list only what was kept."""
        with self._lock:
            if self._in_transaction:
                self._after_commit.append(action)
                return
        action()

    # ---- files ----
    def cached_hash(self, folder: str, name: str, size: int, mtime_ns: int) -> str | None:
        rows = self.execute(
            "SELECT content_hash FROM files WHERE folder=? AND name=? AND size=? AND mtime_ns=?",
            (folder, name, size, mtime_ns),
        )
        return rows[0]["content_hash"] if rows else None

    def record_file(self, folder, name, size, mtime_ns, kind, content_hash) -> None:
        self.execute(
            "INSERT INTO files VALUES (?,?,?,?,?,?,?) ON CONFLICT (folder, name) DO UPDATE SET "
            "size=excluded.size, mtime_ns=excluded.mtime_ns, kind=excluded.kind, "
            "content_hash=excluded.content_hash, last_seen=excluded.last_seen",
            (folder, name, size, mtime_ns, kind, content_hash, now()),
        )

    def drop_moved(self, content_hash: str, keep_folder: str) -> int:
        """Forget other locations of this content whose file no longer exists (moved or renamed)."""
        gone = [
            (r["folder"], r["name"])
            for r in self.execute(
                "SELECT folder, name FROM files WHERE content_hash=? AND folder<>?",
                (content_hash, keep_folder),
            )
            if not (Path(r["folder"]) / r["name"]).exists()
        ]
        for folder, name in gone:
            self.execute("DELETE FROM files WHERE folder=? AND name=?", (folder, name))
        return len(gone)

    def file_count(self) -> int:
        return self.execute("SELECT COUNT(*) AS n FROM files")[0]["n"]

    # ---- previews ----
    def preview(self, source_hash: str, preview_key: str) -> sqlite3.Row | None:
        rows = self.execute(
            "SELECT * FROM previews WHERE source_hash=? AND preview_key=?",
            (source_hash, preview_key),
        )
        return rows[0] if rows else None

    def record_preview(self, source_hash, preview_key, settings_json, source, path, sha256,
                       width, height) -> None:
        self.execute(
            "INSERT OR REPLACE INTO previews VALUES (?,?,?,?,?,?,?,?,?)",
            (source_hash, preview_key, settings_json, source, str(path), sha256, width, height,
             now()),
        )

    # ---- ratings (the user's only) ----
    def record_rating(self, source_hash: str, rating: int, origin: str) -> None:
        self.execute(
            "INSERT INTO ratings VALUES (?,?,?,?) ON CONFLICT (source_hash) DO UPDATE SET "
            "rating=excluded.rating, origin=excluded.origin, updated_at=excluded.updated_at",
            (source_hash, rating, origin, now()),
        )

    def rating(self, source_hash: str) -> sqlite3.Row | None:
        rows = self.execute("SELECT * FROM ratings WHERE source_hash=?", (source_hash,))
        return rows[0] if rows else None

    def app_rating(self, source_hashes) -> int | None:
        """The rating set in the app for a frame, by any of its files (the first hash given
        wins, so give the preview source first); None when the app never rated it."""
        for source_hash in source_hashes:
            row = self.rating(source_hash)
            if row is not None and row["origin"] == "app":
                return row["rating"]
        return None

    # ---- assessments ----
    def record_assessment(self, **fields) -> int:
        fields.setdefault("created_at", now())
        names = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        rows = self.execute(f"INSERT INTO assessments ({names}) VALUES ({marks}) RETURNING id",
                            tuple(fields.values()))
        return rows[0]["id"]

    def assessment_for_cache_key(self, cache_key: str) -> sqlite3.Row | None:
        """The latest answered assessment with this cache key (a cache hit), or None. A refused
        answer (not a photograph) is an answer too, so it is not asked again every run."""
        rows = self.execute(
            "SELECT * FROM assessments WHERE cache_key=? AND status IN ('ok', 'refused') "
            "ORDER BY id DESC LIMIT 1",
            (cache_key,),
        )
        return rows[0] if rows else None

    def latest_assessment(self, source_hashes) -> sqlite3.Row | None:
        """Newest assessment for any of these files (preferring the first hash given)."""
        for source_hash in source_hashes:
            rows = self.execute(
                "SELECT * FROM assessments WHERE source_hash=? ORDER BY id DESC LIMIT 1",
                (source_hash,),
            )
            if rows:
                return rows[0]
        return None

    def latest_ok_assessment(self, source_hashes) -> sqlite3.Row | None:
        """Newest successful assessment for any of these files (by time of recording, whichever
        file it was made from), or None. A newer refusal (not a photograph) hides an older
        successful answer, so no stars are suggested for it; a newer failure does not."""
        hashes = list(source_hashes)
        if not hashes:
            return None
        rows = self.execute(
            f"SELECT * FROM assessments WHERE status IN ('ok', 'refused') AND source_hash IN "
            f"({', '.join('?' for _ in hashes)}) ORDER BY id DESC LIMIT 1", tuple(hashes))
        return rows[0] if rows and rows[0]["status"] == "ok" else None

    def assessment(self, assessment_id: int) -> sqlite3.Row | None:
        rows = self.execute("SELECT * FROM assessments WHERE id=?", (assessment_id,))
        return rows[0] if rows else None

    def ok_assessments(self, source_hash: str, backend: str, model: str,
                       preview_key: str, prompt_sha: str) -> list[sqlite3.Row]:
        """Successful answers for this file from this backend, model, preview size and prompt
        version (under any prompt memory), newest first."""
        return self.execute(
            "SELECT * FROM assessments WHERE source_hash=? AND status='ok' AND backend=? AND "
            "model=? AND preview_key=? AND prompt_sha=? ORDER BY id DESC",
            (source_hash, backend, model, preview_key, prompt_sha))

    def make_current(self, assessment_id: int) -> int:
        """Make a stored answer the file's current one (the newest, which the window shows):
        unchanged when it already is, else stored again as a copy with a new id and time and
        calls 0 (served from the cache, not a new call). Returns the id of the current row."""
        row = self.assessment(assessment_id)
        latest = self.latest_assessment([row["source_hash"]])
        if latest["id"] == assessment_id:
            return assessment_id
        fields = dict(row) | {"created_at": now(), "calls": 0}
        del fields["id"]
        return self.record_assessment(**fields)

    # ---- presets ----
    def set_preset(self, name: str, text: str) -> None:
        self.execute(
            "INSERT INTO presets VALUES (?,?,?) ON CONFLICT (name) DO UPDATE SET "
            "text=excluded.text, updated_at=excluded.updated_at", (name, text, now()))

    def preset_text(self, name: str) -> str | None:
        rows = self.execute("SELECT text FROM presets WHERE name=?", (name,))
        return rows[0]["text"] if rows else None

    def preset_names(self) -> list[str]:
        return [r["name"] for r in self.execute("SELECT name FROM presets ORDER BY name")]

    def use_preset(self, folder: str, name: str | None) -> None:
        if name is None:
            self.execute("DELETE FROM folder_presets WHERE folder=?", (folder,))
        else:
            self.execute("INSERT OR REPLACE INTO folder_presets VALUES (?,?)", (folder, name))

    def folder_preset(self, folder: str) -> str | None:
        rows = self.execute("SELECT preset FROM folder_presets WHERE folder=?", (folder,))
        return rows[0]["preset"] if rows else None
