"""The app's SQLite store: file identities, previews, ratings seen, model assessments.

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
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1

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
    status TEXT NOT NULL,            -- 'ok' or 'failed'
    score INTEGER,
    stars INTEGER,
    reason TEXT,
    uncertain INTEGER,
    detail_request TEXT,             -- JSON, or NULL
    error TEXT,
    calls INTEGER NOT NULL,          -- model calls made for this answer (retries and detail included)
    log_path TEXT NOT NULL           -- the JSONL call log holding every call's full text
);
CREATE INDEX IF NOT EXISTS assessments_source ON assessments (source_hash);
CREATE INDEX IF NOT EXISTS assessments_cache ON assessments (cache_key);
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

    def __init__(self, data_dir: Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir = self.data_dir / "previews"
        self.log_dir = self.data_dir / "logs"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.data_dir / "photocull.sqlite3", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._db:
            self._db.executescript(_SCHEMA)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self._db.close()

    def execute(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock, self._db:
            return self._db.execute(sql, params).fetchall()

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

    # ---- assessments ----
    def record_assessment(self, **fields) -> int:
        fields.setdefault("created_at", now())
        names = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with self._lock, self._db:
            cur = self._db.execute(
                f"INSERT INTO assessments ({names}) VALUES ({marks})", tuple(fields.values())
            )
            return cur.lastrowid

    def assessment_for_cache_key(self, cache_key: str) -> sqlite3.Row | None:
        """The latest successful assessment with this cache key (a cache hit), or None."""
        rows = self.execute(
            "SELECT * FROM assessments WHERE cache_key=? AND status='ok' ORDER BY id DESC LIMIT 1",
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
