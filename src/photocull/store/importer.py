"""Import a folder into the store: identities, ratings as found, prepared previews.

Reads the photographs only; nothing in the photo folder is created, changed or deleted.
Importing again is cheap: a file whose size and modified time are unchanged is not hashed
again, and a preview already prepared with the same settings is reused.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from photocull.core.frames import JPEG_EXTENSIONS, Frame, scan_folder
from photocull.imaging.prepare import (
    PREVIEW_SETTINGS,
    prepare_preview,
    settings_key,
    source_file,
)
from photocull.imaging.preview import PreviewError
from photocull.metadata.ratings import read_rating
from photocull.store.db import Store
from photocull.store.identity import content_hash


@dataclass
class ImportedFrame:
    frame: Frame
    hashes: dict[str, str]  # file name -> content hash
    source_hash: str  # hash of the file the model preview is made from
    preview_path: Path | None
    rating: int  # the user's: the app's own rating (any file of the frame), else the file's
    error: str | None = None  # why a preview could not be made

    @property
    def lookup_hashes(self) -> list[str]:
        """Hashes to look up model answers by: the preview source first, then the other file."""
        return [self.source_hash] + [h for h in self.hashes.values() if h != self.source_hash]


@dataclass
class ImportResult:
    frames: list[ImportedFrame] = field(default_factory=list)
    hashed: int = 0  # files hashed this time (others came from the cache)
    previews_made: int = 0
    moved: int = 0  # old locations forgotten because the same file is now here


def file_hash(store: Store, path: Path) -> tuple[str, bool]:
    """Content hash of a file, from the store when size and modified time are unchanged."""
    stat = path.stat()
    folder = str(path.parent.resolve())
    cached = store.cached_hash(folder, path.name, stat.st_size, stat.st_mtime_ns)
    if cached:
        return cached, False
    digest = content_hash(path)
    kind = "jpeg" if path.suffix.lower() in JPEG_EXTENSIONS else "raw"
    store.record_file(folder, path.name, stat.st_size, stat.st_mtime_ns, kind, digest)
    return digest, True


def ensure_preview(store: Store, frame: Frame, source_hash: str,
                   settings: dict = PREVIEW_SETTINGS) -> tuple[Path, bool]:
    """Path of the frame's model preview, preparing it if needed. Returns (path, made)."""
    key = settings_key(settings)
    row = store.preview(source_hash, key)
    if row and Path(row["path"]).exists():
        return Path(row["path"]), False
    prepared = prepare_preview(frame, settings)
    dest = store.preview_dir / source_hash[:2] / f"{source_hash}-{key}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(prepared.jpeg)
    store.record_preview(
        source_hash, key, json.dumps(settings, sort_keys=True), prepared.source, dest,
        hashlib.sha256(prepared.jpeg).hexdigest(), prepared.width, prepared.height,
    )
    return dest, True


def import_folder(store: Store, folder: Path, make_previews: bool = True,
                  settings: dict = PREVIEW_SETTINGS) -> ImportResult:
    result = ImportResult()
    folder_key = str(Path(folder).resolve())
    for frame in scan_folder(Path(folder)):
        hashes = {}
        for path in frame.files:
            digest, hashed = file_hash(store, path)
            hashes[path.name] = digest
            result.hashed += hashed
            result.moved += store.drop_moved(digest, folder_key)
        source_path, _ = source_file(frame)
        source_hash = hashes[source_path.name]
        rating = read_rating(frame).rating
        known = store.rating(source_hash)
        # A rating set in the app is never replaced by what a file says: export needs it to
        # repair files that another program or a stale copy changed.
        if known is None or (known["origin"] == "file" and known["rating"] != rating):
            store.record_rating(source_hash, rating, "file")
        order = [source_hash] + [h for h in hashes.values() if h != source_hash]
        app = store.app_rating(order)
        item = ImportedFrame(frame, hashes, source_hash, None, rating if app is None else app)
        if make_previews:
            try:
                item.preview_path, made = ensure_preview(store, frame, source_hash, settings)
                result.previews_made += made
            except (PreviewError, OSError, ValueError) as exc:  # must not stop the import (R-9)
                item.error = f"{type(exc).__name__}: {exc}"
        result.frames.append(item)
    return result
