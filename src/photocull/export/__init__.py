"""Export: write the stars set in the app to the photographs, then prove each write (T-9).

The viewer already writes a rating the moment it is set. Export is the explicit, checked step
before a photo manager reads the folder:
- Only frames rated in the app (the store's ratings with origin "app", found by any file of the
  frame) are touched.
- JPEG: xmp:Rating inside the file. RAW: an .xmp sidecar; the RAW file is never modified
  (its SHA-256 is compared before and after).
- Each rating file is checked before writing, with the app's reader and with ExifTool; only the
  files that lack the rating or disagree are written (the same checks as the read-back).
- Every rating file is then read back with the app's reader and with ExifTool. For each file,
  all other metadata ExifTool reports is compared before and after; any difference beyond the
  rating and the file system dates is reported. Other rating fields (EXIF, Windows) that
  disagree are reported as warnings; they are not written.
Mismatches and errors are reported per frame, never hidden, and never stop the other frames.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from photocull.core.frames import scan_folder
from photocull.imaging.prepare import source_file
from photocull.metadata import ratings
from photocull.metadata.ratings import (
    PartialWriteError,
    rating_files,
    read_file_rating,
    write_rating_to,
)
from photocull.store.db import Store
from photocull.store.importer import file_hash

# Tags that a rating write is allowed to change. File system tags change with any rewrite;
# a sidecar created by the export has no "before" at all.
ALLOWED_CHANGES = {
    "XMP-xmp:Rating", "System:FileModifyDate", "System:FileAccessDate",
    "System:FileCreateDate", "System:FileInodeChangeDate", "System:FileSize",
    "System:FilePermissions", "System:FileAttributes", "ExifTool:ExifToolVersion",
}


# Windows' RatingPercent for each star rating; a rejected frame has no Windows equivalent.
WINDOWS_PERCENT = {0: 0, 1: 1, 2: 25, 3: 50, 4: 75, 5: 99}


def find_exiftool(given: str | None = None) -> str | None:
    """ExifTool from --exiftool, then PHOTOCULL_EXIFTOOL, then PATH; None when not found."""
    for candidate in (given, os.environ.get("PHOTOCULL_EXIFTOOL"), shutil.which("exiftool")):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def exiftool_version(exiftool: str) -> str | None:
    """ExifTool's version when it runs, else None."""
    try:
        out = subprocess.run([exiftool, "-ver"], capture_output=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.decode("utf-8", "replace").strip() or None


def exiftool_dump(exiftool: str, path: Path) -> dict:
    """All tags ExifTool reads from one file, as {group:tag: value} (numbers unformatted)."""
    out = subprocess.run([exiftool, "-j", "-a", "-G1", "-n", "-charset", "filename=utf8",
                          str(path)], capture_output=True, check=True, timeout=120)
    tags = json.loads(out.stdout.decode("utf-8"))[0]
    tags.pop("SourceFile", None)
    return tags


def other_rating_tags(tags: dict, stars: int) -> list[str]:
    """Rating fields other than XMP-xmp:Rating (EXIF, Windows) that disagree with stars."""
    found = []
    for tag, value in sorted(tags.items()):
        if tag == "XMP-xmp:Rating":
            continue
        if tag.endswith(":Rating"):
            expected = stars
        elif tag.endswith(":RatingPercent"):
            expected = WINDOWS_PERCENT.get(stars)
        else:
            continue
        if value != expected:
            found.append(f"{tag} = {value!r}")
    return found


def metadata_changes(before: dict, after: dict) -> list[str]:
    """Tags added, removed or changed, other than the allowed ones."""
    changed = []
    for tag in sorted(set(before) | set(after)):
        if tag in ALLOWED_CHANGES or before.get(tag) == after.get(tag):
            continue
        changed.append(f"{tag}: {before.get(tag, '<none>')!r} -> {after.get(tag, '<none>')!r}")
    return changed


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _error(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        detail = (exc.stderr or b"").decode("utf-8", "replace").strip()
        return f"ExifTool exit {exc.returncode}" + (f": {detail}" if detail else "")
    return f"{type(exc).__name__}: {exc}"


@dataclass
class FrameReport:
    frame: str
    stars: int | None  # the rating set in the app; None = not rated in the app
    action: str = "skipped: not rated in the app"
    files: list[str] = field(default_factory=list)
    app_readback: dict = field(default_factory=dict)
    exiftool_readback: dict = field(default_factory=dict)
    raw_unchanged: bool | None = None
    other_changes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _plan(frame, stars: int, exiftool: str | None, report: FrameReport,
          before: dict) -> list[Path]:
    """The rating files that need writing, by the same checks as the read-back. Fills before
    with each existing file's ExifTool tags; a file ExifTool cannot read is not written."""
    plan = []
    for path in rating_files(frame):
        if not path.is_file():
            plan.append(path)  # a sidecar to create
            continue
        if exiftool:
            try:
                before[path] = exiftool_dump(exiftool, path)
            except Exception as exc:  # noqa: BLE001 - reported; the file is left as it is
                report.problems.append(f"ExifTool cannot read {path.name}, not written: "
                                       f"{_error(exc)}")
                continue
        if read_file_rating(frame, path) != stars or (
                exiftool and before[path].get("XMP-xmp:Rating") != stars):
            plan.append(path)
    return plan


def _verify(frame, stars: int, exiftool: str | None, report: FrameReport,
            before: dict) -> None:
    files = rating_files(frame)
    report.files = [p.name for p in files]
    if not files:
        report.problems.append("no file holds the rating")
    for path in files:
        value = read_file_rating(frame, path) if path.is_file() else None
        if value is None:
            report.problems.append(f"app reads no rating from {path.name}, expected {stars}")
            continue
        report.app_readback[path.name] = value
        if value != stars:
            report.problems.append(f"app reads {value} from {path.name}, expected {stars}")
    if not exiftool:
        return
    for path in files:
        try:
            after = exiftool_dump(exiftool, path)
        except Exception as exc:  # noqa: BLE001 - reported per file; the others are still checked
            report.problems.append(f"ExifTool cannot read {path.name}: {_error(exc)}")
            continue
        value = after.get("XMP-xmp:Rating")
        report.exiftool_readback[path.name] = value
        if value != stars:
            report.problems.append(f"ExifTool reads {value!r} from {path.name}, expected {stars}")
        report.warnings += [f"{path.name}: other rating field disagrees: {w} (not written)"
                            for w in other_rating_tags(after, stars)]
        if path in before:
            changes = metadata_changes(before[path], after)
            report.other_changes += [f"{path.name}: {c}" for c in changes]
            report.problems += [f"other metadata changed in {path.name}: {c}" for c in changes]


def export_frame(frame, stars: int, exiftool: str | None) -> FrameReport:
    report = FrameReport(frame.stem, stars)
    raw_sha = None
    if frame.raw:
        try:
            raw_sha = _sha(frame.raw)
        except OSError as exc:
            report.action = "not written"
            report.problems.append(f"cannot read {frame.raw.name} to check it stays unchanged: "
                                   f"{_error(exc)}")
            return report
    before: dict = {}
    plan = _plan(frame, stars, exiftool, report, before)
    if plan:
        try:
            written = write_rating_to(frame, stars, plan)
            report.action = "written: " + ", ".join(p.name for p in written)
        except PartialWriteError as exc:
            report.action = "partly written: " + ", ".join(p.name for p in exc.written)
            report.problems.append(f"write failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - every failure goes in the report
            report.action = "write failed"
            report.problems.append(f"write failed: {_error(exc)}")
        ratings._listing.cache_clear()  # a new sidecar may not change the folder's mtime (FAT)
    elif not report.problems:
        report.action = "already in the files (checked, not rewritten)"
    else:
        report.action = "not written"
    _verify(frame, stars, exiftool, report, before)
    if frame.raw:
        try:
            report.raw_unchanged = _sha(frame.raw) == raw_sha
        except OSError as exc:
            report.problems.append(f"cannot read {frame.raw.name} after writing: {_error(exc)}")
        if report.raw_unchanged is False:
            report.problems.append(f"RAW file {frame.raw.name} changed")
    return report


def app_rating(store: Store, frame) -> int | None:
    """The rating set in the app for this frame, looked up by each of its files (the preview
    source first), so a RAW rated before its JPEG appeared is still found. None if not rated."""
    source = source_file(frame)[0]
    for path in [source] + [p for p in frame.files if p != source]:
        row = store.rating(file_hash(store, path)[0])
        if row is not None and row["origin"] == "app":
            return row["rating"]
    return None


def export_folder(store: Store, folder: Path, exiftool: str | None) -> list[FrameReport]:
    """Export every frame of the folder that was rated in the app; report all frames.
    No error in one frame stops the others."""
    reports = []
    # Not import_folder: it records the files' ratings in the store.
    for frame in scan_folder(Path(folder)):
        try:
            stars = app_rating(store, frame)
        except Exception as exc:  # noqa: BLE001 - reported; the other frames go on
            report = FrameReport(frame.stem, None, action="not identified")
            report.problems.append(f"cannot identify the frame's files: {_error(exc)}")
            reports.append(report)
            continue
        if stars is None:
            reports.append(FrameReport(frame.stem, None))
            continue
        try:
            reports.append(export_frame(frame, stars, exiftool))
        except Exception as exc:  # noqa: BLE001 - a last guard: the batch always finishes
            report = FrameReport(frame.stem, stars, action="stopped")
            report.problems.append(f"export of this frame stopped: {_error(exc)}")
            reports.append(report)
    return reports
