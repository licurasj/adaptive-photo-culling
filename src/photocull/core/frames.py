"""Frames: one photograph as shot, which may exist as a JPEG, a RAW file, or both.

A JPEG and a RAW file in the same folder with the same stem (DSC_0371.JPG and
DSC_0371.NEF) are one frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg"})
RAW_EXTENSIONS = frozenset(
    {".nef", ".nrw", ".cr2", ".cr3", ".arw", ".raf", ".dng", ".orf", ".rw2", ".pef", ".srw"}
)


@dataclass(frozen=True)
class Frame:
    stem: str
    jpeg: Path | None = None
    raw: Path | None = None

    @property
    def formats(self) -> str:
        """Short label such as 'JPG+NEF', 'JPG' or 'NEF'."""
        parts = []
        if self.jpeg is not None:
            parts.append("JPG")
        if self.raw is not None:
            parts.append(self.raw.suffix[1:].upper())
        return "+".join(parts)

    @property
    def files(self) -> tuple[Path, ...]:
        return tuple(p for p in (self.jpeg, self.raw) if p is not None)


def scan_folder(folder: Path) -> list[Frame]:
    """List the frames directly inside a folder (no subfolders), sorted by name.

    Reads the directory listing only; no file is opened or changed.
    """
    jpegs: dict[str, Path] = {}
    raws: dict[str, Path] = {}
    for path in sorted(Path(folder).iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        key = path.stem.casefold()
        if ext in JPEG_EXTENSIONS:
            jpegs.setdefault(key, path)
        elif ext in RAW_EXTENSIONS:
            raws.setdefault(key, path)
    frames = []
    for key in sorted(jpegs.keys() | raws.keys()):
        jpeg, raw = jpegs.get(key), raws.get(key)
        frames.append(Frame(stem=(jpeg or raw).stem, jpeg=jpeg, raw=raw))
    return frames
