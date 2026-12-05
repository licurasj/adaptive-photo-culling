# Adaptive Photo Culling
A desktop photo-culling viewer. Early development: today it opens a folder, shows a thumbnail grid,
shows the selected photograph larger, and reads and writes 0-5 star ratings in the standard XMP
field that photo managers such as digiKam and Lightroom use (so far checked only with ExifTool). Rating suggestions that learn from corrections are planned, not built.

## What it does now
- Opens one folder (no subfolders). JPEG and RAW files (NEF, NRW, CR2, CR3, ARW, RAF, DNG, ORF, RW2,
  PEF, SRW) are listed; a JPEG and a RAW with the same name are shown as one frame ("JPG+NEF").
- RAW files are shown through their embedded preview.
- Keys 1-5 or the star bar under the image set the rating of the selected frames; 0, ` or × clears it.
  An optional auto-advance moves to the next frame after rating. Arrow keys move without rating.
- Sort by name, capture date (EXIF, or the file's modified time when there is none) or rating,
  ascending or descending.
- Thumbnails show the rating as filled stars and a coloured strip (5 green to 1 red); unrated shows nothing.
- Ratings are stored as XMP `xmp:Rating`: inside JPEG files, and in a `.xmp` sidecar next to RAW files.
  RAW files are never modified. Nothing is ever deleted.

## Setup (Windows, Python 3.11 or newer; developed on 3.13)
```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

## Run
```
.venv\Scripts\python -m photocull
.venv\Scripts\python -m photocull "D:\path\to\folder"
```

## Test and lint
```
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```

## Source layout
`src/photocull/core` (frames and pairing), `metadata` (rating read and write), `imaging` (RAW previews),
`ui` (PySide6 window; the only package that imports PySide6), `tests` (generated images only).

## Known limitations
- Ratings stored only in EXIF/Windows fields (not XMP) are not read.
- Not yet checked against real RAW files; try it on copies first.
- Ratings have not yet been checked in digiKam or Lightroom.

## License
Copyright (c) 2026 Lucas Jin. All rights reserved. No license is granted yet; one may be chosen later.
