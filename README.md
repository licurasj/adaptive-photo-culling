# Adaptive Photo Culling
A desktop photo-culling viewer. Early development: today it opens a folder, shows a thumbnail grid,
shows the selected photograph larger, and reads and writes 0-5 star ratings in the standard XMP
field that photo managers such as digiKam and Lightroom use (so far checked only with ExifTool). Rating suggestions that learn from corrections are planned, not built.

## What it does now
- Opens one folder (no subfolders). JPEG and RAW files (NEF, NRW, CR2, CR3, ARW, RAF, DNG, ORF, RW2,
  PEF, SRW) are listed; a JPEG and a RAW with the same name are shown as one frame ("JPG+NEF").
- RAW files are shown through their embedded preview; so is a JPG+RAW frame whose JPEG cannot be
  read.
- Keys 1-5 set the rating of the selected frames; 0 or ` clears it. The star bar under the image
  (and its ×) rates only the frame shown above it.
  An optional auto-advance moves to the next frame after rating. Arrow keys move without rating.
- Sort by name, capture date (EXIF, or the file's modified time when there is none) or rating,
  ascending or descending.
- Thumbnails show the rating as filled stars and a coloured strip (5 green to 1 red); unrated shows nothing.
- Ratings are stored as XMP `xmp:Rating`: inside JPEG files, and in a `.xmp` sidecar next to RAW files
  (`name.xmp` or an existing `name.NEF.xmp`, whatever its letter case). RAW files are never modified.
  Nothing is ever deleted. Each file is replaced through a new temporary file in the same folder.
- Files from a Mac's card (`._name.JPG`) are skipped. When two files of the same kind share a name
  (`A.JPG` and `A.JPEG`), one is used and the other is named in the status bar.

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
- Ratings stored only in EXIF/Windows fields (not XMP) are not read, and those fields are not
  updated when you rate. Windows Explorer, which shows them, may then show a different rating.
- RAW previews and rating writes have been checked on copies of Nikon Z f and Z 9 files (NEF) only.
  Other cameras and RAW formats are untested; try the app on copies first.
- Ratings have not yet been checked in digiKam or Lightroom.
- On Windows a rating cannot be saved while another program holds the file open; the app retries
  for about 1.5 seconds and then reports it.

## License
Copyright (c) 2026 Lucas Jin. All rights reserved. No license is granted yet; one may be chosen later.
