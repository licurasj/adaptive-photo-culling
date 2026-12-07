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

## Model suggestions (early)
A local or hosted vision model can score each photo 0-100 with a short reason. The app turns the score
into stars in equal 20-point bands (0-19 = 1 star ... 80-100 = 5 stars) and shows them under the large
image, next to your own rating. The model never sets or changes your rating: you rate as usual, and
the model's view stays visible, dimmed, once you have rated.

```
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder"            # local Ollama, gemma4:26b
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --backend gemini --model gemini-3.8-flash --key-file KEYFILE
```
Then open the folder in the viewer (F5 reloads the model's answers).
- One photo per call; the model sees a 1024 px copy with all metadata removed, never file names. It may
  ask once for a closer crop of one region. An invalid answer is retried once, then shown as failed.
- The app's data (a SQLite file, model previews, call logs) lives in `%LOCALAPPDATA%\photocull`, or in
  the folder named by the `PHOTOCULL_DATA` environment variable; nothing is written to the photo folder.
  Photos are recognised by their picture content, so a moved or renamed folder keeps its answers.
- Every model call is logged as one JSON line with the full text sent and the raw answer; images are
  logged as size and SHA-256 only, keys never.
- Ollama must be running locally with the model pulled. Gemini needs your own API key in a file.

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

## macOS and Linux
The code is written to be portable, but it has been run and tested on Windows only. These commands
are the same steps with the other platforms' paths; please report what breaks.
```
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m photocull                       # or: .venv/bin/python -m photocull "/path/to/folder"
.venv/bin/python -m photocull.pipeline "/path/to/folder"
.venv/bin/python -m photocull.pipeline "/path/to/folder" --backend gemini --model gemini-3.8-flash --key-file KEYFILE
.venv/bin/python -m pytest
```
- Python 3.11 or newer (`brew install python` on a Mac, or python.org).
- App data goes to `~/.local/share/photocull`, or the folder named by `PHOTOCULL_DATA`.
- Local model: install Ollama (ollama.com), then `ollama pull gemma4:26b`. The model needs about
  as much free memory as its download size; a hosted model through `--backend gemini` needs none.
- RAW previews use the `rawpy` package. It installs ready-built on Apple-silicon Macs; an Intel Mac
  may have to build it or use JPEG files only.

## Source layout
`src/photocull/core` (frames and pairing), `metadata` (rating read and write), `imaging` (RAW previews
and model previews), `store` (SQLite: file identities, previews, model answers), `pipeline` (model
calls, validation, call log),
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
