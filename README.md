# Adaptive Photo Culling
A desktop photo-culling viewer. Early development: today it opens a folder, shows a thumbnail grid,
shows the selected photograph larger, and reads and writes 0-5 star ratings in the standard XMP
field that photo managers such as digiKam and Lightroom use (so far checked only with ExifTool). A
vision model can suggest ratings, and reasons you give when you disagree are kept as rules for later
photos (early).

## What it does now
- Opens one folder (no subfolders). JPEG and RAW files (NEF, NRW, CR2, CR3, ARW, RAF, DNG, ORF, RW2,
  PEF, SRW) are listed; a JPEG and a RAW with the same name are shown as one frame ("JPG+NEF").
- RAW files are shown through their embedded preview; so is a JPG+RAW frame whose JPEG cannot be
  read.
- Keys 1-5 set the rating of the selected frames; 0, ` or Backspace clears it. The star bar under
  the image (and its ×) rates only the frame shown above it.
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

## Corrections and memory (early)
When your rating differs from the model's stars, a field appears under the model's view: type why
and press Enter, and the reason is kept as a rule, in your words, for this folder (or for the
folder's preset, if it has one). Each rating change has its own rule, so a photo changed twice
can have two active rules; pressing Enter again with new text updates that change's rule. "Not
this time" keeps your rating but switches the rule off; switching it off again turns the same
rule back on with your latest text (text typed but not saved is kept too). Under the field, the
bar lists the photo's changes, newest first, with each reason and whether its rule is active or off.
With auto-advance on, a rating that differs from the model's stays on the frame so you can type
why; the arrow keys move on. Reopening the folder shows each frame's reason again, as long as the
frame still has the rating you gave with it; giving the same rating again changes nothing.
- The bar lists only the changes that have a reason; changes without one are kept in the
  database (`memory corrections` lists them) but not shown. Each line reads previous → new
  rating ("model 4 → 1", "2 → 5", "1 → cleared"), with the real previous rating even when the
  change before it is not listed or came from "Apply model stars".
- Clear (0, ` , Backspace or the × in the star bar) only acts on a frame you have rated: it goes
  back to the model's faded stars and writes the file as unrated. It is a change like any other,
  with an optional reason (also on a photo the model has not answered), and it switches the
  photo's earlier rules off, those made from its RAW or its JPEG alike; switch any of them back
  on from its line. On a frame you have not rated, Clear does nothing. If the app cannot record
  a rating, the files get their previous rating back and a message says so.
- A rule that is off has a small × on its line: it deletes the rule for good. It is never sent
  again and the line goes; the reason stays in the database (`memory corrections` shows it with
  the deletion). This cannot be undone in the app.
- "Apply model stars" (toolbar) gives every photo you have not rated, and the model has
  answered, the model's stars as your rating: written to the files like your own ratings, drawn
  full, after one question with the count. Rated photos are left alone (also those whose files
  disagree), and nothing is recorded as a change. A photo whose files say 0 while the app still
  holds your rating (another program reset the file) gets a warning of its own afterwards, with
  both ratings: Apply writes the model's stars to it as above, Skip (or closing the warning)
  leaves it as it is, and "Use this decision for all remaining" answers the rest at once. Its
  rules stay as they were. The button
  works once the folder's ratings and model answers have loaded. The stars are the model's
  latest successful answer, also when a later run failed. Clear works on these photos as on
  any rated one.
- Later model runs on the folder send the preset text and every active rule, oldest first, with
  the line "If two rules disagree, follow the newer one".
- Photos you have rated (the app's own rating counts over what the file says) are not assessed
  again by the same model at the same preview size and prompt version; the
  run log has a "skipped" line for each of them and for each photo answered before.
- Every correction is stored with the answer you saw: what the model was sent (preview hash,
  preset text, rules) and what it answered. Corrections and their later steps are never changed
  or deleted; the database refuses it. Rule changes are logged in `memory-log/memory-writes.jsonl`
  in the app data folder (apart from the run logs in `logs/`); each run's log lists the rules read
  for each photo.
- One rule can move scores of photos it was not about (seen in a first trial); treat rules as early.

```
.venv\Scripts\python -m photocull.pipeline FOLDER --memory off          # no rules
.venv\Scripts\python -m photocull.pipeline FOLDER --memory off --no-preset   # the baseline: nothing added
.venv\Scripts\python -m photocull.pipeline FOLDER --preset landscape --preset-text "Wide views; sharp foreground matters."
.venv\Scripts\python -m photocull.pipeline FOLDER --long-edge 1536     # size of the image sent
.venv\Scripts\python -m photocull.memory list --all                    # rules, with state and version
.venv\Scripts\python -m photocull.memory corrections                  # every change and its steps
```

## Export and check
The viewer writes a rating the moment you set it. Before another program reads the folder, export
checks every frame you rated in the app and writes any file that does not carry that rating:

```
.venv\Scripts\python -m photocull.export FOLDER --exiftool "C:\Program Files\digiKam\exiftool.exe" --report new-report.json
```
- ExifTool is required (found through `--exiftool`, `PHOTOCULL_EXIFTOOL` or PATH; digiKam ships a
  copy); without it nothing is written. `--report` must name a new file: an existing file is never
  overwritten, and the export stops before writing anything.
- JPEG: the rating inside the file. RAW: an `.xmp` sidecar; the RAW file is never modified (its
  SHA-256 is compared before and after). Frames not rated in the app are not touched. A rating
  set in the app is found by any file of the frame, so a RAW rated before its JPEG was added is
  still exported; importing the folder again never replaces it with what a file says.
- Only the files that need it are written: a file with no rating, or whose rating differs in the
  app's reader or in ExifTool (such as `3.4`).
- Every rating file is then read back with the app's reader and with ExifTool, and all other
  metadata ExifTool reports is compared before and after. Any mismatch or error is listed per
  frame, the other frames are still exported, and the exit status is 1. Other rating fields
  (EXIF or Windows) that disagree are shown as warnings; they are not written.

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
and model previews), `store` (SQLite: file identities, previews, model answers, memory), `memory` (corrections, rules,
presets), `export` (write and verify ratings), `pipeline` (model calls, validation, call log),
`ui` (PySide6 window; the only package that imports PySide6), `tests` (generated images only).

## Known limitations
- Ratings stored only in EXIF/Windows fields (not XMP) are not read, and those fields are not
  updated when you rate. Windows Explorer, which shows them, may then show a different rating.
- RAW previews and rating writes have been checked on copies of Nikon Z f and Z 9 files (NEF) only.
  Other cameras and RAW formats are untested; try the app on copies first.
- Ratings have not yet been checked in digiKam or Lightroom.
- Two separately listed frames whose pictures are byte-identical share one identity, so a rating
  or answer for one also counts for the other.
- On Windows a rating cannot be saved while another program holds the file open; the app retries
  for about 1.5 seconds and then reports it.

## License
Copyright (c) 2026 Lucas Jin. All rights reserved. No license is granted yet; one may be chosen later.
