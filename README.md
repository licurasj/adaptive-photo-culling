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
- Required zoom, `--require-detail auto|on|off` (default `auto`: on with Gemini, off with Ollama;
  `on` and `off` force it for either model). When on, the model must name one area on its first
  look (usually the main subject, to check focus); that area is sent closer, and the answer after
  seeing it is the final score. An area larger than the crop limit is shrunk around its centre;
  an area smaller than 1024 px on its long side in the full-size photo is widened to that size
  (same centre and shape, kept inside the frame), so the model never judges a tiny crop.
  The log keeps the first-look score beside the final one; each rated line shows it after the call
  count, as in `(2 calls) [first 62, zoom done]`, and the run ends with a zoom count line.
  Cost: about two calls per photo, so about twice the time (and, on Gemini, about twice the
  price) of a run without it. Answers with and without the zoom are kept apart.

## Corrections and memory (early)
When your rating differs from the model's stars, a field appears under the model's view: type why
and press Enter, and the reason is kept as a rule, in your words, for this folder. When the
folder has a preset, a line under the field ("Applies to: folder + preset") opens to two ticks,
"This folder" and "Preset: NAME", both ticked by default (one always stays ticked); with only the
preset ticked the rule is the preset's, otherwise the folder's. A tick changed for a saved reason
is saved at once (the reason is not repeated); beside text not saved yet the bar says "Not saved:
Enter saves". The ticks are greyed while "Not this time" is on. Each rating change has its own
rule, so a photo changed twice can have two active rules; pressing Enter again with new text updates that change's rule. "Not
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

### Compiled memory (experimental, off by default)
A second, text-only model call reads all corrections of one scope (a project folder, or a preset)
and writes rules: each a preference or a penalty, with the photo types and visual elements it
applies to (from a fixed list), when it applies, and the corrections it came from. Photo-specific
notes and the list of changes are stored but never sent. Each correction teaches two scopes,
compiled separately: its folder, and the preset the folder used when the correction was made
(the folder's current preset when none was recorded); a preset learns from every folder that
uses it. The correction bar's two ticks decide where a reason goes: both (the default) = the
folder's compile, and the preset's, where the model judges from the wording whether the reason
is limited to one shoot (then it stays out of the preset); this folder only = never the preset;
the preset only = always the preset (never dropped as shoot-only) and not the folder. Reasons
saved before the ticks count as both ("This folder") or the preset only ("Preset"). The text
the assessing model gets is put together by the app: it writes the header, two sentences on
how preferences and penalties apply, and the labels; each rule's statement and condition are
the model's own words, sent as written once they pass the checks (known correction ids, list
values, length). The model is told never to name a file or project. Each correction comes with what the assessing model was given then: the preset and
the rules in effect, a rule's text only when it belongs to the scope being compiled and is still
active (rules of the other level by number only). Corrections whose rule is switched off,
deleted, replaced or removed are not used; when none is left, compiling again stores an empty
version without a model call (backend and model recorded as none, no key needed), so the scope's
earlier rules stop being sent; compiling again while that empty version is active records
nothing. A compile fails, without a retry, when the model stopped at its length limit or the
input filled (nearly) all of Ollama's context; the error gives the token counts. The call waits
up to 15 minutes. Both backends sample alike for this call (temperature 1.0, top-p 0.95, top-k 64;
at temperature 0 gemma re-checked its rules in a loop); photo calls stay at temperature 0. Each
compile is kept as a version; a valid one becomes active, and an earlier
one can be made active again. A valid answer whose scope changed while the model answered (a
newer compile or restore, also a restore back to the version it started from, or a correction
switched off or added) is kept as superseded: never active, not restorable; compile again. Each
new correction records the files of its photo at that moment, and corrections are grouped per
photo by those files, so a different photo saved later under the same name is another photo and
a RAW and its JPEG stay one; corrections made before this record are grouped only with
corrections of the same file contents. Calls are logged in `memory-log/housekeeping-calls.jsonl`. Nothing
runs on its own and the viewer does not use it; `--memory on` (the default) still sends the raw
rules. In `--memory compiled`, a folder with no version of its own is rated with its preset's
active version only (its own rules stay empty); the run log and each answer record the versions
sent as a list of scope and id (`[{"scope": "preset", "id": 14}]`, the folder left out). The
run stops only when neither the folder nor its preset has an active version (also when another
program takes that away just before the run starts; the preset and versions are read together,
once). A refused run may leave SQLite's `-shm` file beside a store whose last session ended
without closing its write-ahead log; the store and its `-wal` file are unchanged.

```
.venv\Scripts\python -m photocull.memory compile FOLDER --key-file FILE           # project scope (Gemini gemini-3.8-flash)
.venv\Scripts\python -m photocull.memory compile --preset landscape --backend ollama   # preset scope (Ollama gemma4:26b)
.venv\Scripts\python -m photocull.memory compiled list                 # versions ((active): in use), then activations
.venv\Scripts\python -m photocull.memory compiled show 3 --full        # rules, notes, changes, text sent, raw answers
.venv\Scripts\python -m photocull.memory compiled restore 2            # make an earlier version active
.venv\Scripts\python -m photocull.pipeline FOLDER --memory compiled    # preset text + compiled texts (read once per run), no raw rules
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

### Rating from the window
The second toolbar row runs the model without a terminal. Choose the model (Gemma, local through
Ollama, or Gemini, paid), the memory (off, on, or compiled once a compiled version exists), the
zoom (auto, on or off, as `--require-detail`; auto is on for Gemini and off for Gemma) and the
folder's preset, then press "Rate folder"; it reads "Stop" while the run goes on, and the stars
appear as each photo is rated. "Rate folder" starts the same command line as above
(`python -m photocull.pipeline FOLDER --backend ... --model ... --memory ... --require-detail ...`)
as a separate
process, so a run from the window sends exactly what the command line sends. A preset chosen or
edited here is saved for the folder at once, as `python -m photocull.memory use` and `preset` do.
"Memory…" shows the folder's preset, its rules, the preset's rules and the active compiled
versions, and can compile the folder or its preset with the chosen model.

Two optional environment variables, set before starting the app:
- `PHOTOCULL_GEMINI_KEY_FILE`: the file holding the Gemini key. It is passed to the run; the
  window never reads it or shows its path.
- `PHOTOCULL_GEMMA_LOCK`: a claim file for a shared local GPU. When set, a Gemma run or compile
  creates it (one line: who, what, estimate, start time), does not start while it already exists,
  and deletes it at the end, adding the line with its end time to `gemma-log.txt` beside it.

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
