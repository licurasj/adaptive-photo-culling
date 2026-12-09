# Adaptive Photo Culling
A desktop photo-culling viewer for photographers with large shoots (hundreds to thousands of
frames), where the hard part is finding the keepers. A vision model suggests a score, star rating
and short reason for every photo; the photographer decides. When you disagree with the model you
give your own stars and say why, and that reason becomes a rule, in your words, sent with later
photos. The model never sets or changes your rating unless you ask it to ("Apply model stars").

Ratings are written as standard XMP star ratings (inside JPEG files, in `.xmp` sidecars next to RAW
files), so other photo managers can filter on them. Photos are never deleted, and RAW files are
never modified.

Status: early. Developed and tested on Windows only. No license is granted yet (see the end).

## What the AI does
**1. Multimodal assessment.** One photo per model call: the model sees a 1024 px copy with all
metadata removed (never the file name) and judges it on written criteria (technical quality,
composition, moment, content). It answers in fixed JSON: a score from 0 to 100, a short reason, an
"uncertain" flag and an optional request for one closer crop. Every answer is validated; an invalid
answer is retried once, then shown as failed. The score becomes stars in 20-point bands (0-19 is 1
star ... 80-100 is 5 stars). With the required closer look ("Zoom", on by default with Gemini) the
model first names one area, sees it at higher resolution, and only then gives its final score.
- A screenshot, drawing or other non-photograph is refused: it gets no stars, and a caution
  triangle is shown before its name in the grid and with "Not a photograph" under the large image.
- Two warnings are shown on the model's star line: "Does not look like a camera photograph" (the
  model is unsure what the image is) and "Text that looks like an instruction was found (ignored)".
  Any text inside an image is treated as picture content, never as an instruction.

Two backends: `gemma4:26b` running locally through [Ollama](https://ollama.com) (free, needs a
capable GPU), or Google's hosted `gemini-3.8-flash` (paid, with your own API key).

**2. Persistent memory from your corrections.** Each reason you give when you disagree is stored
with the answer you saw and becomes a text rule for the folder or for its preset (a named set of
shoot instructions shared by several folders). Later runs send the preset text and every active
rule. Nothing is retrained; every rule can be read, switched off or deleted. An experimental
"compiled memory" (off by default) has a second model condense the corrections into structured
rules.

## Quick start (Windows)
### Prerequisites
- **Python 3.11 or newer** (python.org; developed on 3.13). Tick "Add python.exe to PATH" in the
  installer, or replace `python` below with `py -3.11` (or your version).
- **A model**, at least one of:
  - Local: install Ollama (ollama.com), then run `ollama pull gemma4:26b` once. The model needs
    about as much free GPU/system memory as its download size. Ollama must be running when you rate.
  - Hosted: your own Gemini API key, saved in a text file of your own outside this folder. The file
    holds either the key alone on one line or a line `GEMINI_API_KEY=...`. Calls are billed to your
    Google account.
- **ExifTool** (exiftool.org) for the export check only. digiKam ships a copy.

### Install
From the folder of this repository, in PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

### Start the window
For Gemini, first name your key file in the same PowerShell window (the window passes it on to the
run but never reads it or shows its path); skip this for Gemma:
```powershell
$env:PHOTOCULL_GEMINI_KEY_FILE = "D:\path\to\gemini-key.txt"
```
Then start the viewer, with or without a folder:
```powershell
.venv\Scripts\python -m photocull
.venv\Scripts\python -m photocull "D:\path\to\folder"
```

### Cull a folder
1. **Open a folder** ("Open folder…" in the toolbar, unless you gave one above). Existing star
   ratings are read. Nothing in the folder is modified until you rate.
2. **Choose the run settings** in the second toolbar row: Model ("Gemma (local)" or "Gemini
   (Google, paid)"), Memory ("Memory off", "Memory on", or "Compiled memory" once a compiled
   version exists), Zoom ("Auto zoom", "Zoom on" or "Zoom off"; see "Required closer look" below)
   and Preset ("(none)", a saved preset, or "New preset…"; "Edit…" changes the chosen one).
3. **Press "Rate folder".** It reads "Stop" while the run goes on, and the model's stars appear as
   each photo is rated. The status bar shows the progress ("Rating 3 of 40 · NAME: 4 stars", or
   "NAME: not a photograph" for a refused photo) and, at the end, a line such as "Done: 38 rated, 1
   not a photograph, 1 failed". "Rate folder" again tries the failed ones. The first photo with
   Gemma is slow while Ollama loads the model.
4. **Review.** The model's stars and reason sit under the large image, beside your own rating. Rate
   with keys 1-5 (0, ` or Backspace clears); the model's view stays visible, dimmed, once you rate.
5. **Correct with a reason.** When your rating differs from the model's, type why in the field that
   appears under the model's view and press Enter. The reason becomes a rule for later runs. "Not
   this time" keeps your rating but learns nothing from it.
6. **Rate again.** Press "Rate folder" again: photos you have rated are skipped, and the rest are
   judged with your rules. Another folder with the same preset gets the preset's rules.
7. **Apply model stars** (toolbar) gives every photo you have not rated the model's stars as its
   rating, after one question with the count.
8. **Export check** (command line, needs ExifTool): makes sure every file carries the rating set in
   the app, before another program reads the folder:
   ```powershell
   .venv\Scripts\python -m photocull.export "D:\path\to\folder" --exiftool "C:\path\to\exiftool.exe" --report "D:\path\to\new-report.json"
   ```

"Memory…" (second toolbar row) shows the folder's preset, its rules, the preset's rules and the
active compiled versions, and can compile the folder or its preset with the chosen model.

### Environment variables
Set them in PowerShell (`$env:NAME = "value"`) before starting the window or a command:
| Variable | Meaning |
|---|---|
| `PHOTOCULL_DATA` | App data folder. Default `%LOCALAPPDATA%\photocull` (Windows), `~/.local/share/photocull` (elsewhere). |
| `PHOTOCULL_GEMINI_KEY_FILE` | The Gemini key file, for runs and compiles started from the window. The command line takes `--key-file` instead. |
| `PHOTOCULL_GEMMA_LOCK` | Optional claim file for a shared local GPU. When set, a Gemma run or compile from the window creates it (one line: who, what, estimate, start time), does not start while it already exists, and deletes it at the end, adding the line with its end time to `gemma-log.txt` beside it. |
| `PHOTOCULL_EXIFTOOL` | Path to `exiftool.exe` for the export, if not given with `--exiftool` and not on PATH. |

## The viewer in detail
- Opens one folder (no subfolders). JPEG and RAW files (NEF, NRW, CR2, CR3, ARW, RAF, DNG, ORF, RW2,
  PEF, SRW) are listed; a JPEG and a RAW with the same name are shown as one frame ("JPG+NEF").
- RAW files are shown through their embedded preview; so is a JPG+RAW frame whose JPEG cannot be
  read.
- Keys 1-5 set the rating of the selected frames; 0, ` or Backspace clears it. The star bar under
  the image (and its ×) rates only the frame shown above it. An optional "Auto-advance" moves to the
  next frame after rating. Arrow keys move without rating. F5 reloads the model's answers.
- Sort by name, capture date (EXIF, or the file's modified time when there is none) or rating,
  ascending or descending.
- Thumbnails show the rating as filled stars and a coloured strip (5 green to 1 red); unrated shows
  nothing.
- Ratings are stored as XMP `xmp:Rating`: inside JPEG files, and in a `.xmp` sidecar next to RAW files
  (`name.xmp` or an existing `name.NEF.xmp`, whatever its letter case). RAW files are never modified.
  Nothing is ever deleted. Each file is replaced through a new temporary file in the same folder.
- Files from a Mac's card (`._name.JPG`) are skipped. When two files of the same kind share a name
  (`A.JPG` and `A.JPEG`), one is used and the other is named in the status bar.

### Model runs
- "Rate folder" starts the same command line as below (`python -m photocull.pipeline FOLDER
  --backend ... --model ... --memory ... --require-detail ...`) as a separate process, so a run
  from the window sends exactly what the command line sends. A preset chosen or edited in the
  window is saved for the folder at once, as `python -m photocull.memory use` and `preset` do.
- With the zoom off, the model may still ask once for a closer crop of one region (optional; the
  model decides). With the zoom on, the closer look is required (see below).
- Photos you have rated (the app's own rating counts over what the file says) are not assessed
  again by the same model at the same preview size, prompt version and zoom setting, and neither
  is a photo answered before; the run log has a "skipped" line for each.
- The app's data (a SQLite file, model previews, call logs) lives in the app data folder (see
  `PHOTOCULL_DATA`); nothing is written to the photo folder except ratings. Photos are recognised by
  their picture content, so a moved or renamed folder keeps its answers.
- Every model call is logged as one JSON line with the full text sent and the raw answer; images are
  logged as size and SHA-256 only, keys never.

### Required closer look (zoom)
The "Zoom" choice in the window and `--require-detail auto|on|off` on the command line make the
model look closer before it scores:
- **Auto zoom** (the default, `auto`): on with Gemini, off with Gemma (Ollama).
- **Zoom on** (`on`): the model must name one area on its first look (usually the main subject, to
  check focus). That area is sent closer, and the answer after seeing it is the final score. An
  area larger than the crop limit (80% of the frame on either side) is shrunk around its centre; an
  area smaller than 1024 px on its long side in the full-size photo is widened toward that size
  (up to the crop limit; same centre and shape, kept inside the frame), so the model does not
  judge a tiny crop.
- **Zoom off** (`off`): one look at the 1024 px copy, as without the switch; the model may still
  ask once for an optional closer crop (see "Model runs").

The cost is about two calls per photo, so about twice the time (and, with Gemini, about twice the
price) of a run without it. The call log keeps the first-look score beside the final one; on the
command line each rated line shows it after the call count, as in `(2 calls) [first 62, zoom
done]`, and the run ends with a zoom count line. Answers with and without the zoom are kept apart,
so switching it rates the photos again.
With Gemma, a required zoom can lower a score but not raise it: the answer after the closer look counts only when it is at least 20 points lower than the first one.

### Corrections and rules
When your rating differs from the model's stars, a field appears under the model's view: type why
and press Enter, and the reason is kept as a rule, in your words, for this folder.
- **Folder or preset.** When the folder has a preset, a line under the field ("Applies to: folder +
  preset") opens to two ticks, "This folder" and "Preset: NAME", both ticked by default (one always
  stays ticked). With only the preset ticked the rule is the preset's, otherwise the folder's. A
  tick changed for a saved reason is saved at once; beside text not saved yet the bar says "Not
  saved: Enter saves". The ticks are greyed while "Not this time" is on.
- **One rule per rating change.** A photo changed twice can have two active rules; pressing Enter
  again with new text updates that change's rule. "Not this time" keeps your rating but switches the
  rule off; switching it off again turns the same rule back on with your latest text (text typed but
  not saved is kept too).
- **History.** Under the field, the bar lists the photo's changes that have a reason, newest first,
  with each reason and whether its rule is active or off. Each line reads previous → new rating
  ("model 4 → 1", "2 → 5", "1 → cleared"), with the real previous rating even when the change before
  it is not listed or came from "Apply model stars". Changes without a reason are kept in the
  database (`memory corrections` lists them) but not shown. Reopening the folder shows each frame's
  reason again, as long as the frame still has the rating you gave with it; giving the same rating
  again changes nothing.
- **Auto-advance** waits on a rating that differs from the model's so you can type why; the arrow
  keys move on.
- **Clear** (0, ` , Backspace or the × in the star bar) only acts on a frame you have rated: it goes
  back to the model's faded stars and writes the file as unrated. It is a change like any other,
  with an optional reason (also on a photo the model has not answered), and it switches the photo's
  earlier rules off, those made from its RAW or its JPEG alike; switch any of them back on from its
  line. If the app cannot record a rating, the files get their previous rating back and a message
  says so.
- **Delete.** A rule that is off has a small × on its line: it deletes the rule for good. It is
  never sent again and the line goes; the reason stays in the database (`memory corrections` shows
  it with the deletion). This cannot be undone in the app.
- **What is sent.** Later runs on the folder send the preset text and every active rule, oldest
  first, with the line "If two rules disagree, follow the newer one".
- **Records.** Every correction is stored with the answer you saw: what the model was sent (preview
  hash, preset text, rules) and what it answered. Corrections and their later steps are never
  changed or deleted; the database refuses it. Rule changes are logged in
  `memory-log/memory-writes.jsonl` in the app data folder (apart from the run logs in `logs/`); each
  run's log lists the rules read for each photo.
- One rule can move scores of photos it was not about; treat rules as early.

### Apply model stars
"Apply model stars" gives every photo you have not rated, and the model has answered, the model's
stars as your rating: written to the files like your own ratings, drawn full, after one question
with the count. Rated photos are left alone (also those whose files disagree), and nothing is
recorded as a change. A photo whose files say 0 while the app still holds your rating (another
program reset the file) gets a warning of its own afterwards, with both ratings: Apply writes the
model's stars to it, Skip (or closing the warning) leaves it as it is, and "Use this decision for
all remaining" answers the rest at once; its rules stay as they were. The button works once the
folder's ratings and model answers have loaded. The stars are the model's latest successful
answer, also when a later run failed. Clear works on these photos as on any rated one.

### Compiled memory (experimental, off by default)
A second, text-only model call reads all corrections of one scope (a folder, or a preset) and
writes rules: each a preference or a penalty, with the photo types and visual elements it applies
to (from a fixed list), when it applies, and the corrections it came from. Choose "Compiled memory"
in the window (or `--memory compiled`) to send these instead of the raw rules; "Memory on" (the
default) still sends the raw rules.
- **Scopes.** Each correction teaches its folder and the preset the folder used when the
  correction was made (the folder's current preset when none was recorded); a preset learns from
  every folder that uses it. The correction bar's ticks decide where a reason goes: both (the
  default) = the folder's compile and the preset's, where the model judges from the wording whether
  the reason is limited to one shoot (then it stays out of the preset); this folder only = never the
  preset; the preset only = always the preset (never dropped as shoot-only) and not the folder.
  Reasons saved before the ticks existed count as both ("This folder") or the preset only
  ("Preset").
- **What is sent.** The app writes the header, two sentences on how preferences and penalties
  apply, and the labels; each rule's statement and condition are the model's own words, sent as
  written once they pass the checks (known correction ids, list values, length). Photo-specific
  notes and the list of changes are stored but never sent. The model is told never to name a file
  or project.
- **Input.** Each correction comes with what the assessing model was given then: the preset and the
  rules in effect, a rule's text only when it belongs to the scope being compiled and is still
  active (rules of the other level by number only). Corrections whose rule is switched off, deleted,
  replaced or removed are not used; when none is left, compiling again stores an empty version
  without a model call (no key needed), so the scope's earlier rules stop being sent. Corrections
  are grouped per photo by the files of the photo when the correction was made, so a different
  photo saved later under the same name is another photo, and a RAW and its JPEG stay one.
- **Calls.** A compile fails, without a retry, when the model stopped at its length limit or the
  input filled (nearly) all of Ollama's context; the error gives the token counts. The call waits up
  to 15 minutes. Both backends sample at temperature 1.0, top-p 0.95, top-k 64 for this call
  (photo calls stay at temperature 0; details in `src/photocull/memory/housekeeping.py`). Calls
  are logged in `memory-log/housekeeping-calls.jsonl`.
- **Versions.** Each compile is kept as a version; a valid one becomes active, and an earlier one
  can be made active again. A valid answer whose scope changed while the model answered (a newer
  compile or restore, or a correction switched off or added) is kept as superseded: never active,
  not restorable; compile again. Nothing compiles on its own.
- **Runs.** With compiled memory, a folder with no version of its own is rated with its preset's
  active version only; the run log and each answer record the versions sent as a list of scope and
  id (`[{"scope": "preset", "id": 14}]`). The run stops only when neither the folder nor its preset
  has an active version. A refused run may leave SQLite's `-shm` file beside a store whose last
  session ended without closing its write-ahead log; the store and its `-wal` file are unchanged.

### Export check
The viewer writes a rating the moment you set it. Before another program reads the folder, the
export checks every frame you rated in the app and writes any file that does not carry that rating.
- ExifTool is required (found through `--exiftool`, `PHOTOCULL_EXIFTOOL` or PATH); without it
  nothing is written. `--report` must name a new file: an existing file is never overwritten, and
  the export stops before writing anything.
- JPEG: the rating inside the file. RAW: an `.xmp` sidecar; the RAW file is never modified (its
  SHA-256 is compared before and after). Frames not rated in the app are not touched. A rating set
  in the app is found by any file of the frame, so a RAW rated before its JPEG was added is still
  exported; importing the folder again never replaces it with what a file says.
- Only the files that need it are written: a file with no rating, or whose rating differs in the
  app's reader or in ExifTool (such as `3.4`).
- Every rating file is then read back with the app's reader and with ExifTool, and all other
  metadata ExifTool reports is compared before and after. Any mismatch or error is listed per frame,
  the other frames are still exported, and the exit status is 1. Other rating fields (EXIF or
  Windows) that disagree are shown as warnings; they are not written.

## Command line
Everything the window runs is also a command. Replace `D:\path\to\folder` and the key file path
with your own. The pipeline, memory and export commands take `--data FOLDER` to use another app
data folder (for `photocull.memory`, put it before the subcommand: `-m photocull.memory --data
FOLDER list`); the window reads only `PHOTOCULL_DATA`.
```powershell
# Model runs (local Gemma by default)
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder"
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --backend gemini --model gemini-3.8-flash --key-file "D:\path\to\gemini-key.txt"
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --memory off                # no rules
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --memory off --no-preset    # nothing added to the prompt
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --preset landscape --preset-text "Wide views; sharp foreground matters."
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --long-edge 1536            # size of the image sent
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --limit 5                   # at most 5 photos
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --require-detail on         # required zoom (default auto)
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --backend gemini --model gemini-3.8-flash --key-file "D:\path\to\gemini-key.txt" --require-detail off

# Presets and rules
.venv\Scripts\python -m photocull.memory preset landscape "Wide views; sharp foreground matters."
.venv\Scripts\python -m photocull.memory use "D:\path\to\folder" landscape
.venv\Scripts\python -m photocull.memory list --all             # rules, with state and version
.venv\Scripts\python -m photocull.memory corrections            # every change and its steps

# Compiled memory (experimental)
.venv\Scripts\python -m photocull.memory compile "D:\path\to\folder" --key-file "D:\path\to\gemini-key.txt"   # folder scope, Gemini
.venv\Scripts\python -m photocull.memory compile --preset landscape --backend ollama                          # preset scope, Gemma
.venv\Scripts\python -m photocull.memory compiled list          # versions ((active): in use), then activations
.venv\Scripts\python -m photocull.memory compiled show 3 --full  # rules, notes, changes, text sent, raw answers
.venv\Scripts\python -m photocull.memory compiled restore 2     # make an earlier version active
.venv\Scripts\python -m photocull.pipeline "D:\path\to\folder" --memory compiled

# Export check
.venv\Scripts\python -m photocull.export "D:\path\to\folder" --exiftool "C:\path\to\exiftool.exe" --report "D:\path\to\new-report.json"
```
After a command-line run, open the folder in the viewer (or press F5 if it is open) to see the
answers. Each command's `--help` lists its options.

### Tests and lint
```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```
The tests use generated images only; they need no model, key or photographs.

## Versions
Tagged states of the code, oldest first:
| Tag | What it adds |
|---|---|
| `baseline-v0` | First testable version: the viewer, model assessment with a plain prompt, rules from corrections, "Apply model stars", export check. |
| `exp-1-tuned-prompt-v1` | A tuned general assessment prompt. |
| `exp-2-housekeeping-v1` | Compiled memory (experimental) and the folder/preset ticks for each reason, on the tuned prompt. |
| `extras-refuse-warn-v1` | Refusal of non-photographs and the two answer warnings. |
| `main` | All of the above, plus the "Rate folder" row in the window, the caution triangles for refused photos and warnings, fixes for refused photos (old stars no longer offered to "Apply model stars" after a refusal; refused photos counted apart in the window's progress and end line), and the required closer look ("Zoom"). |

## Known limitations
- Run and tested on Windows only; the code is meant to be portable (see below), but nothing has
  been run on macOS or Linux.
- RAW previews and rating writes have been checked on copies of Nikon Z f and Z 9 files (NEF) only.
  Other cameras and RAW formats are untested; try the app on copies first.
- Ratings stored only in EXIF/Windows fields (not XMP) are not read, and those fields are not updated
  when you rate. Windows Explorer, which shows them, may then show a different rating.
- The stars were checked to show in Lightroom on 17 exported photos. digiKam has not been checked
  (only its copy of ExifTool was used).
- The model's scores do not yet follow a photographer's own order well: on 90 test photos from the
  author's shoots, the model's scores and the author's own stars had almost no rank correlation,
  with either model. Tuning moved the scale of the scores, not their order. Use the stars as a
  first pass, not as a final pick.
- Answers are not exactly repeatable: even at temperature 0, the same photo can get a slightly
  different score or reason on another run.
- With Gemma, the first call of a run is slow while Ollama loads the model into memory.
- Rules are early: one rule can move the scores of photos it was not about.
- On a frame with both a JPEG and a RAW file whose two files the model judged differently, the
  viewer and "Apply model stars" may use different files' answers. Rare; to be fixed.
- During a run from the window, a photo whose file name starts with "stopped" (such as
  `stopped.jpg`) is not counted in the live progress; its stars appear once the run ends. To be
  fixed.
- Two separately listed frames whose pictures are byte-identical share one identity, so a rating or
  answer for one also counts for the other.
- On Windows a rating cannot be saved while another program holds the file open; the app retries for
  about 1.5 seconds and then reports it.

## macOS and Linux (untested)
The same steps with the other platforms' paths; please report what breaks.
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m photocull                       # or: .venv/bin/python -m photocull "/path/to/folder"
.venv/bin/python -m photocull.pipeline "/path/to/folder"
.venv/bin/python -m photocull.pipeline "/path/to/folder" --backend gemini --model gemini-3.8-flash --key-file "/path/to/gemini-key.txt"
.venv/bin/python -m pytest
```
- Python 3.11 or newer (`brew install python` on a Mac, or python.org). Set environment variables
  with `export NAME=value`.
- App data goes to `~/.local/share/photocull`, or the folder named by `PHOTOCULL_DATA`.
- RAW previews use the `rawpy` package. It installs ready-built on Apple-silicon Macs; an Intel Mac
  may have to build it or use JPEG files only.

## Source layout
`src/photocull/core` (frames and pairing), `metadata` (rating read and write), `imaging` (RAW previews
and model previews), `store` (SQLite: file identities, previews, model answers, memory), `memory`
(corrections, rules, presets, compiled memory), `export` (write and verify ratings), `pipeline`
(model calls, validation, call log), `ui` (PySide6 window; the only package that imports PySide6),
`tests` (generated images only).

## License
Copyright (c) 2026 Lucas Jin. All rights reserved. No license is granted yet; one may be chosen later.
