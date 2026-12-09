"""Assess a folder from the command line.

    python -m photocull.pipeline FOLDER [--backend ollama --model gemma4:26b] [--limit N]
    python -m photocull.pipeline FOLDER --backend gemini --model gemini-3.8-flash --key-file FILE
    ... [--memory on|off|compiled] [--preset NAME [--preset-text TEXT] | --no-preset]
    ... [--long-edge PX] [--require-detail auto|on|off]

Imports the folder (identities, ratings, previews), then assesses every photo that has no
answer yet for this prompt and model. Results go to the app's store; the viewer shows them.
Memory (default on): the folder's preset text and the rules from earlier corrections are added
to each call; --memory off sends no rules (a preset named here is still sent). --preset NAME
gives the folder that preset (saving --preset-text as its text); --no-preset sends no preset in
this run and leaves the folder's preset as it is. `--memory off --no-preset` sends exactly the
baseline prompt, with nothing added. --memory compiled (T-19, experimental) sends the preset
text and the active compiled memory of the folder's preset (if any) and of the project instead
of the raw rules, taken once for the whole run; a project with no version of its own gets its
preset's version only. When neither has an active compiled version it stops with an error
before changing anything (build one with `python -m photocull.memory compile FOLDER`). --long-edge changes the size of
the preview sent to the model (default 1024); it is part of the cache key and the call log.
--require-detail (default auto: on for Gemini, off for Ollama; on / off force it): the required
zoom. The first look must name one area, which is then sent closer through the detail pass, and
the answer after it is the final score; about two calls and twice the time per photo. A rated
line then shows "[first N, zoom STATUS]" after its call count, and the run ends with a zoom
count line. On Ollama (Gemma) the closer look may lower the score but not raise it: its answer
is final only when its score is at least 20 points lower than the first look's; otherwise the
first-look answer stays final and the line shows "[first N, zoom done, kept first]".
Data folder: PHOTOCULL_DATA or the default (see photocull.store.db).
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from photocull.imaging.prepare import PREVIEW_SETTINGS
from photocull.memory.housekeeping import (
    NoCompiledMemory,
    compiled_context,
    has_compiled,
    no_compiled_message,
)
from photocull.memory.rules import context_for, folder_key
from photocull.pipeline.assess import REQUIRE_DETAIL_CHOICES, RateLimited, assess_frames
from photocull.pipeline.backends import Gemini, Ollama
from photocull.pipeline.prompt import answer_warnings
from photocull.store.db import Store, default_data_dir
from photocull.store.importer import import_folder


def _compiled_preflight(data_dir: Path, args) -> tuple[bool, bool]:
    """(the preset named by --preset exists, compiled mode has a version to send with the
    preset this run would use), read from an existing store opened read-only, so a refused
    run changes nothing (T-19 U11, K5). A table the store does not have (a store made before
    T-19) counts as holding nothing."""
    store = Store(data_dir, read_only=True)

    def look(question) -> bool:
        try:
            return bool(question())
        except sqlite3.OperationalError:  # no such table
            return False

    try:
        known = bool(args.preset) and look(lambda: store.preset_text(args.preset) is not None)
        planned = "" if args.no_preset else args.preset  # --preset is not saved before this
        eligible = look(lambda: has_compiled(store, args.folder, preset=planned))
    finally:
        store.close()
    return known, eligible


def _one_line(text) -> str:
    """Printed text on one line: the window reads each printed line as one photo."""
    return " ".join(str(text).split())


def result_line(stem: str, result) -> str:
    """One printed line per photo: the stars, a refusal (score kept) or the failure. The
    reason and the error are printed on one line (only here: what is stored is unchanged).
    With the required zoom on, a rated line carries "[first N, zoom STATUS]" after "(N calls)",
    or "[first N, zoom done, kept first]" when the lower-only rule kept the first look; the
    line's start keeps the same form, which the app window reads."""
    reason = _one_line(result["reason"])[:90] if result["status"] in ("ok", "refused") else ""
    zoom = result.get("zoom")
    kept_first = (zoom and zoom["status"] == "done" and zoom["kept_answer"] != "zoom")
    note = (f"[first {zoom['first_score']}, zoom {zoom['status']}"
            f"{', kept first' if kept_first else ''}] " if zoom else "")
    if result["status"] == "refused":
        return (f"{stem}: refused: not a photograph (score {result['score']}, "
                f"{result['calls']} calls) {reason}")
    if result["status"] != "ok":
        return f"{stem}: FAILED {_one_line(result.get('error'))}"
    line = (f"{stem}: {result['score']} = {result['stars']} stars "
            f"({result['calls']} calls) {note}{reason}")
    return " · ".join([line, *answer_warnings(result)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m photocull.pipeline")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--backend", choices=("ollama", "gemini"), default="ollama")
    parser.add_argument("--model", default="gemma4:26b")
    parser.add_argument("--key-file", type=Path, help="Gemini only: file holding the API key")
    parser.add_argument("--limit", type=int, help="assess at most N photos")
    parser.add_argument("--data", type=Path, help="app data folder (default: PHOTOCULL_DATA)")
    parser.add_argument("--memory", choices=("on", "off", "compiled"), default="on",
                        help="add the rules from earlier corrections (default on); compiled: "
                             "the compiled memory instead (experimental)")
    parser.add_argument("--preset", help="preset name to use for this folder")
    parser.add_argument("--preset-text", help="save this text as the preset's text")
    parser.add_argument("--no-preset", action="store_true",
                        help="send no preset in this run (the folder keeps its preset)")
    parser.add_argument("--long-edge", type=int, default=PREVIEW_SETTINGS["long_edge"],
                        help="long edge in pixels of the preview sent to the model")
    parser.add_argument("--require-detail", choices=REQUIRE_DETAIL_CHOICES, default="auto",
                        help="required zoom: score after seeing one area closer (default auto: "
                             "on for gemini, off for ollama)")
    args = parser.parse_args(argv)
    if args.preset_text and not args.preset:
        parser.error("--preset-text needs --preset NAME")
    if args.no_preset and args.preset:
        parser.error("--no-preset and --preset cannot be used together")
    if not 64 <= args.long_edge <= 8192:
        parser.error("--long-edge must be 64 to 8192")

    if args.backend == "gemini":
        if not args.key_file:
            parser.error("--backend gemini needs --key-file")
        backend = Gemini(args.model, args.key_file)
    else:
        backend = Ollama(args.model)

    key = folder_key(args.folder)
    unknown_preset = f"no preset named {args.preset!r}; give --preset-text"
    if args.memory == "compiled":
        # refused before anything is saved or created (and an unknown preset first, review
        # W6). An existing store is only read here (U11, K5): opening it for the run runs the
        # schema step, which would add the compiled tables to a store made before T-19.
        data_dir = args.data or default_data_dir()
        known, eligible = False, False
        if (data_dir / "photocull.sqlite3").exists():
            known, eligible = _compiled_preflight(data_dir, args)
        if args.preset and not args.preset_text and not known:
            parser.error(unknown_preset)
        if not eligible:
            parser.error(no_compiled_message(data_dir, key))
    store = Store(args.data)
    if args.preset and not args.preset_text and store.preset_text(args.preset) is None:
        store.close()
        parser.error(unknown_preset)
    preset = "" if args.no_preset else None
    if args.memory == "compiled":
        # once per run, so the header and every photo name the same versions even if a
        # version is compiled or restored while the run goes on. Taken in the transaction
        # that saves --preset: if another process took the eligibility away after the check
        # above, the run refuses the same way and the preset is not saved (review 3, L4).
        try:
            with store.transaction():
                if args.preset:
                    if args.preset_text:
                        store.set_preset(args.preset, args.preset_text)
                    store.use_preset(key, args.preset)
                compiled = compiled_context(store, args.folder, preset=preset)
        except NoCompiledMemory:
            store.close()
            parser.error(no_compiled_message(args.data or default_data_dir(), key))

        def memory():
            return compiled
    else:
        if args.preset:
            if args.preset_text:
                store.set_preset(args.preset, args.preset_text)
            store.use_preset(key, args.preset)

        def memory():
            return context_for(store, args.folder, on=args.memory == "on", preset=preset)
    settings = PREVIEW_SETTINGS | {"long_edge": args.long_edge}
    imported = import_folder(store, args.folder, settings=settings)
    print(f"imported {len(imported.frames)} frames ({imported.hashed} files hashed, "
          f"{imported.previews_made} previews made) into {store.data_dir}")
    frames = imported.frames[: args.limit] if args.limit else imported.frames

    def show(item, result):
        print(result_line(item.frame.stem, result))

    try:
        summary = assess_frames(store, frames, backend, on_result=show, settings=settings,
                                memory=memory, require_detail=args.require_detail)
    except RateLimited as exc:
        print("stopped:", exc)
        return 3
    refused = f" ({summary.refused} refused: not a photograph)" if summary.refused else ""
    print(f"run {summary.run_id}: {summary.done} assessed{refused}, {summary.cached} already done, "
          f"{summary.failed} failed, {summary.kept_rated} rated by you (kept), {summary.calls} calls; "
          f"log {summary.log_path}")
    if summary.zoom_on:
        # no colon and not "run ...": the app window must not read it as a photo or the summary
        print(f"zoom done {summary.zoom_done}, no area named {summary.zoom_missing}, "
              f"detail call failed {summary.zoom_failed}, areas shrunk {summary.zoom_shrunk}, "
              f"areas widened {summary.zoom_widened}"
              + (f", first looks kept {summary.zoom_kept_first}" if summary.zoom_lower_only
                 else ""))
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
