"""Assess a folder from the command line.

    python -m photocull.pipeline FOLDER [--backend ollama --model gemma4:26b] [--limit N]
    python -m photocull.pipeline FOLDER --backend gemini --model gemini-3.8-flash --key-file FILE
    ... [--memory on|off] [--preset NAME [--preset-text TEXT] | --no-preset] [--long-edge PX]

Imports the folder (identities, ratings, previews), then assesses every photo that has no
answer yet for this prompt and model. Results go to the app's store; the viewer shows them.
Memory (default on): the folder's preset text and the rules from earlier corrections are added
to each call; --memory off sends no rules (a preset named here is still sent). --preset NAME
gives the folder that preset (saving --preset-text as its text); --no-preset sends no preset in
this run and leaves the folder's preset as it is. `--memory off --no-preset` sends exactly the
baseline prompt, with nothing added. --long-edge changes the size of
the preview sent to the model (default 1024); it is part of the cache key and the call log.
Data folder: PHOTOCULL_DATA or the default (see photocull.store.db).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from photocull.imaging.prepare import PREVIEW_SETTINGS
from photocull.memory.rules import context_for, folder_key
from photocull.pipeline.assess import RateLimited, assess_frames
from photocull.pipeline.backends import Gemini, Ollama
from photocull.store.db import Store
from photocull.store.importer import import_folder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m photocull.pipeline")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--backend", choices=("ollama", "gemini"), default="ollama")
    parser.add_argument("--model", default="gemma4:26b")
    parser.add_argument("--key-file", type=Path, help="Gemini only: file holding the API key")
    parser.add_argument("--limit", type=int, help="assess at most N photos")
    parser.add_argument("--data", type=Path, help="app data folder (default: PHOTOCULL_DATA)")
    parser.add_argument("--memory", choices=("on", "off"), default="on",
                        help="add the rules from earlier corrections (default on)")
    parser.add_argument("--preset", help="preset name to use for this folder")
    parser.add_argument("--preset-text", help="save this text as the preset's text")
    parser.add_argument("--no-preset", action="store_true",
                        help="send no preset in this run (the folder keeps its preset)")
    parser.add_argument("--long-edge", type=int, default=PREVIEW_SETTINGS["long_edge"],
                        help="long edge in pixels of the preview sent to the model")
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

    store = Store(args.data)
    if args.preset:
        if args.preset_text:
            store.set_preset(args.preset, args.preset_text)
        elif store.preset_text(args.preset) is None:
            parser.error(f"no preset named {args.preset!r}; give --preset-text")
        store.use_preset(folder_key(args.folder), args.preset)
    settings = PREVIEW_SETTINGS | {"long_edge": args.long_edge}
    imported = import_folder(store, args.folder, settings=settings)
    print(f"imported {len(imported.frames)} frames ({imported.hashed} files hashed, "
          f"{imported.previews_made} previews made) into {store.data_dir}")
    frames = imported.frames[: args.limit] if args.limit else imported.frames

    def show(item, result):
        if result["status"] == "ok":
            print(f"{item.frame.stem}: {result['score']} = {result['stars']} stars "
                  f"({result['calls']} calls) {result['reason'][:90]}")
        else:
            print(f"{item.frame.stem}: FAILED {result.get('error')}")

    try:
        summary = assess_frames(
            store, frames, backend, on_result=show, settings=settings,
            memory=lambda: context_for(store, args.folder, on=args.memory == "on",
                                       preset="" if args.no_preset else None))
    except RateLimited as exc:
        print("stopped:", exc)
        return 3
    print(f"run {summary.run_id}: {summary.done} assessed, {summary.cached} already done, "
          f"{summary.failed} failed, {summary.kept_rated} rated by you (kept), {summary.calls} calls; "
          f"log {summary.log_path}")
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
