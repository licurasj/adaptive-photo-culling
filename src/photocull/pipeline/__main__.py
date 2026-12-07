"""Assess a folder from the command line.

    python -m photocull.pipeline FOLDER [--backend ollama --model gemma4:26b] [--limit N]
    python -m photocull.pipeline FOLDER --backend gemini --model gemini-3.8-flash --key-file FILE

Imports the folder (identities, ratings, previews), then assesses every photo that has no
answer yet for this prompt and model. Results go to the app's store; the viewer shows them.
Data folder: PHOTOCULL_DATA or the default (see photocull.store.db).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    args = parser.parse_args(argv)

    if args.backend == "gemini":
        if not args.key_file:
            parser.error("--backend gemini needs --key-file")
        backend = Gemini(args.model, args.key_file)
    else:
        backend = Ollama(args.model)

    store = Store(args.data)
    imported = import_folder(store, args.folder)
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
        summary = assess_frames(store, frames, backend, on_result=show)
    except RateLimited as exc:
        print("stopped:", exc)
        return 3
    print(f"run {summary.run_id}: {summary.done} assessed, {summary.cached} already done, "
          f"{summary.failed} failed, {summary.calls} calls; log {summary.log_path}")
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
