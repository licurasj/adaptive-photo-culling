"""Write the stars set in the app to a folder's photographs and verify every write.

    python -m photocull.export FOLDER [--exiftool PATH] [--report NEW_FILE.json] [--data DIR]

ExifTool is required, for the independent read-back: it is found through --exiftool, the
PHOTOCULL_EXIFTOOL variable or PATH, and nothing is written without it. --report must name a
file that does not exist yet; it is never overwritten.
Exit status: 0 every rated frame verified, 1 a mismatch or failure (listed), 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from photocull.export import exiftool_version, export_folder, find_exiftool
from photocull.store.db import Store


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m photocull.export")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--exiftool", help="path to exiftool (independent read-back)")
    parser.add_argument("--report", type=Path,
                        help="write the full report as JSON to this new file")
    parser.add_argument("--data", type=Path, help="app data folder (default: PHOTOCULL_DATA)")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")
    exiftool = find_exiftool(args.exiftool)
    if not exiftool:
        parser.error("ExifTool not found; give --exiftool PATH or set PHOTOCULL_EXIFTOOL. "
                     "Nothing was written.")
    version = exiftool_version(exiftool)
    if not version:
        parser.error(f"ExifTool at {exiftool} does not run. Nothing was written.")
    report_file = None
    if args.report:
        # Reserved before any write, and only as a new file: the report can never replace a
        # photograph, a sidecar or the store.
        try:
            report_file = args.report.open("x", encoding="utf-8")
        except FileExistsError:
            parser.error(f"report file already exists: {args.report}; give a new name. "
                         "Nothing was written.")
        except OSError as exc:
            parser.error(f"cannot create the report file {args.report}: {exc}. "
                         "Nothing was written.")
    try:
        store = Store(args.data)
        try:
            reports = export_folder(store, args.folder, exiftool)
        finally:
            store.close()
        rated = [r for r in reports if r.stars is not None]
        for r in reports:
            if r.stars is None and r.ok:
                continue
            mark = "ok " if r.ok else "MISMATCH"
            print(f"{mark} {r.frame}: {r.stars} stars | {r.action} | app {r.app_readback} | "
                  f"exiftool {r.exiftool_readback}"
                  + ("" if r.raw_unchanged is None else f" | RAW unchanged {r.raw_unchanged}"))
            for problem in r.problems:
                print(f"    {problem}")
            for warning in r.warnings:
                print(f"    warning: {warning}")
        bad = [r for r in reports if not r.ok]
        warned = [r for r in reports if r.warnings]
        print(f"{len(rated)} frame(s) rated in the app, {len(reports) - len(rated)} not rated "
              f"there (untouched); {len(bad)} mismatch(es); {len(warned)} with warnings; "
              f"ExifTool {version}: {exiftool}")
        if report_file:
            json.dump({"exiftool": exiftool, "exiftool_version": version,
                       "frames": [asdict(r) for r in reports]}, report_file, indent=1)
    finally:
        if report_file:
            report_file.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
