"""Inspect memory and set presets from the command line.

    python -m photocull.memory list [--all]           rules: state, scope, version, correction, times
    python -m photocull.memory corrections            every correction and its events, in order
    python -m photocull.memory preset NAME "TEXT"     create or change a preset
    python -m photocull.memory use FOLDER NAME|-      give a folder a preset (- removes it)

Data folder: --data, else PHOTOCULL_DATA or the default (see photocull.store.db).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from photocull.memory.rules import events, folder_key
from photocull.store.db import Store


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m photocull.memory")
    parser.add_argument("--data", type=Path, help="app data folder")
    sub = parser.add_subparsers(dest="command", required=True)
    lst = sub.add_parser("list", help="active rules (--all: switched off ones too)")
    lst.add_argument("--all", action="store_true")
    sub.add_parser("corrections")
    pre = sub.add_parser("preset")
    pre.add_argument("name")
    pre.add_argument("text")
    use = sub.add_parser("use")
    use.add_argument("folder", type=Path)
    use.add_argument("name")
    args = parser.parse_args(argv)
    store = Store(args.data)

    if args.command == "list":
        where = "" if args.all else "WHERE state='active'"
        rows = store.execute(f"SELECT * FROM rules {where} ORDER BY scope, scope_key, created_at, id")
        for r in rows:
            print(f"#{r['id']} [{r['state']}] {r['scope']}: {r['scope_key']} | v{r['version']} | "
                  f"correction #{r['correction_id']} | created {r['created_at']} | "
                  f"changed {r['changed_at'] or '-'}\n    {r['text']}")
        print(f"{len(rows)} rule(s)")
    elif args.command == "corrections":
        # Corrections (and removals of older stores) in time order; in the same second a
        # removal comes after the correction it followed and before later ones.
        entries = [((r["created_at"], r["id"]), "correction", dict(r))
                   for r in store.execute("SELECT * FROM corrections")]
        if store.execute("SELECT 1 FROM sqlite_master WHERE name='removals'"):
            # only in stores used by a build of 2026-12-07 ("Remove my decision"); unused since
            entries += [((r["created_at"], (r["last_correction_id"] or 0) + 0.5), "removal",
                         dict(r)) for r in store.execute("SELECT * FROM removals")]
        for _, kind, r in sorted(entries, key=lambda e: e[0]):
            if kind == "removal":
                rules = json.loads(r["rule_ids"])
                off = ", ".join(f"#{i}" for i in rules) if rules else "none"
                print(f"removal #{r['id']} {r['created_at']} {r['file']}: decision removed "
                      f"by an earlier build (rules switched off: {off})")
                continue
            model = ("no model answer" if r["model_stars"] is None
                     else f"model {r['model_stars']} ({r['model_score']})")
            before = "" if r["previous_stars"] is None else f"was {r['previous_stars']}, "
            print(f"#{r['id']} {r['created_at']} {r['file']}: {model} -> user "
                  f"{before}now {r['user_stars']} | "
                  f"preset {r['preset_name'] or '-'}")
            for e in events(store, r["id"]):
                draft = f" (unsaved reason kept: {e['text']!r})" if e["text"] else ""
                detail = {"reason": f"{e['text']!r} -> rule #{e['rule_id']} ({e['scope']})",
                          "one_off": "not this time" + draft,
                          "one_off_cleared": "one-off undone" + (
                              f" -> rule #{e['rule_id']} on" if e["rule_id"] else ""),
                          "deleted": (f"rule #{e['rule_id']} deleted" if e["rule_id"]
                                      else "unsaved reason deleted")}
                print(f"    {e['created_at']} {detail[e['kind']]}")
    elif args.command == "preset":
        store.set_preset(args.name, args.text)
        print(f"preset {args.name!r} saved")
    elif args.command == "use":
        name = None if args.name == "-" else args.name
        if name and store.preset_text(name) is None:
            parser.error(f"no preset named {name!r}; create it with: preset {name} \"TEXT\"")
        store.use_preset(folder_key(args.folder), name)
        print(f"{folder_key(args.folder)}: preset {name or 'none'}")
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
