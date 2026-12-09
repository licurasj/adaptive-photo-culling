"""Inspect memory and set presets from the command line.

    python -m photocull.memory list [--all]           rules: state, scope, version, correction, times
    python -m photocull.memory corrections            every correction and its events, in order
    python -m photocull.memory preset NAME "TEXT"     create or change a preset
    python -m photocull.memory use FOLDER NAME|-      give a folder a preset (- removes it)

Compiled memory (T-19, experimental, off by default; photocull.memory.housekeeping):
    python -m photocull.memory compile FOLDER | --preset NAME
                               [--backend gemini|ollama] [--model M] [--key-file FILE]
                                                      one housekeeping call; a valid answer
                                                      becomes the scope's active version
                                                      (kept as superseded instead when the
                                                      scope changed during the call).
                                                      Default Gemini (gemini-3.8-flash; the
                                                      key file is needed for a model call),
                                                      Ollama gemma4:26b with --backend ollama
    python -m photocull.memory compiled list [FOLDER | --preset NAME]
                                                      versions, newest last, then activations
                                                      (compiled or restored)
    python -m photocull.memory compiled show ID [--full]   rules, notes, changes, sent text
    python -m photocull.memory compiled restore ID         make an earlier version active

Data folder: --data, else PHOTOCULL_DATA or the default (see photocull.store.db).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from photocull.memory import housekeeping as hk
from photocull.memory.rules import applies_to_words, events, folder_key
from photocull.pipeline.backends import Gemini, Ollama
from photocull.store.db import Store

# compile's model when --model is not given: the pipeline's Gemini model (README) and its
# default Ollama model
DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "ollama": "gemma4:26b"}


def _print(*parts, file=None, **kwargs) -> None:
    """print, with text the output stream cannot encode (a console's code page, or a lone
    surrogate) written as backslash escapes (final review 3, L8): the stored text stays as
    it is, and a command that has saved something never fails while saying so."""
    stream = file if file is not None else sys.stdout
    encoding = getattr(stream, "encoding", None) or "utf-8"
    sep = kwargs.pop("sep", None)
    text = (" " if sep is None else sep).join(str(p) for p in parts)
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        text = text.encode(encoding, "backslashreplace").decode(encoding)
    except LookupError:  # an encoding name Python does not know: leave it to the stream
        pass
    print(text, file=stream, **kwargs)


def _scope(args, parser) -> tuple[str, str] | None:
    if args.folder is not None and args.preset:
        parser.error("give a FOLDER or --preset NAME, not both")
    if args.preset:
        return "preset", args.preset
    if args.folder is not None:
        return "project", folder_key(args.folder)
    return None


def _show_version(v: dict, active: bool, full: bool) -> None:
    _print(f"version #{v['id']} [{v['status']}] {v['scope']}: {v['scope_key']}"
          f"{' (active)' if active else ''}\n  created {v['created_at']} | {v['backend']} "
          f"{v['model']} | prompt {v['prompt_sha']} | {v['calls']} call(s)\n"
          f"  corrections used: {', '.join(f'#{i}' for i in json.loads(v['correction_ids']))}"
          f" | left out (rule off, deleted or replaced): "
          f"{', '.join(f'#{i}' for i in json.loads(v['excluded_ids'])) or 'none'}")
    if v["error"]:
        _print(f"  error: {v['error']}")
    if v["output"]:
        out = json.loads(v["output"])
        if out.get("empty"):
            _print(f"  {out['empty']}")
        heading = ("Text sent to the assessing model" if v["status"] == "ok" else
                   f"Text it would have sent ({v['status']}: never sent)")
        _print(f"\n{heading}:\n" + (v["rendered"] or "(empty: no rules)"))
        _print("\nRules:")
        for r in out["rules"]:
            _print(f"  [{r['kind']}] {r['statement']}\n    types: {', '.join(r['image_types'])}"
                  f" | elements: {', '.join(r['elements'])}\n    applies when: "
                  f"{r['applies_when']}\n    evidence: "
                  f"{', '.join(f'#{i}' for i in r['correction_ids'])}")
        _print("Notes (never sent):")
        for n in out["notes"]:
            _print(f"  {', '.join(f'#{i}' for i in n['correction_ids'])}: {n['text']}")
        _print("Changes:")
        for c in out["changes"]:
            _print(f"  {c['action']} {', '.join(f'#{i}' for i in c['correction_ids'])}: "
                  f"{c['why']}")
        if out.get("named"):  # versions stored before the name check was dropped (U6)
            _print("Rules that name a file or folder (kept and sent; the prompt forbids it):")
            for n in out["named"]:
                _print(f"  rule {n['rule']}: {', '.join(n['names'])}")
        if out.get("uncited_ids"):
            _print(f"Corrections not cited anywhere: "
                  f"{', '.join(f'#{i}' for i in out['uncited_ids'])}")
    if full:
        _print("\nInput sent:\n" + v["input"])
        for i, raw in enumerate(json.loads(v["raw_answers"]), 1):
            if isinstance(raw, str):  # kept as received: may hold a lone surrogate (K4)
                raw = raw.encode("utf-8", "backslashreplace").decode("utf-8")
            _print(f"\nRaw answer {i}:\n{raw}")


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
    comp = sub.add_parser("compile", help="compile a scope's corrections (experimental)")
    comp.add_argument("folder", type=Path, nargs="?", help="project folder")
    comp.add_argument("--preset", help="compile a preset's corrections instead")
    comp.add_argument("--backend", choices=("gemini", "ollama"), default="gemini")
    comp.add_argument("--model", help="default: gemini-3.8-flash (Gemini), gemma4:26b (Ollama)")
    comp.add_argument("--key-file", type=Path, help="Gemini only: file holding the API key")
    cv = sub.add_parser("compiled", help="compiled memory versions (experimental)")
    cv_sub = cv.add_subparsers(dest="action", required=True)
    cv_list = cv_sub.add_parser("list")
    cv_list.add_argument("folder", type=Path, nargs="?")
    cv_list.add_argument("--preset")
    cv_show = cv_sub.add_parser("show")
    cv_show.add_argument("id", type=int)
    cv_show.add_argument("--full", action="store_true", help="also the input and raw answers")
    cv_restore = cv_sub.add_parser("restore")
    cv_restore.add_argument("id", type=int)
    args = parser.parse_args(argv)
    if args.command == "compile":
        scope = _scope(args, parser)
        if scope is None:
            parser.error("compile needs a FOLDER or --preset NAME")
    store = Store(args.data)

    if args.command == "list":
        where = "" if args.all else "WHERE state='active'"
        rows = store.execute(f"SELECT * FROM rules {where} ORDER BY scope, scope_key, created_at, id")
        for r in rows:
            _print(f"#{r['id']} [{r['state']}] {r['scope']}: {r['scope_key']} | v{r['version']} | "
                  f"correction #{r['correction_id']} | created {r['created_at']} | "
                  f"changed {r['changed_at'] or '-'}\n    {r['text']}")
        _print(f"{len(rows)} rule(s)")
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
                _print(f"removal #{r['id']} {r['created_at']} {r['file']}: decision removed "
                      f"by an earlier build (rules switched off: {off})")
                continue
            model = ("no model answer" if r["model_stars"] is None
                     else f"model {r['model_stars']} ({r['model_score']})")
            before = "" if r["previous_stars"] is None else f"was {r['previous_stars']}, "
            _print(f"#{r['id']} {r['created_at']} {r['file']}: {model} -> user "
                  f"{before}now {r['user_stars']} | "
                  f"preset {r['preset_name'] or '-'}")
            for e in events(store, r["id"]):
                draft = f" (unsaved reason kept: {e['text']!r})" if e["text"] else ""
                where = applies_to_words(e["scope"])
                detail = {"reason": f"{e['text']!r} -> rule #{e['rule_id']} ({where})",
                          "applies_to": f"applies to: {where} (rule #{e['rule_id']})",
                          "one_off": "not this time" + draft,
                          "one_off_cleared": "one-off undone" + (
                              f" -> rule #{e['rule_id']} on" if e["rule_id"] else ""),
                          "deleted": (f"rule #{e['rule_id']} deleted" if e["rule_id"]
                                      else "unsaved reason deleted")}
                _print(f"    {e['created_at']} {detail[e['kind']]}")
    elif args.command == "preset":
        store.set_preset(args.name, args.text)
        _print(f"preset {args.name!r} saved")
    elif args.command == "use":
        name = None if args.name == "-" else args.name
        if name and store.preset_text(name) is None:
            parser.error(f"no preset named {name!r}; create it with: preset {name} \"TEXT\"")
        store.use_preset(folder_key(args.folder), name)
        _print(f"{folder_key(args.folder)}: preset {name or 'none'}")
    elif args.command == "compile":
        model = args.model or DEFAULT_MODELS[args.backend]

        def backend():  # made only when a model call is needed (not for an empty rebuild)
            if args.backend == "ollama":
                return Ollama(model)
            if not args.key_file:
                store.close()
                parser.error("--backend gemini (the default) needs --key-file for a model "
                             "call; or use --backend ollama")
            return Gemini(model, args.key_file)

        try:
            result = hk.compile_scope(store, backend, *scope)
        except hk.NothingToCompile as exc:
            _print(exc, file=sys.stderr)
            store.close()
            return 1
        if not result.new:
            _print(f"version #{result.version_id} for {scope[0]} {scope[1]} is already active "
                  f"and empty; nothing recorded\n{result.output['empty']}")
            store.close()
            return 0
        if result.status == "superseded":  # U11, K2
            active = hk.active_version(store, *scope)
            reason = result.error.removeprefix("superseded: ")
            _print(f"compile superseded: version #{result.version_id} kept, not active "
                  f"({result.calls} call(s)); {reason}; the active version is "
                  f"{'#' + str(active['id']) if active else 'none'}", file=sys.stderr)
            store.close()
            return 1
        if result.status != "ok":
            _print(f"compile failed (version #{result.version_id} kept, not active; "
                  f"{result.calls} call(s)): {result.error}", file=sys.stderr)
            store.close()
            return 1
        out = result.output
        _print(f"version #{result.version_id} active for {scope[0]} {scope[1]}: "
              f"{len(out['rules'])} rule(s), {len(out['notes'])} note(s), "
              f"{len(out['changes'])} change(s), {result.calls} call(s)\n"
              + (f"{out['empty']}\n" if out.get("empty") else "")
              + f"{result.rendered or '(no rules: nothing will be sent)'}")
    elif args.command == "compiled":
        if args.action == "list":
            scope = _scope(args, parser)
            rows = hk.versions(store, *scope) if scope else hk.versions(store)
            for v in rows:
                active = hk.active_version(store, v["scope"], v["scope_key"])
                mark = " (active)" if active and active["id"] == v["id"] else ""
                rules = len(json.loads(v["output"])["rules"]) if v["output"] else 0
                _print(f"#{v['id']} [{v['status']}] {v['scope']}: {v['scope_key']}{mark} | "
                      f"created {v['created_at']} | {v['backend']} {v['model']} | "
                      f"{len(json.loads(v['correction_ids']))} correction(s) -> {rules} rule(s)")
            _print(f"{len(rows)} version(s)")
            changes = [e for e in hk.events(store)
                       if scope is None or (e["scope"], e["scope_key"]) == scope]
            if changes:
                _print("Activations, oldest first:")
            for e in changes:
                before = f" (was #{e['previous_id']})" if e["previous_id"] else ""
                _print(f"  {e['created_at']} {e['scope']}: {e['scope_key']} | "
                      f"{e['kind']} #{e['version_id']}{before}")
        elif args.action == "show":
            v = hk.version(store, args.id)
            if v is None:
                _print(f"no compiled version #{args.id}", file=sys.stderr)
                store.close()
                return 1
            active = hk.active_version(store, v["scope"], v["scope_key"])
            _show_version(v, bool(active and active["id"] == v["id"]), args.full)
        elif args.action == "restore":
            if not hk.restore(store, args.id):
                _print(f"version #{args.id} does not exist, failed or was superseded; nothing "
                      f"restored", file=sys.stderr)
                store.close()
                return 1
            v = hk.version(store, args.id)
            _print(f"version #{args.id} is active for {v['scope']} {v['scope_key']}")
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
