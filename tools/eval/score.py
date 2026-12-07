"""Score assessment runs against reference star labels.

Reads the app's JSONL call logs (one log per run) and checks them against the photographer's
own ratings. Nothing here calls a model or writes to the photos.

Usage (from the code/ folder):
    python tools/eval/score.py snapshot FOLDER --out ratings-before.csv
    python tools/eval/score.py score --labels DIR --split split.csv --must-keep must_keep.txt \
        --log RUN1.jsonl --log RUN2.jsonl ... --out DIR \
        [--before ratings-before.csv --run-folder FOLDER]

snapshot  records the star ratings in a folder (JPEG XMP and .xmp sidecars) before a run, so
          that score can show none of them changed.
score     writes DIR/<date-time>-score/results.csv and summary.txt.

Input files:
    split.csv      columns file, shoot, split; file is the name without extension (as in the
                   log's "file" field), split is "feedback" or "heldout".
    must_keep.txt  one file name per line, without extension; blank lines and # comments ignored.
    --labels DIR   the rated copy of the photos. Only the star rating is read from each file.

Measures are computed on held-out photos and per model; logs of different models are never
pooled. Runs of one model are numbered by their start time; run 1 is the one scored by hand.

Exit status: 0 all hard checks pass, 1 a hard check failed, 2 refused to score (bad input).

Only the standard library is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

XMP_NS = b"http://ns.adobe.com/xap/1.0/"
PHOTO_SUFFIXES = {".jpg", ".jpeg"}
SNAPSHOT_SUFFIXES = {".jpg", ".jpeg", ".xmp"}


class Refused(Exception):
    """Input that makes scoring meaningless; the run is not scored."""


# ---------------------------------------------------------------- ratings

def read_rating(path: Path) -> int | None:
    """xmp:Rating of a JPEG or .xmp sidecar, or None when the file has none.

    The prefix bound to the XMP namespace is looked up, since tools do not all use "xmp".
    Independent of the app's own reader, so a fault there cannot hide here.
    """
    data = path.read_bytes()
    prefixes = {m.group(1) for m in re.finditer(rb'xmlns:(\w+)\s*=\s*["\']' + re.escape(XMP_NS), data)}
    for prefix in prefixes or {b"xmp"}:
        p = re.escape(prefix)
        m = (re.search(p + rb':Rating\s*=\s*["\']\s*(-?\d+)\s*["\']', data)
             or re.search(rb"<" + p + rb":Rating>\s*(-?\d+)\s*</" + p + rb":Rating>", data))
        if m:
            return int(m.group(1))
    return None


def folder_ratings(folder: Path) -> dict[str, str]:
    """File name -> rating as text ("" when none) for photos and sidecars in a folder."""
    return {p.name: "" if (r := read_rating(p)) is None else str(r)
            for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in SNAPSHOT_SUFFIXES}


def write_snapshot(folder: Path, out: Path) -> int:
    if out.exists():
        raise Refused(f"{out} exists; not overwriting a snapshot")
    ratings = folder_ratings(folder)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "rating"])
        w.writerows(sorted(ratings.items()))
    return len(ratings)


def read_snapshot(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["name"]: row["rating"] for row in csv.DictReader(fh)}


# ---------------------------------------------------------------- inputs

def load_split(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise Refused(f"{path}: split list is empty")
    split = {}
    for row in rows:
        name, shoot, part = (row.get(k, "").strip() for k in ("file", "shoot", "split"))
        if not name or not shoot or part not in ("feedback", "heldout"):
            raise Refused(f"{path}: bad row {row} (need file, shoot, split=feedback|heldout)")
        if name in split:
            raise Refused(f"{path}: {name} listed twice")
        split[name] = {"shoot": shoot, "split": part}
    if not any(v["split"] == "heldout" for v in split.values()):
        raise Refused(f"{path}: no held-out photos")
    return split


def load_must_keep(path: Path, split: dict) -> set[str]:
    names = {line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()}
    names.discard("")
    if not names:
        raise Refused(f"{path}: must-keep list is empty")
    unknown = sorted(names - split.keys())
    if unknown:
        raise Refused(f"{path}: not in the split list: {', '.join(unknown)}")
    return names


def load_labels(folder: Path, split: dict) -> dict[str, int]:
    """Reference stars by file name. Refuses when any is missing or zero (incident I-8)."""
    if not folder.is_dir():
        raise Refused(f"labels folder {folder} not found")
    by_stem = {}
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES:
            if p.stem in by_stem:
                raise Refused(f"labels: two photos named {p.stem} in {folder}")
            by_stem[p.stem] = p
    missing = sorted(set(split) - by_stem.keys())
    if missing:
        raise Refused(f"labels: no photo in {folder} for {len(missing)} listed files, "
                      f"e.g. {', '.join(missing[:5])}")
    labels, unrated = {}, []
    for name in split:
        r = read_rating(by_stem[name])
        if r is None or not 1 <= r <= 5:
            unrated.append(f"{name}={r}")
        else:
            labels[name] = r
    if not labels:
        raise Refused(f"labels: none of the {len(split)} photos in {folder} carries a rating 1-5. "
                      "Were the ratings written into the files? (incident I-8)")
    if unrated:
        raise Refused(f"labels: {len(unrated)} of {len(split)} photos have no rating 1-5: "
                      f"{', '.join(unrated[:10])} (incident I-8)")
    return labels


def load_run(path: Path) -> dict:
    """One run: its header, final result per file, and call records."""
    header, results, calls, dup = None, {}, defaultdict(list), defaultdict(int)
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Refused(f"{path}:{n}: not JSON ({exc})") from exc
            kind = rec.get("kind")
            if kind == "run":
                if header is not None:
                    raise Refused(f"{path}: more than one run header; give one log per run")
                header = rec
            elif kind == "result":
                name = rec.get("file")
                if name in results:
                    dup[name] += 1
                results[name] = rec  # the last result for a file counts
            elif kind == "call":
                calls[rec.get("image_id")].append(rec)
    if header is None:
        raise Refused(f"{path}: no run header (kind \"run\"); is this an app call log?")
    return {"path": path, "header": header, "results": results, "calls": calls,
            "duplicates": dict(dup), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


# ---------------------------------------------------------------- scoring

def band(score: int) -> int:
    """D-8 equal bands: 0-19 = 1, 20-39 = 2, 40-59 = 3, 60-79 = 4, 80-100 = 5."""
    return min(5, score // 20 + 1)


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def hard_checks(run: dict, split: dict) -> list[tuple[str, bool, str]]:
    """(check, passed, detail) for one run."""
    res, out = run["results"], []

    def add(name, bad, total, what):
        out.append((name, not bad, f"{total - len(bad)} of {total} ok"
                    + (f"; {what}: {', '.join(bad[:10])}" + (" ..." if len(bad) > 10 else "") if bad else "")))

    missing = [n for n in split if n not in res]
    failed = [f"{n} ({res[n].get('error') or 'failed'})" for n in split
              if n in res and res[n].get("status") != "ok"]
    add("every photo answered", missing + failed, len(split), "missing or failed")

    bad_ids = sorted(f"{n} (not in split list)" for n in res if n not in split)
    seen = {}
    for n, r in res.items():
        iid = r.get("image_id")
        if r.get("status") != "ok":
            continue
        if not iid:
            bad_ids.append(f"{n} (no image_id)")
            continue
        if iid in seen:
            bad_ids.append(f"{n} (same image_id as {seen[iid]})")
        seen[iid] = n
        valid = [c for c in run["calls"].get(iid, []) if c.get("valid")]
        if not valid:
            bad_ids.append(f"{n} (no valid call logged for {iid})")
            continue
        try:
            answered = json.loads(valid[-1].get("answer_text") or "").get("image_id")
        except (json.JSONDecodeError, AttributeError):
            answered = None
        if answered != iid:
            bad_ids.append(f"{n} (sent {iid}, model answered {answered!r})")
    add("IDs match", bad_ids, len(res), "problems")

    ok = [(n, r) for n, r in res.items() if r.get("status") == "ok"]
    add("score is an integer 0-100",
        [f"{n}={r.get('score')!r}" for n, r in ok if not (is_int(r.get("score")) and 0 <= r["score"] <= 100)],
        len(ok), "out of range")
    add("stars follow the bands",
        [f"{n} {r.get('score')}->{r.get('stars')}" for n, r in ok
         if not (is_int(r.get("score")) and 0 <= r["score"] <= 100 and r.get("stars") == band(r["score"]))],
        len(ok), "wrong stars")

    model = run["header"].get("model")
    served_bad = sorted({f"{c.get('served_model')}" for cs in run["calls"].values() for c in cs
                         if c.get("served_model") and c.get("served_model") != model})
    out.append(("served model is the requested one", not served_bad,
                f"requested {model}" + (f"; served {', '.join(served_bad)}" if served_bad else "")))
    return out


def ratings_check(before: dict[str, str] | None, folder: Path | None, split: dict):
    """Ratings in the run folder unchanged, and no held-out label visible to the app (M-4)."""
    if before is None or folder is None:
        return [("your ratings unchanged", None, "not checked (give --before and --run-folder)")]
    after = folder_ratings(folder)
    changed = [f"{n} {before[n] or 'none'}->{after.get(n, 'gone') or 'none'}" for n in sorted(before)
               if after.get(n) != before[n]]
    new = [f"{n} (new, {after[n]})" for n in sorted(after.keys() - before.keys()) if after[n]]
    leak = sorted(n for n, r in before.items()
                  if r not in ("", "0") and Path(n).stem in split
                  and split[Path(n).stem]["split"] == "heldout")
    return [
        ("your ratings unchanged", not (changed or new),
         f"{len(before)} files compared" + (f"; changed: {', '.join((changed + new)[:10])}" if changed or new else "")),
        ("no held-out labels in the run folder", not leak,
         "none" if not leak else f"{len(leak)} rated before the run: {', '.join(leak[:10])}"),
    ]


def measures(stars: dict[str, int | None], names: list[str], labels: dict, must_keep: set) -> dict:
    """Usefulness measures over the given photos; stars[n] is None when the photo failed."""
    answered = [n for n in names if stars.get(n) is not None]
    errs = [abs(stars[n] - labels[n]) for n in answered]
    mk = [n for n in names if n in must_keep]
    top = [n for n in answered if stars[n] >= 4]
    one = [n for n in answered if stars[n] == 1]
    return {
        "n": len(names), "answered": len(answered),
        "mae": st.mean(errs) if errs else None,
        "exact": sum(e == 0 for e in errs), "off_2plus": sum(e >= 2 for e in errs),
        "mk": len(mk), "mk_4plus": sum(n in top for n in mk), "group_4plus": len(top),
        "mk_1": sum(n in one for n in mk), "group_1": len(one),
        "mk_failed": sum(stars.get(n) is None for n in mk),
        "rated_3plus": sum(stars[n] >= 3 for n in answered),
        "dist": [sum(stars[n] == s for n in answered) for s in range(1, 6)],
    }


def fmt_measures(m: dict) -> list[str]:
    mae = "n/a" if m["mae"] is None else f"{m['mae']:.2f}"
    return [
        f"MAE {mae} over {m['answered']} of {m['n']} answered; exact {m['exact']}, off by 2+ stars {m['off_2plus']}",
        f"must-keeps at 4+ stars: {m['mk_4plus']} of {m['mk']} (4+ holds {m['group_4plus']} of {m['n']})",
        f"must-keeps at 1 star (would be cut): {m['mk_1']} of {m['mk']} (1 star holds {m['group_1']} of {m['n']})"
        + (f"; must-keeps failed: {m['mk_failed']}" if m["mk_failed"] else ""),
        f"rated 3+: {m['rated_3plus']} of {m['n']}; stars 1-5: {' '.join(map(str, m['dist']))}",
    ]


def agreement(runs: list[dict], names: list[str]) -> list[str]:
    stars = [{n: (r["results"].get(n) or {}).get("stars") if (r["results"].get(n) or {}).get("status") == "ok"
              else None for n in names} for r in runs]
    common = [n for n in names if all(s[n] is not None for s in stars)]
    same = sum(len({s[n] for s in stars}) == 1 for n in common)
    spread = [n for n in common if max(s[n] for s in stars) - min(s[n] for s in stars) > 1]
    tops = [{n for n in common if s[n] >= 4} for s in stars]
    union, inter = set().union(*tops), set.intersection(*tops)
    return [
        f"answered in all {len(runs)} runs: {len(common)} of {len(names)}",
        f"same stars in every run: {same} of {len(common)}",
        f"stars differ by more than one between runs: {len(spread)} of {len(common)}"
        + (f" ({', '.join(spread[:10])})" if spread else ""),
        f"4+ group in every run: {len(inter)}; in at least one run: {len(union)}"
        + (f" (overlap {len(inter) / len(union):.2f})" if union else ""),
    ]


def score(args) -> int:
    split = load_split(args.split)
    must_keep = load_must_keep(args.must_keep, split)
    labels = load_labels(args.labels, split)
    before = read_snapshot(args.before) if args.before else None
    runs = [load_run(p) for p in args.log]

    by_model = defaultdict(list)
    for r in runs:
        h = r["header"]
        by_model[(h.get("backend"), h.get("model"))].append(r)
    for rs in by_model.values():
        rs.sort(key=lambda r: r["header"].get("time", ""))

    heldout = [n for n in split if split[n]["split"] == "heldout"]
    feedback = [n for n in split if split[n]["split"] == "feedback"]
    shoots = sorted({split[n]["shoot"] for n in heldout})
    out_dir = args.out / f"{datetime.now().strftime('%Y-%m-%d-%H%M%S')}-score"
    out_dir.mkdir(parents=True, exist_ok=False)

    lines = [f"Scored {datetime.now().isoformat(timespec='seconds')}",
             (f"photos: {len(split)} ({len(heldout)} held-out, {len(feedback)} feedback), "
             f"shoots {', '.join(shoots)}; must-keeps {len(must_keep)} "
             f"({sum(n in must_keep for n in heldout)} held-out)"),
             (f"labels: {args.labels} (stars 1-5: "
             f"{' '.join(str(sum(labels[n] == s for n in heldout)) for s in range(1, 6))} held-out)"), ""]
    rows, all_pass = [], True
    rc = ratings_check(before, args.run_folder, split)
    for name, passed, detail in rc:
        lines.append(f"[{'PASS' if passed else 'not checked' if passed is None else 'FAIL'}] {name}: {detail}")
        all_pass &= passed is not False
    lines.append("")

    always3 = {n: 3 for n in split}
    lines.append("== Always-3 rule (score 50, 3 stars for every photo), held-out")
    lines += ["  " + x for x in fmt_measures(measures(always3, heldout, labels, must_keep))]
    lines.append("")

    for (backend, model), rs in by_model.items():
        lines.append(f"== Model {backend} {model}: {len(rs)} run(s)")
        for i, r in enumerate(rs, 1):
            h = r["header"]
            lines.append(f"-- run {i}{' (scored by hand)' if i == 1 else ''}: {h.get('run_id')} "
                         f"started {h.get('time')}, prompt {str(h.get('prompt_sha'))[:12]}, "
                         f"log {r['path'].name} sha256 {r['sha256'][:12]}")
            for name, passed, detail in hard_checks(r, split):
                lines.append(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
                all_pass &= passed
            if r["duplicates"]:
                lines.append(f"  note: more than one result for {', '.join(sorted(r['duplicates']))}; last one used")
            stars = {}
            for n in split:
                res = r["results"].get(n)
                ok = bool(res) and res.get("status") == "ok" and is_int(res.get("stars"))
                stars[n] = res["stars"] if ok else None
                rows.append({"backend": backend, "model": model, "run": i, "run_id": h.get("run_id"),
                             "file": n, "shoot": split[n]["shoot"], "split": split[n]["split"],
                             "must_keep": int(n in must_keep), "label": labels[n],
                             "status": res.get("status") if res else "missing",
                             "score": res.get("score") if res else "", "stars": stars[n] or "",
                             "abs_error": abs(stars[n] - labels[n]) if ok else "",
                             "uncertain": res.get("uncertain", "") if res else "",
                             "reason": (res.get("reason") or res.get("error") or "") if res else ""})
            lines.append("  held-out:")
            lines += ["    " + x for x in fmt_measures(measures(stars, heldout, labels, must_keep))]
            for s in shoots:
                names = [n for n in heldout if split[n]["shoot"] == s]
                lines.append(f"  shoot {s}:")
                lines += ["    " + x for x in fmt_measures(measures(stars, names, labels, must_keep))]
            if feedback:
                fm = measures(stars, feedback, labels, must_keep)
                mae = "n/a" if fm["mae"] is None else f"{fm['mae']:.2f}"
                lines.append(f"  feedback photos (not a measure): answered {fm['answered']} of {fm['n']}, MAE {mae}")
        if len(rs) > 1:
            lines.append(f"-- agreement across the {len(rs)} runs, held-out:")
            lines += ["  " + x for x in agreement(rs, heldout)]
        lines.append("")

    lines.append(f"HARD CHECKS: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    with (out_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)
    inputs = {"labels": str(args.labels), "split": str(args.split), "must_keep": str(args.must_keep),
              "before": str(args.before) if args.before else None,
              "run_folder": str(args.run_folder) if args.run_folder else None,
              "logs": [{"path": str(r["path"]), "sha256": r["sha256"]} for r in runs]}
    (out_dir / "inputs.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir}")
    return 0 if all_pass else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="score.py", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot", help="record a folder's ratings before a run")
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score", help="score runs against labels")
    p.add_argument("--labels", type=Path, required=True, help="rated copy of the photos")
    p.add_argument("--split", type=Path, required=True, help="CSV: file, shoot, split")
    p.add_argument("--must-keep", type=Path, required=True, help="one file name per line")
    p.add_argument("--log", type=Path, action="append", required=True, help="call log of one run")
    p.add_argument("--out", type=Path, required=True, help="folder for the dated results folder")
    p.add_argument("--before", type=Path, help="snapshot taken before the run")
    p.add_argument("--run-folder", type=Path, help="folder the app ran on (compared with --before)")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "snapshot":
            n = write_snapshot(args.folder, args.out)
            print(f"{n} files recorded in {args.out}")
            return 0
        if bool(args.before) != bool(args.run_folder):
            raise Refused("--before and --run-folder go together")
        return score(args)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
