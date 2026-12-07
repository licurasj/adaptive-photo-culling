"""Made-up eval data for tools/eval/score.py: labelled photos, split, must-keeps, run logs.

No real photo or label is used. Run directly to write a demo set:
    python tests/eval/fake_eval.py OUT_DIR
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

SHOOTS = {"A": (4, 8), "B": (2, 6), "C": (2, 4)}  # shoot: (feedback, held-out)
MUST_KEEP = {"A": 2, "B": 2, "C": 1}


def fake_jpeg(path: Path, rating: int | None, prefix: str = "xmp") -> None:
    """A file shaped like a JPEG with an XMP packet; only the rating matters to the scorer."""
    attr = "" if rating is None else f' {prefix}:Rating="{rating}"'
    packet = (f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description '
              f'xmlns:{prefix}="http://ns.adobe.com/xap/1.0/"{attr}/></rdf:RDF></x:xmpmeta>')
    path.write_bytes(b"\xff\xd8\xff\xe1" + packet.encode() + b"\xff\xd9")


def band(score: int) -> int:
    return min(5, score // 20 + 1)


def make_case(root: Path, seed: int = 1) -> dict:
    """Labels, run folder, split, must-keeps; returns names and labels."""
    rnd = random.Random(seed)
    labelled, run_folder = root / "labelled", root / "run-folder"
    labelled.mkdir(parents=True)
    run_folder.mkdir()
    rows, labels, must_keep = [], {}, []
    n = 1000
    for shoot, (fb, ho) in SHOOTS.items():
        for i in range(fb + ho):
            n += 1
            name = f"DSC_{n}"
            part = "feedback" if i < fb else "heldout"
            labels[name] = rnd.choice([1, 2, 2, 3, 3, 3, 4]) if i < fb + ho - MUST_KEEP[shoot] else 5
            if part == "heldout" and labels[name] == 5:
                must_keep.append(name)
            rows.append({"file": name, "shoot": shoot, "split": part})
            fake_jpeg(labelled / f"{name}.JPG", labels[name])
            fake_jpeg(run_folder / f"{name}.JPG", None)  # the clean copy the app runs on
    with (root / "split.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "shoot", "split"])
        w.writeheader()
        w.writerows(rows)
    (root / "must_keep.txt").write_text("# made up\n" + "\n".join(must_keep) + "\n", encoding="utf-8")
    return {"names": [r["file"] for r in rows], "labels": labels, "must_keep": must_keep,
            "labelled": labelled, "run_folder": run_folder}


def make_log(path: Path, names: list[str], labels: dict, *, model="gemma4:26b", backend="ollama",
             seed=1, time="2026-12-08T10:00:00+00:00", noise=1) -> list[dict]:
    """A call log shaped like photocull.pipeline.assess output; scores near the labels."""
    rnd = random.Random(seed)
    recs = [{"kind": "run", "run_id": f"{backend}-{seed}", "time": time, "backend": backend,
             "model": model, "settings": {"temperature": 0}, "prompt_sha": "abc123def456",
             "frames": len(names)}]
    for i, name in enumerate(names):
        iid = f"img-{i:010d}"
        stars = max(1, min(5, labels[name] + rnd.randint(-noise, noise)))
        score = (stars - 1) * 20 + rnd.randint(0, 19)
        answer = {"image_id": iid, "score": score, "reason": "made up", "uncertain": False}
        recs.append({"kind": "call", "run_id": f"{backend}-{seed}", "image_id": iid, "step": "first",
                     "backend": backend, "model": model, "served_model": model, "model_mismatch": False,
                     "answer_text": json.dumps(answer), "valid": True, "errors": [], "http_status": 200})
        recs.append({"kind": "result", "image_id": iid, "file": name, "status": "ok", "score": score,
                     "stars": band(score), "reason": "made up", "uncertain": 0, "run_id": f"{backend}-{seed}",
                     "backend": backend, "model": model, "served_model": model})
    write_log(path, recs)
    return recs


def write_log(path: Path, recs: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    case = make_case(out)
    for k in (1, 2, 3):
        make_log(out / f"gemma-run{k}.jsonl", case["names"], case["labels"], seed=k,
                 time=f"2026-12-08T1{k}:00:00+00:00")
    make_log(out / "gemini-run1.jsonl", case["names"], case["labels"], model="gemini-3.8-flash",
             backend="gemini", seed=9, noise=2)
    print(f"made-up eval data in {out}")
