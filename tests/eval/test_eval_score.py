"""tools/eval/score.py on made-up data: each hard check passes on a clean run and fails on purpose."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fake_eval

_spec = importlib.util.spec_from_file_location("eval_score", HERE.parents[1] / "tools" / "eval" / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


@pytest.fixture
def case(tmp_path):
    c = fake_eval.make_case(tmp_path)
    c["root"] = tmp_path
    c["log"] = tmp_path / "run1.jsonl"
    c["recs"] = fake_eval.make_log(c["log"], c["names"], c["labels"])
    c["before"] = tmp_path / "before.csv"
    assert score.main(["snapshot", str(c["run_folder"]), "--out", str(c["before"])]) == 0
    return c


def run(c, *logs, extra=()):
    out = c["root"] / "out"
    args = ["score", "--labels", str(c["labelled"]), "--split", str(c["root"] / "split.csv"),
            "--must-keep", str(c["root"] / "must_keep.txt"), "--out", str(out),
            "--before", str(c["before"]), "--run-folder", str(c["run_folder"]), *extra]
    for log in logs or (c["log"],):
        args += ["--log", str(log)]
    code = score.main(args)
    summary = next(out.glob("*-score/summary.txt")).read_text(encoding="utf-8") if out.exists() else ""
    return code, summary


def check_line(summary, name):
    return next(line for line in summary.splitlines() if f"] {name}:" in line)


def rewrite(c, change):
    recs = [dict(r) for r in c["recs"]]
    change(recs)
    fake_eval.write_log(c["log"], recs)


def results(recs):
    return [r for r in recs if r["kind"] == "result"]


def test_clean_run_passes_and_writes_outputs(case):
    code, summary = run(case)
    assert code == 0, summary
    assert "HARD CHECKS: ALL PASS" in summary
    out = next((case["root"] / "out").glob("*-score"))
    assert (out / "results.csv").exists() and (out / "inputs.json").exists()
    assert "must-keeps at 4+ stars" in summary and "Always-3 rule" in summary


def test_read_rating_finds_other_prefix(tmp_path):
    p = tmp_path / "x.jpg"
    fake_eval.fake_jpeg(p, 4, prefix="xap")
    assert score.read_rating(p) == 4
    fake_eval.fake_jpeg(p, None)
    assert score.read_rating(p) is None


@pytest.mark.parametrize("rating", [None, 0])
def test_refuses_when_all_labels_missing_or_zero(case, rating):
    for p in case["labelled"].iterdir():
        fake_eval.fake_jpeg(p, rating)
    code, _ = run(case)
    assert code == 2


def test_refuses_when_one_label_missing(case):
    fake_eval.fake_jpeg(case["labelled"] / f"{case['names'][3]}.JPG", 0)
    assert run(case)[0] == 2


def test_refuses_unknown_must_keep(case):
    (case["root"] / "must_keep.txt").write_text("DSC_9999\n", encoding="utf-8")
    assert run(case)[0] == 2


def test_fails_when_a_photo_is_missing(case):
    rewrite(case, lambda recs: recs.remove(results(recs)[2]))
    code, summary = run(case)
    assert code == 1 and "FAIL] every photo answered" in summary


def test_failed_photo_counts_as_missing_and_mae_shows_count(case):
    def fail(recs):
        r = results(recs)[-1]
        r.update(status="failed", score=None, stars=None, error="HTTP 500")
    rewrite(case, fail)
    code, summary = run(case)
    assert code == 1 and "HTTP 500" in check_line(summary, "every photo answered")
    assert "over 3 of 4 answered" in summary  # shoot C held-out has 4 photos


def test_fails_when_model_answers_another_id(case):
    def swap(recs):
        call = next(r for r in recs if r["kind"] == "call")
        call["answer_text"] = json.dumps({"image_id": "img-other", "score": 50})
    rewrite(case, swap)
    code, summary = run(case)
    assert code == 1 and "model answered 'img-other'" in check_line(summary, "IDs match")


def test_fails_on_unknown_file(case):
    rewrite(case, lambda recs: results(recs)[0].update(file="DSC_9999"))
    code, summary = run(case)
    assert code == 1 and "not in split list" in check_line(summary, "IDs match")


def test_fails_on_score_out_of_range(case):
    rewrite(case, lambda recs: results(recs)[1].update(score=101, stars=5))
    code, summary = run(case)
    assert code == 1 and "FAIL] score is an integer 0-100" in summary


def test_fails_when_stars_break_the_bands(case):
    rewrite(case, lambda recs: results(recs)[1].update(score=59, stars=4))
    code, summary = run(case)
    assert code == 1 and "59->4" in check_line(summary, "stars follow the bands")


def test_fails_when_a_rating_changed(case):
    fake_eval.fake_jpeg(case["run_folder"] / f"{case['names'][0]}.JPG", 2)
    code, summary = run(case)
    assert code == 1 and "FAIL] your ratings unchanged" in summary


def test_fails_when_labels_are_visible_to_the_app(case):
    heldout = case["must_keep"][0]
    fake_eval.fake_jpeg(case["run_folder"] / f"{heldout}.JPG", 5)
    case["before"].unlink()
    score.main(["snapshot", str(case["run_folder"]), "--out", str(case["before"])])
    code, summary = run(case)
    assert code == 1 and heldout in check_line(summary, "no held-out labels in the run folder")


def test_fails_when_served_model_differs(case):
    rewrite(case, lambda recs: next(r for r in recs if r["kind"] == "call").update(served_model="other"))
    code, summary = run(case)
    assert code == 1 and "FAIL] served model is the requested one" in summary


def test_models_reported_separately_with_agreement(case):
    logs = [case["log"]]
    for k in (2, 3):
        p = case["root"] / f"run{k}.jsonl"
        fake_eval.make_log(p, case["names"], case["labels"], seed=k, time=f"2026-12-08T1{k}:00:00+00:00")
        logs.append(p)
    g = case["root"] / "gemini.jsonl"
    fake_eval.make_log(g, case["names"], case["labels"], model="gemini-3.8-flash", backend="gemini", seed=9)
    code, summary = run(case, *logs, g)
    assert code == 0, summary
    assert "== Model ollama gemma4:26b: 3 run(s)" in summary
    assert "== Model gemini gemini-3.8-flash: 1 run(s)" in summary
    assert summary.count("agreement across the 3 runs") == 1


def test_measures_by_hand():
    labels = {"a": 5, "b": 3, "c": 1, "d": 4}
    stars = {"a": 4, "b": 3, "c": None, "d": 1}
    m = score.measures(stars, list(labels), labels, {"a", "c", "d"})
    assert m["answered"] == 3 and m["mae"] == pytest.approx((1 + 0 + 3) / 3)
    assert (m["mk_4plus"], m["group_4plus"], m["mk_1"], m["group_1"], m["mk_failed"]) == (1, 1, 1, 1, 1)
    assert m["rated_3plus"] == 2
