"""Stand-in for `python -m photocull.pipeline` / `python -m photocull.memory` in the window's
run tests: `python run_child_stub.py MODULE ARGS...`. What it does comes from the environment
variable PHOTOCULL_TEST_CHILD (JSON):

    {"script": [["out", text], ["err", text], ["sleep", seconds], ["exit", code]]}
        prints the lines and exits, without running anything
    {"score": 70, "delay": 0.5, "fail_first": false, "hang_after": 1, "not_photograph": [1],
     "unsure": [2], "reason": "sharp subject", "compile_answer": "..."}
        runs the real command line with the model's HTTP call replaced: photo calls answer
        with the score after the delay (the first photo's answers are invalid with
        fail_first; the photos at the positions in not_photograph are answered as not a
        photograph, so the command line refuses them, and those in unsure as unsure; reason
        is every answer's reason; with hang_after N, the calls for photos after the Nth never answer, so a
        test can stop the run with exactly N photos finished); compile calls answer with
        compile_answer
    "record": path   (either form) writes [MODULE, *ARGS] to that file as JSON first
"""
import json
import os
import re
import sys
import time

spec = json.loads(os.environ.get("PHOTOCULL_TEST_CHILD", "{}"))
module, argv = sys.argv[1], sys.argv[2:]
if spec.get("record"):
    with open(spec["record"], "w", encoding="utf-8") as fh:
        json.dump([module, *argv], fh)

if "script" in spec:
    for kind, value in spec["script"]:
        if kind == "out":
            print(value, flush=True)
        elif kind == "err":
            print(value, file=sys.stderr, flush=True)
        elif kind == "sleep":
            time.sleep(value)
        elif kind == "exit":
            sys.exit(value)
    sys.exit(0)

from photocull.pipeline import backends

seen: list[str] = []


def fake_http(url, body, headers, timeout=300):
    time.sleep(spec.get("delay", 0))
    if module == "photocull.memory":
        answer = spec.get("compile_answer", "{}")
    else:
        image_id = re.findall(r"Image ID: ([A-Za-z0-9_-]+)", json.dumps(body))[-1]
        if image_id not in seen:
            seen.append(image_id)
        if "hang_after" in spec and seen.index(image_id) >= spec["hang_after"]:
            time.sleep(600)  # killed by the test's Stop long before this ends
        if spec.get("fail_first") and image_id == seen[0]:
            answer = "not an answer"
        else:
            position = seen.index(image_id)
            kind = ("not_photograph" if position in spec.get("not_photograph", [])
                    else "unsure" if position in spec.get("unsure", []) else "photograph")
            answer = json.dumps({"image_id": image_id, "image_kind": kind,
                                 "instruction_text": False, "score": spec.get("score", 70),
                                 "reason": spec.get("reason", "sharp subject"),
                                 "uncertain": False,
                                 "detail_request": None})
    if "11434" in url:
        return 200, json.dumps({"message": {"content": answer}, "done_reason": "stop"}), {}
    return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": answer}]},
                                            "finishReason": "STOP"}]}), {}


backends.http_json = fake_http
if module == "photocull.pipeline":
    from photocull.pipeline.__main__ import main
else:
    from photocull.memory.__main__ import main
sys.exit(main(argv))
