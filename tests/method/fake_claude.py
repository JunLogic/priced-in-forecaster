"""A stand-in for the ``claude`` program (``harness-compare --rehearse``; started with ``python -I``, because the project's guard would keep it from its own files): it reads the prompt and prints a stream-json transcript with an invented answer. No model is asked.

    python fake_claude.py <folder> <the arguments that claude would get>

``<folder>/fake.json`` may hold {"limit": [3], "error": [5, 6]}: the calls, counted from 1, that end at the usage limit or with an error.
"""
import hashlib
import json
import os
import sys
from pathlib import Path


def number_of_this_call(d: Path) -> int:
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.iterdir())) + 1
    while True:
        try:
            os.close(os.open(d / f"{n:04d}", os.O_CREAT | os.O_EXCL))
            return n
        except FileExistsError:
            n += 1


def main() -> int:
    root, prompt = Path(sys.argv[1]), sys.stdin.buffer.read().decode("utf-8")
    n = number_of_this_call(root / "fake_calls")
    plan = json.loads((root / "fake.json").read_text(encoding="utf-8")) if (root / "fake.json").is_file() else {}
    say = lambda x: print(json.dumps(x), flush=True)  # noqa: E731
    say({"type": "system", "subtype": "init", "model": "stand-in"})
    say({"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {"five_hour": {"utilization": plan.get("used", 0.1), "resetsAt": plan.get("resets", 0)}}}})
    if n in plan.get("limit", []) + plan.get("error", []):
        say({"type": "result", "subtype": "error", "is_error": True, "result": "You've hit your usage limit" if n in plan.get("limit", []) else "the line went dead"})
        return 1
    h = int(hashlib.sha256(prompt.encode()).hexdigest(), 16)
    lr = round((h % 200 - 100) / 100, 2)
    if "WebSearch" in sys.argv[sys.argv.index("--tools") + 1]:
        odds = " Bookmakers have it at odds of 43%." if h % 9 == 0 else ""
        say({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": "news"}}]}})
        say({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "An invented page. " + odds + " https://example.org/a"}]}})
    item = {"id": "none", "log_lr": lr}
    answer = {"items": [], "web_items": [], "because": "This answer was invented for a rehearsal.", "summary": "Invented.", "unknowns": [], "counts": [], "none_found": "nothing",
              "would_change": [{"event": "Something happens", "when": "in January", "direction": x, "why": "It would matter."} for x in ("up", "down")]}
    if "--json-schema" in sys.argv:
        want = json.loads(sys.argv[sys.argv.index("--json-schema") + 1])["properties"]
        answer = {k: v for k, v in answer.items() if k in want}
    if plan.get("bad_item"):
        answer["items"] = [item]  # an id that is not there: the checks refuse it, and the run asks for one repair
    say({"type": "assistant", "message": {"content": [{"type": "text", "text": json.dumps(answer)}]}})
    say({"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": json.dumps(answer), "structured_output": answer})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
