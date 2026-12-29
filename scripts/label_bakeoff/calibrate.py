"""Token calibration for the cost projection: CLI overhead, and the Codex input/output split.

    python scripts/label_bakeoff/calibrate.py luna terra sol

The labelling calls use Codex's plain mode, which prints the model and reasoning effort but only one token total.
This repeats a toy prompt (to measure the CLI's own overhead) and ``N`` sample prompts per Codex model with
``--json``, which reports input, cached, output and reasoning tokens. These replies are not used as labels.
Claude's overhead comes from the toy smoke calls already logged. Writes ``eval/label_bakeoff/calibration.json``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_common import OUT, RUN, SAMPLE, append_jsonl, read_json, read_jsonl, write_json  # noqa: E402
from prompts import build_prompt  # noqa: E402
from run_cli import LIMIT, MODELS, TOY, codex_command, run  # noqa: E402

N = 5
CHARS_PER_TOKEN = 4  # only used to take the toy prompt's own ~35 tokens out of the overhead


def codex_json(name: str, prompt: str, key: str) -> dict:
    _, model, effort = MODELS[name]
    rc, out, err, wall = run(codex_command(model, effort) + ["--json", "-"], prompt, tempfile.mkdtemp(prefix="bake_cal_"))
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    usage = next((e["usage"] for e in reversed(events) if e.get("type") == "turn.completed" and "usage" in e), None)
    items = sorted({e["item"].get("type") for e in events if "item" in e})
    rec = {"contestant": name, "key": key, "exit": rc, "wall_s": round(wall, 2), "usage": usage, "item_types": items,
           "prompt_chars": len(prompt)}
    if rc != 0 or usage is None:
        rec["message"] = (out + err.replace(prompt.strip(), ""))[-1500:]
    append_jsonl(os.path.join(RUN, "calibration_calls.jsonl"), rec)
    if usage is None:
        sys.exit(f"{name}: {'USAGE LIMIT' if LIMIT.search(rec['message']) else 'no usage'}: {rec['message'][-400:]}")
    return rec


def main() -> None:
    path = os.path.join(OUT, "calibration.json")
    out = read_json(path) if os.path.exists(path) else {}
    for r in read_jsonl(os.path.join(RUN, "smoke.jsonl")):
        if r["contestant"] in ("haiku", "sonnet", "opus") and r["status"] == "reply":
            t = r["tokens"]
            total = t["input"] + t["cache_write"] + t["cache_read"]
            out[r["contestant"]] = {"overhead_in": total - r["prompt_chars"] // CHARS_PER_TOKEN}
    sample = read_json(SAMPLE)
    for name in sys.argv[1:]:
        toy = codex_json(name, TOY, "toy")
        overhead = toy["usage"]["input_tokens"] - len(TOY) // CHARS_PER_TOKEN
        recs = []
        for t in sample["targets"][::len(sample["targets"]) // N][:N]:
            prompt = build_prompt(t, [p for p in sample["pairs"] if p["target"] == t["key"]])
            recs.append(codex_json(name, prompt, t["key"]))
        u = [r["usage"] for r in recs]
        out[name] = {"n": len(recs), "overhead_in": overhead,
                     "in_per_char": sum(x["input_tokens"] - overhead for x in u) / sum(r["prompt_chars"] for r in recs),
                     "out_per_call": sum(x["output_tokens"] for x in u) / len(u),
                     "reasoning_per_call": sum(x.get("reasoning_output_tokens", 0) for x in u) / len(u),
                     "cached_per_call": sum(x.get("cached_input_tokens", 0) for x in u) / len(u),
                     "item_types": sorted({i for r in recs + [toy] for i in r["item_types"] if i}),
                     "raw_usage": [toy["usage"]] + u}
        print(name, {k: v for k, v in out[name].items() if k != "raw_usage"}, flush=True)
        write_json(path, out)
    write_json(path, out)


if __name__ == "__main__":
    main()
