"""Batch grid for Claude Haiku 5.5 through ``claude -p``: targets per call x effort, on the bake-off's 125 targets with
the same rubric, text and tool-less flags as the unbatched run. Meant to be started with
``E:\\priced-in-pc\\haiku_batch_test.ps1``.

    python scripts/label_bakeoff/run_haiku_batch.py [variant ...]      # default: the whole grid, in order
    python scripts/label_bakeoff/run_haiku_batch.py --plan             # calls and prompt sizes; calls no model

Targets are shuffled once (the same seeded order as the Codex batch test) and cut into calls; replies are keyed by
pair_id. Every call is appended to ``runs/label_bakeoff/grid_<variant>.jsonl`` with its token counts, wall time and
missing / duplicated / invalid pairs before the next one starts; finished calls are skipped on restart. A reply that
misses pairs is retried once, except when it was cut off at a length limit (a retry would only pay for it again) and
except in the one-call exploratory variant. A usage-limit error stops at once (exit 10).

Effort. ``default`` means no ``--effort`` flag; for Haiku 5.5 the documented default is medium, which the unbatched
baseline set explicitly. Limits (documented, and reported by the CLI on a smoke call): context 1,000,000 tokens,
output 128,000 tokens. A ``high`` variant is skipped when the output expected from the already measured ``high``
calls would not fit.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_batch  # noqa: E402
import run_cli  # noqa: E402
from bake_common import LABELS, RUN, SAMPLE, append_jsonl, read_json, read_jsonl  # noqa: E402
from prompts import build_batch_prompt, parse_batch  # noqa: E402

MODEL = "claude-haiku-5-5"
CONTEXT_LIMIT, OUTPUT_LIMIT = 1_000_000, 128_000
TOKENS_PER_CHAR = 0.357  # Haiku input tokens per prompt character, measured on the 125 unbatched calls
LABEL_TOKENS, COMPACT_LABEL_TOKENS = 90, 35  # visible reply per pair: measured unbatched; estimate without reasons
COMPACT_RULES = 150
TIMEOUT = 5400
ENV = {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(OUTPUT_LIMIT)}
TOO_LONG = re.compile(r"(?i)output token maximum|exceeded the \d+ output|max_output_tokens|prompt is too long")

# The smoke call (4 pairs, --effort max, 3 December): 7,949 thinking tokens and 424 label tokens.
MAX_SKIP = ("skipped: at max effort the smoke call used 7,949 thinking tokens for 4 pairs (1,987 a pair); 100 pairs "
            "would need about 208,000 output tokens against a limit of 128,000. Rests on that one call.")


def variant(size: int, effort: str | None, compact: bool = False, single: bool = False, skip: str = "") -> dict:
    return {"size": size, "effort": effort, "compact": compact, "single": single, "skip": skip}


# run order: cheap first, so the larger high-effort variants can be judged from measured calls
VARIANTS = {
    "h10-default": variant(10, None),
    "h10-high": variant(10, "high"),
    "h25-default": variant(25, None),
    "h25-high": variant(25, "high"),
    "h25-high-compact": variant(25, "high", compact=True),
    "h50-high": variant(50, "high"),
    "h100-high": variant(100, "high", single=True),  # exploratory: one call, n = 1
    "h25-max": variant(25, "max", skip=MAX_SKIP),
}


def path_of(name: str, run_dir: str = RUN) -> str:
    return os.path.join(run_dir, f"grid_{name}.jsonl")


def compact_sample(sample: dict) -> dict:
    """The sample with every rules text cut to its first ``COMPACT_RULES`` characters."""
    def cut(x: dict) -> dict:
        t = x["text"]
        long = len(t["rules"]) > COMPACT_RULES
        return {**x, "text": {**t, "rules": t["rules"][:COMPACT_RULES], "rules_truncated": long or t["rules_truncated"]}}

    return {"targets": [cut(t) for t in sample["targets"]], "pairs": [cut(p) for p in sample["pairs"]]}


def calls_of(name: str, sample: dict) -> list:
    """[(pair ids, prompt, characters of the fixed head: rubric and instructions)] for one variant."""
    v = VARIANTS[name]
    s = compact_sample(sample) if v["compact"] else sample
    by_target: dict = {}
    for p in s["pairs"]:
        by_target.setdefault(p["target"], []).append(p)
    chunks = run_batch.chunks(s, v["size"])
    out = []
    for chunk in chunks[:1] if v["single"] else chunks:
        prompt = build_batch_prompt(chunk, by_target, reasons=not v["compact"])
        ids = [p["pair_id"] for t in chunk for p in by_target[t["key"]]]
        out.append((ids, prompt, prompt.index("========== GROUP 1")))
    return out


def count_problems(text: str, ids: list) -> dict:
    """How many wanted pairs a reply misses, repeats or gives a malformed entry for; unknown ids counted apart."""
    out = {"missing": len(ids), "duplicated": 0, "invalid": 0, "unknown": 0, "unparsable": True}
    s = re.sub(r"```(?:json)?", "", text or "")
    i, j = s.find("{"), s.rfind("}")
    try:
        entries = json.loads(s[i:j + 1])["labels"] if 0 <= i < j else None
    except (ValueError, KeyError, TypeError):
        entries = None
    if not isinstance(entries, list):
        return out
    seen, good = Counter(), set()
    for e in entries:
        k = str(e.get("pair_id", "")).strip() if isinstance(e, dict) else ""
        if k not in ids:
            out["unknown"] += 1
            continue
        seen[k] += 1
        try:
            if str(e["label"]).strip().upper() in LABELS and 0 <= float(e["confidence"]) <= 1:
                good.add(k)
        except (KeyError, TypeError, ValueError):
            pass
    return {**out, "unparsable": False, "missing": sum(k not in seen for k in ids),
            "duplicated": sum(n > 1 for n in seen.values()), "invalid": sum(seen[k] == 1 and k not in good for k in seen)}


def cut_off(r: dict) -> bool:
    return "length_error" in r or r.get("stop_reason") == "max_tokens"


def answered(records: list) -> list:
    return [r for r in records if r["status"] in ("ok", "malformed")]


def finished(name: str, records: list) -> bool:
    """One call of a variant is finished: complete, retried once, cut off, or the single exploratory attempt."""
    a = answered(records)
    return bool(a) and (a[-1]["status"] == "ok" or len(a) >= 2 or cut_off(a[-1]) or VARIANTS[name]["single"])


def labels_of(name: str, records: list) -> dict:
    """{pair_id: entry} over the finished calls: the last answered attempt, pairs it lacks INVALID."""
    out = {}
    for n in sorted({r["batch"] for r in records}):
        mine = [r for r in records if r["batch"] == n]
        if finished(name, mine):
            last = answered(mine)[-1]
            for i in last["pair_ids"]:
                out[i] = last["labels"].get(i, {"label": "INVALID", "confidence": None, "reason": ""})
    return out


def totals(r: dict) -> dict:
    """Tokens of one call over all its turns."""
    u = r.get("model_usage")
    if u:
        return {"input": u["inputTokens"] + u["cacheReadInputTokens"] + u["cacheCreationInputTokens"],
                "cached": u["cacheReadInputTokens"], "output": u["outputTokens"], "thinking": u.get("thinkingTokens", 0)}
    t = r["tokens"]
    return {"input": t["input"] + t["cache_write"] + t["cache_read"], "cached": t["cache_read"], "output": t["output"],
            "thinking": t.get("reasoning", 0)}


def gate(name: str, run_dir: str = RUN) -> str:
    """"" to run, else why not. A ``high`` variant is judged on the output tokens per pair of the largest smaller
    (or equal) ``high`` variant with reasons that has been measured; with nothing measured it runs."""
    v = VARIANTS[name]
    if v["skip"]:
        return v["skip"]
    if v["effort"] != "high":
        return ""
    for other, o in sorted(VARIANTS.items(), key=lambda kv: -kv[1]["size"]):
        if other == name or o["effort"] != "high" or o["compact"] or o["size"] > v["size"]:
            continue
        calls = [r for r in answered(read_jsonl(path_of(other, run_dir))) if r.get("tokens")]
        if not calls:
            continue
        pairs = sum(len(r["pair_ids"]) for r in calls)
        thinking = sum(totals(r)["thinking"] for r in calls) / pairs
        visible = [(totals(r)["output"] - totals(r)["thinking"], len(r["pair_ids"])) for r in calls
                   if r["status"] == "ok"]
        label = (COMPACT_LABEL_TOKENS if v["compact"] else
                 sum(a for a, _ in visible) / sum(b for _, b in visible) if visible else LABEL_TOKENS)
        biggest = v["size"] * 4
        expected = biggest * (thinking + label)
        if expected > OUTPUT_LIMIT:
            return (f"skipped: {other} measured {thinking:,.0f} thinking tokens a pair; {biggest} pairs would need about "
                    f"{expected:,.0f} output tokens ({biggest * thinking:,.0f} thinking, {biggest * label:,.0f} labels) "
                    f"against a limit of {OUTPUT_LIMIT:,}")
        return ""
    return ""


def classify(rec: dict) -> dict:
    """A reply cut off by a length limit is a failed answer, not a transport error."""
    if rec["status"] in ("error", "limit") and TOO_LONG.search(rec.get("message", "")):
        return {**rec, "status": "reply", "reply": "", "length_error": rec["message"][-300:]}
    return rec


def call(name: str, prompt: str, cwd: str) -> dict:
    effort = VARIANTS[name]["effort"]
    rec = classify(run_cli.call_claude(MODEL, effort, prompt, cwd, env=ENV))
    rec.update(model=MODEL, effort=effort or "default", at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return rec


def run_variant(name: str, call_fn=call, run_dir: str = RUN, sample: dict | None = None) -> int:
    sample = sample or read_json(SAMPLE)
    path = path_of(name, run_dir)
    if not read_jsonl(path):
        why = gate(name, run_dir)
        if why:
            print(f"{name}: {why}", flush=True)
            return 0
    plan = calls_of(name, sample)
    note = " (exploratory, n=1)" if VARIANTS[name]["single"] else ""
    print(f"{name}{note}: {len(plan)} calls; checkpoints in {path}", flush=True)
    cwd = tempfile.mkdtemp(prefix=f"bake_{name}_")
    errors = 0
    for n, (ids, prompt, head) in enumerate(plan):
        while True:
            if finished(name, [r for r in read_jsonl(path) if r["batch"] == n]):
                break
            rec = call_fn(name, prompt, cwd)
            rec.update(variant=name, batch=n, pair_ids=ids, prompt_chars=len(prompt), head_chars=head)
            if rec["status"] == "reply":
                labels, problem = parse_batch(rec["reply"], ids, reasons=not VARIANTS[name]["compact"])
                rec.update(status="ok" if not problem else "malformed", labels=labels, problem=problem,
                           counts=count_problems(rec["reply"], ids))
            append_jsonl(path, rec)
            s = rec["status"]
            if s == "limit":
                print(f"{name}: USAGE LIMIT at call {n + 1}/{len(plan)}: {rec['message'][-300:]}", flush=True)
                return 10
            if s == "wrong-model":
                print(f"{name}: STOP, {rec['message']}", flush=True)
                return 3
            if s == "error":
                errors += 1
                print(f"{name} call {n + 1}/{len(plan)} error: {rec['message'][-400:]}", flush=True)
                if errors >= (1 if VARIANTS[name]["single"] else 3):
                    print(f"{name}: STOP after {errors} error(s)", flush=True)
                    return 2
                continue
            errors = 0
            t, c = totals(rec), rec["counts"]
            print(f"{name} call {n + 1}/{len(plan)} ({len(ids)} pairs) {s} {rec.get('wall_s')}s "
                  f"input {t['input']:,} cached {t['cached']:,} output {t['output']:,} thinking {t['thinking']:,} | "
                  f"missing {c['missing']} duplicated {c['duplicated']} invalid {c['invalid']}"
                  + (" | CUT OFF at a length limit" if cut_off(rec) else ""), flush=True)
    print(f"{name}: done", flush=True)
    return 0


def plan_text(sample: dict) -> str:
    lines = [f"context limit {CONTEXT_LIMIT:,} tokens, output limit {OUTPUT_LIMIT:,} tokens (estimates below)"]
    for name, v in VARIANTS.items():
        if v["skip"]:
            lines.append(f"{name}: {v['skip']}")
            continue
        plan = calls_of(name, sample)
        biggest = max(len(p) for _, p, _ in plan) * TOKENS_PER_CHAR
        pairs = max(len(i) for i, _, _ in plan)
        label = COMPACT_LABEL_TOKENS if v["compact"] else LABEL_TOKENS
        lines.append(f"{name}: {len(plan)} calls, largest prompt about {biggest:,.0f} tokens "
                     f"({'fits' if biggest < CONTEXT_LIMIT else 'DOES NOT FIT'}), labels about {pairs * label:,} output "
                     f"tokens, leaving {(OUTPUT_LIMIT - pairs * label) / pairs:,.0f} thinking tokens a pair")
    return "\n".join(lines)


def main(argv: list, call_fn=call, run_dir: str = RUN, sample: dict | None = None) -> int:
    if "--plan" in argv:
        print(plan_text(sample or read_json(SAMPLE)))
        return 0
    names = argv or list(VARIANTS)
    unknown = [v for v in names if v not in VARIANTS]
    if unknown:
        print(f"unknown variant(s) {unknown}; choose from {list(VARIANTS)}")
        return 2
    run_cli.TIMEOUT = TIMEOUT
    for name in names:
        rc = run_variant(name, call_fn, run_dir, sample)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
